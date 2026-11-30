"""CSV ingestion and evaluation splits for daily drive snapshots."""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .schema import METADATA_COLUMNS, SMART_COLUMNS


def read_directories(path):
    """Resolve each relative directory against the list file, not the shell cwd."""
    path = Path(path).expanduser().resolve()
    directories = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        directory = Path(line).expanduser()
        if not directory.is_absolute():
            directory = path.parent / directory
        directory = directory.resolve()
        if not directory.is_dir():
            raise ValueError(f"Data directory does not exist: {directory}")
        directories.append(directory)
    if not directories:
        raise ValueError("The directory list contains no data directories.")
    return list(dict.fromkeys(directories))


def load_dataset(directories, target_model=None, chunk_size=50000,
                 max_files=None, max_rows=2_000_000):
    """Read all selected snapshots without class-based sampling.

    Reading is chunked but the selected dataset is held in memory. max_rows is
    an explicit guard, never a silent truncation or a reservoir sample.
    """
    if chunk_size <= 0 or max_rows <= 0 or (max_files is not None and max_files <= 0):
        raise ValueError("chunk_size, max_rows and max_files must be positive.")
    files = set()
    for directory in directories:
        directory = Path(directory).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError(f"Not a data directory: {directory}")
        files.update(path.resolve() for path in directory.rglob("*.csv"))
    files = sorted(files)
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise ValueError("No CSV files found in the selected directories.")

    profile = {
        "source_files": [p.name for p in files], "source_file_count": len(files),
        "file_manifest": [], "raw_rows": 0, "selected_rows": 0,
        "target_model": target_model, "max_files": max_files,
        "missing_smart_counts": dict.fromkeys(SMART_COLUMNS, 0),
        "invalid_smart_counts": dict.fromkeys(SMART_COLUMNS, 0),
        "source_column_counts": {}, "input_dtypes": {},
    }
    parts = []
    selected_count = 0
    for file_number, path in enumerate(files, start=1):
        source_id = f"{file_number:04d}:{path.name}"
        columns = pd.read_csv(path, nrows=0).columns
        missing = set(METADATA_COLUMNS) - set(columns)
        if missing:
            raise ValueError(f"{path.name}: missing required columns {sorted(missing)}")
        if not set(SMART_COLUMNS) & set(columns):
            raise ValueError(f"{path.name}: none of the required SMART features exist.")
        profile["source_column_counts"][source_id] = len(columns)
        wanted = set(METADATA_COLUMNS + SMART_COLUMNS)
        for chunk in pd.read_csv(path, usecols=lambda c: c in wanted,
                                 dtype={"serial_number": "string", "model": "string"},
                                 chunksize=chunk_size):
            profile["raw_rows"] += len(chunk)
            profile["input_dtypes"].update(chunk.dtypes.astype(str).to_dict())
            if chunk[METADATA_COLUMNS].isna().any().any():
                raise ValueError(f"{path.name}: missing required metadata values.")
            if chunk[["serial_number", "model"]].apply(
                lambda s: s.str.strip().eq("").any()
            ).any():
                raise ValueError(f"{path.name}: blank drive identifier or model.")
            for field in ["serial_number", "model"]:
                if chunk[field].ne(chunk[field].str.strip()).any():
                    raise ValueError(f"{path.name}: {field} has surrounding whitespace; fix the source identifiers.")
            if not chunk["date"].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
                raise ValueError(f"{path.name}: date must be a YYYY-MM-DD daily snapshot.")
            dates = pd.to_datetime(chunk["date"], format="%Y-%m-%d", errors="coerce")
            labels = pd.to_numeric(chunk["failure"], errors="coerce")
            if dates.isna().any() or not labels.isin([0, 1]).all():
                raise ValueError(f"{path.name}: invalid date or non-binary failure label.")
            chunk["date"] = dates
            chunk["failure"] = labels.astype("int8")
            if target_model is not None:
                chunk = chunk.loc[chunk["model"].eq(target_model)].copy()
            if chunk.empty:
                continue
            selected_count += len(chunk)
            if selected_count > max_rows:
                raise ValueError(
                    f"Selected data exceed max_rows={max_rows:,}. Choose one model, "
                    "fewer files, or explicitly increase --max-rows for available RAM."
                )
            chunk["_invalid_smart_signature"] = ""
            for col in SMART_COLUMNS:
                values = chunk[col] if col in chunk else pd.Series(np.nan, index=chunk.index)
                profile["missing_smart_counts"][col] += int(values.isna().sum())
                numeric = pd.to_numeric(values, errors="coerce")
                invalid = values.notna() & (~np.isfinite(numeric) | numeric.lt(0))
                profile["invalid_smart_counts"][col] += int(invalid.sum())
                if invalid.any():
                    chunk.loc[invalid, "_invalid_smart_signature"] += (
                        col + "=" + values.loc[invalid].astype(str) + ";"
                    )
                chunk[col] = numeric.mask(invalid).astype(float)
            parts.append(chunk[METADATA_COLUMNS + SMART_COLUMNS + ["_invalid_smart_signature"]])
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        profile["file_manifest"].append({
            "source_id": source_id, "file": path.name, "bytes": path.stat().st_size, "sha256": digest,
        })
    if not parts:
        raise ValueError("No rows match the selected drive model.")
    frame = pd.concat(parts, ignore_index=True)
    profile["selected_rows_before_deduplication"] = len(frame)
    # One row is a snapshot of one drive on one date. Identical duplicates can
    # safely be removed; conflicting labels/measurements require source repair.
    deduplicated = frame.drop_duplicates()
    profile["duplicate_rows_removed"] = len(frame) - len(deduplicated)
    if deduplicated.duplicated(["serial_number", "date"]).any():
        raise ValueError("Found conflicting records for the same serial_number and date.")
    frame = deduplicated.drop(columns="_invalid_smart_signature").sort_values(
        ["date", "serial_number"]
    ).reset_index(drop=True)
    if frame[SMART_COLUMNS].isna().all().all():
        raise ValueError("The selected data contain no usable SMART measurements.")
    profile.update({
        "selected_rows": len(frame), "unique_drives": int(frame.serial_number.nunique()),
        "label_counts": {str(k): int(v) for k, v in frame.failure.value_counts().items()},
        "failure_prevalence": float(frame.failure.mean()),
        "model_counts": {str(k): int(v) for k, v in frame.model.value_counts().items()},
        "date_start": frame.date.min().date().isoformat(),
        "date_end": frame.date.max().date().isoformat(),
        "quality_counts_scope": "Selected rows before identical duplicates were removed",
    })
    return frame, profile


def _split_report(train, test, strategy, **details):
    if train.empty or test.empty:
        raise ValueError("Both training and test partitions must contain rows.")
    return {
        "strategy": strategy, **details, "train_rows": len(train), "test_rows": len(test),
        "train_drives": int(train.serial_number.nunique()),
        "test_drives": int(test.serial_number.nunique()),
        "shared_drives": len(set(train.serial_number) & set(test.serial_number)),
        "train_failure_count": int(train.failure.sum()),
        "test_failure_count": int(test.failure.sum()),
        "test_failure_prevalence": float(test.failure.mean()),
        "train_date_start": str(pd.to_datetime(train.date).min().date()),
        "train_date_end": str(pd.to_datetime(train.date).max().date()),
        "test_date_start": str(pd.to_datetime(test.date).min().date()),
        "test_date_end": str(pd.to_datetime(test.date).max().date()),
    }


def split_by_drive(frame, test_size=0.2, random_state=42):
    """Stratify unique drives by observed failure, keeping each drive together.

    This is a held-out-drive classification experiment, not a chronological
    deployment simulation. Labels determine stratification, never features.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one.")
    drive_labels = frame.groupby("serial_number")["failure"].max()
    counts = drive_labels.value_counts()
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError("Need at least two failure drives and two non-failure drives for a grouped split.")
    try:
        train_ids, test_ids = train_test_split(
            drive_labels.index, test_size=test_size, random_state=random_state,
            stratify=drive_labels.to_numpy(),
        )
    except ValueError as exc:
        raise ValueError(f"Cannot stratify drives; use more drives or adjust test_size: {exc}") from exc
    train = frame.loc[frame.serial_number.isin(train_ids)].copy().reset_index(drop=True)
    test = frame.loc[frame.serial_number.isin(test_ids)].copy().reset_index(drop=True)
    return train, test, _split_report(train, test, "grouped", random_state=random_state,
                                     test_size=test_size)


def split_temporally(frame, cutoff):
    """Train strictly before cutoff and test on/after it for the same fleet."""
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff):
        raise ValueError("A valid temporal cutoff date is required.")
    dates = pd.to_datetime(frame.date)
    train = frame.loc[dates < cutoff].copy().reset_index(drop=True)
    test = frame.loc[dates >= cutoff].copy().reset_index(drop=True)
    return train, test, _split_report(train, test, "temporal", cutoff=str(cutoff.date()))
