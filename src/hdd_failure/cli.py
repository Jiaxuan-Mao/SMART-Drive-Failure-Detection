"""Command line entry points for reproducible training and inference."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from .data import load_dataset, read_directories, split_by_drive, split_temporally
from .evaluation import compute_metrics, plot_evaluation
from .schema import SMART_COLUMNS


def _parser():
    parser = argparse.ArgumentParser(description="SMART hard-drive failure research workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and evaluate on local daily CSV files")
    train.add_argument("--dirs", required=True, type=Path, help="Text file listing data directories")
    train.add_argument("--target-model", help="Exact disk model filter, applied to every row")
    train.add_argument("--split", choices=["grouped", "temporal"], default="grouped")
    train.add_argument("--cutoff", help="YYYY-MM-DD training/test boundary for temporal split")
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--max-files", type=int, help="Explicit first-N sorted files smoke-test scope")
    train.add_argument("--max-rows", type=int, default=2_000_000, help="RAM guard; exceeding it fails")
    train.add_argument("--chunk-size", type=int, default=50000)
    train.add_argument("--data-kind", choices=["user_csv", "backblaze"], default="user_csv")
    demo = commands.add_parser("demo", help="Run a synthetic demonstration, not a performance benchmark")
    for command in (train, demo):
        command.add_argument("--out", required=True, type=Path, help="New run directory; existing paths are protected")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--max-normal-samples", type=int, default=5000)
        command.add_argument("--normal-per-failure", type=int, default=5)
        command.add_argument("--neighbors", type=int, default=5)
        command.add_argument("--memory-vectors", type=int, default=30)
        command.add_argument("--batch-size", type=int, default=20000)
    predict = commands.add_parser("predict", help="Predict using a previously fitted trusted model")
    predict.add_argument("--model", required=True, type=Path)
    predict.add_argument("--input", required=True, type=Path, help="CSV; failure labels are not required")
    predict.add_argument("--out", required=True, type=Path, help="New prediction CSV")
    predict.add_argument("--batch-size", type=int, default=20000)
    predict.add_argument("--trust-model", action="store_true", help="Confirm the joblib file is from a trusted source")
    return parser


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _predict_batches(detector, frame, batch_size):
    if batch_size <= 0:
        raise ValueError("batch-size must be positive")
    pieces = []
    for start in range(0, len(frame), batch_size):
        pieces.append(detector.predict(frame.iloc[start:start + batch_size][SMART_COLUMNS]))
    return {
        name: {field: np.concatenate([piece[name][field] for piece in pieces])
               for field in ("predictions", "scores")}
        for name in pieces[0]
    }


def _prediction_frame(frame, results):
    columns = [c for c in ["date", "serial_number", "model", "failure"] if c in frame]
    output = frame[columns].copy()
    for name, values in results.items():
        output[f"{name}_prediction"] = values["predictions"]
        output[f"{name}_score"] = values["scores"]
    return output


def _create_synthetic_data(directory, seed):
    """Small, deliberately simplified data for testing executable workflows."""
    rng = np.random.default_rng(seed)
    rows = []
    for drive in range(80):
        baseline = rng.poisson(2, 10).astype(float)
        for day in range(1, 11):
            failure = int(drive < 12 and day == 10)
            values = baseline + rng.poisson(1, 10)
            if failure:
                values[[0, 2, 6, 7]] += rng.integers(20, 60, 4)
            values[1] += 1000 + day * 24
            values[5] = 25 + rng.normal(0, 2)
            values[rng.random(10) < 0.03] = np.nan
            rows.append({"date": f"2025-01-{day:02d}", "serial_number": f"synthetic-{drive:04d}",
                         "model": "SYNTHETIC-A", "failure": failure,
                         **dict(zip(SMART_COLUMNS, values))})
    directory.mkdir()
    pd.DataFrame(rows).to_csv(directory / "snapshots.csv", index=False)


def _train(args):
    from .model import HDDDetector
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if args.out.exists():
        raise ValueError(f"Output path already exists: {args.out}. Choose a new run directory.")
    if args.command == "train" and args.split == "temporal" and not args.cutoff:
        raise ValueError("--cutoff is required for a temporal split")
    args.out.mkdir(parents=True)
    started = time.monotonic()
    if args.command == "demo":
        _create_synthetic_data(args.out / "synthetic_data", args.seed)
        frame, profile = load_dataset([args.out / "synthetic_data"])
        train, test, split = split_by_drive(frame, random_state=args.seed)
        data_kind = "synthetic"
    else:
        frame, profile = load_dataset(read_directories(args.dirs), target_model=args.target_model,
                                      chunk_size=args.chunk_size, max_files=args.max_files,
                                      max_rows=args.max_rows)
        if args.split == "grouped":
            train, test, split = split_by_drive(frame, args.test_size, args.seed)
        else:
            train, test, split = split_temporally(frame, args.cutoff)
        data_kind = args.data_kind
    del frame
    _json(args.out / "data_profile.json", profile)
    configuration = {
        "random_state": args.seed, "n_memory_vectors": args.memory_vectors,
        "n_neighbors": args.neighbors, "max_normal_samples": args.max_normal_samples,
        "normal_per_failure": args.normal_per_failure, "n_jobs": 1,
    }
    print(f"Training on {len(train):,} rows; evaluating {len(test):,} original-distribution rows.", flush=True)
    detector = HDDDetector(**configuration).fit(train[SMART_COLUMNS], train.failure)
    results = _predict_batches(detector, test, args.batch_size)
    metrics = {name: compute_metrics(test.failure, values["predictions"], values["scores"])
               for name, values in results.items()}
    source_hash = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source_hash.update(path.name.encode())
        source_hash.update(path.read_bytes())
    summary = {
        "data_kind": data_kind, "target": "failure on the snapshot day",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split, "models": metrics, "configuration": configuration,
        "fit": detector.fit_summary_, "source_sha256": source_hash.hexdigest(),
        "versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]},
        "python_version": sys.version.split()[0],
        "limitations": [
            "Same-day failure classification does not establish advance warning or remaining useful life.",
            "Classifier scores after undersampling are not calibrated fleet failure probabilities.",
            "Anomaly thresholds were estimated in-sample; actual false-positive rates are measured on the test set.",
            "Grouped evaluation isolates drives but does not establish chronological generalization.",
        ],
    }
    detector.save(args.out / "model.joblib")
    _prediction_frame(test, results).to_csv(args.out / "test_predictions.csv", index=False)
    plot_evaluation(test.failure, results, args.out / "curves.png")
    summary["elapsed_seconds"] = round(time.monotonic() - started, 3)
    _json(args.out / "metrics.json", summary)
    for name, result in metrics.items():
        print(f"{name}: precision={result['precision']:.4f} recall={result['recall']:.4f} "
              f"F1={result['f1']:.4f} AP={result['average_precision']}")
    print(f"Run saved to {args.out.resolve()}")
    return 0


def _predict(args):
    from .model import HDDDetector
    if not args.trust_model:
        raise ValueError("Loading joblib can execute code. Use --trust-model only for a model you trust.")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}")
    detector = HDDDetector.load(args.model)
    headers = pd.read_csv(args.input, nrows=0).columns
    if not set(SMART_COLUMNS) & set(headers):
        raise ValueError("Input contains no recognized SMART columns")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    # Validate and finish inference before creating the final output filename.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="") as temporary:
        for chunk in pd.read_csv(args.input, chunksize=args.batch_size,
                                 dtype={"serial_number": "string", "model": "string"}):
            if chunk.empty:
                continue
            features = chunk.reindex(columns=SMART_COLUMNS).copy()
            result = detector.predict(features)
            _prediction_frame(chunk, result).to_csv(temporary, index=False, header=count == 0)
            count += len(chunk)
        if not count:
            raise ValueError("Input CSV contains no rows")
        temporary.seek(0)
        with args.out.open("x", encoding="utf-8", newline="") as output:
            shutil.copyfileobj(temporary, output)
    print(f"Saved {count:,} predictions to {args.out.resolve()}")
    return 0


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _predict(args) if args.command == "predict" else _train(args)
    except (ValueError, OSError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
