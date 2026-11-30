from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hdd_failure import data


def rows(drives=20):
    return pd.DataFrame([
        {"date": f"2025-01-0{day}", "serial_number": f"disk-{i}",
         "model": "A" if i % 2 else "B", "failure": int(i < 6 and day == 2),
         "smart_5_raw": float(i)}
        for i in range(drives) for day in (1, 2)
    ])


def test_model_filter_applies_to_failures_too(tmp_path):
    rows().to_csv(tmp_path / "input.csv", index=False)
    df, profile = data.load_dataset([tmp_path], target_model="A", chunk_size=7)
    assert set(df.model) == {"A"}
    assert len(df) == 20
    assert int(df.failure.sum()) == 3
    assert profile["raw_rows"] == 40
    assert profile["selected_rows"] == 20


def test_split_never_shares_drives_and_does_not_balance_test():
    df = rows(200)
    train, test, info = data.split_by_drive(df, test_size=0.25, random_state=42)
    assert not set(train.serial_number) & set(test.serial_number)
    assert len(train) + len(test) == len(df)
    assert test.failure.mean() < 0.1
    assert info["shared_drives"] == 0
    _, again, _ = data.split_by_drive(df, test_size=0.25, random_state=42)
    pd.testing.assert_frame_equal(test, again)


def test_read_order_is_stable_and_collects_all_files(tmp_path):
    df = rows()
    df.iloc[:20].to_csv(tmp_path / "z.csv", index=False)
    df.iloc[20:].to_csv(tmp_path / "a.csv", index=False)
    loaded, profile = data.load_dataset([tmp_path, tmp_path], chunk_size=9)
    assert len(loaded) == 40
    assert profile["source_files"] == ["a.csv", "z.csv"]
    assert profile["source_file_count"] == 2


def test_duplicate_and_invalid_smart_values_are_reported(tmp_path):
    df = rows()
    df.loc[0, "smart_5_raw"] = np.inf
    df.loc[1, "smart_5_raw"] = -1
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True)
    df.to_csv(tmp_path / "input.csv", index=False)
    loaded, profile = data.load_dataset([tmp_path])
    assert len(loaded) == 40
    assert profile["duplicate_rows_removed"] == 1
    assert profile["invalid_smart_counts"]["smart_5_raw"] == 2
    assert loaded.smart_5_raw.isna().sum() == 2
    assert loaded.smart_9_raw.isna().all()


def test_conflicting_duplicate_drive_day_is_rejected(tmp_path):
    df = rows()
    conflict = df.iloc[[0]].copy()
    conflict["failure"] = 1
    pd.concat([df, conflict]).to_csv(tmp_path / "input.csv", index=False)
    with pytest.raises(ValueError, match="conflicting"):
        data.load_dataset([tmp_path])


@pytest.mark.parametrize("column,value", [("failure", 2), ("date", "bad"),
                                         ("serial_number", None)])
def test_invalid_metadata_fails_instead_of_skipping_rows(tmp_path, column, value):
    df = rows()
    df.loc[0, column] = value
    df.to_csv(tmp_path / "input.csv", index=False)
    with pytest.raises(ValueError):
        data.load_dataset([tmp_path])


def test_temporal_split_is_chronological():
    train, test, info = data.split_temporally(rows(), cutoff="2025-01-02")
    assert pd.to_datetime(train.date).max() < pd.to_datetime(test.date).min()
    assert info["strategy"] == "temporal"


def test_directory_list_paths_are_relative_to_the_list_file(tmp_path):
    (tmp_path / "data").mkdir()
    config = tmp_path / "dirs.txt"
    config.write_text("# Local data\n\ndata\n", encoding="utf-8")
    assert data.read_directories(config) == [tmp_path / "data"]


def test_too_few_failure_drives_has_actionable_error():
    with pytest.raises(ValueError, match="at least two"):
        data.split_by_drive(rows(1))


@pytest.mark.parametrize("bad_date", [20250101, "2025-01-01T12:00:00", "2025-1-1"])
def test_snapshot_date_must_be_iso_day(tmp_path, bad_date):
    df = rows()
    df.loc[0, "date"] = bad_date
    df.to_csv(tmp_path / "input.csv", index=False)
    with pytest.raises(ValueError, match="date"):
        data.load_dataset([tmp_path])


def test_invalid_measurements_do_not_hide_conflicting_source_records(tmp_path):
    df = rows()
    df.loc[0, "smart_5_raw"] = -1
    other = df.iloc[[0]].copy()
    other["smart_5_raw"] = -2
    pd.concat([df, other]).to_csv(tmp_path / "input.csv", index=False)
    with pytest.raises(ValueError, match="conflicting"):
        data.load_dataset([tmp_path])


def test_noncanonical_drive_identifiers_cannot_bypass_group_isolation(tmp_path):
    df = rows()
    df.loc[0, "serial_number"] = " disk-0 "
    df.to_csv(tmp_path / "input.csv", index=False)
    with pytest.raises(ValueError, match="whitespace"):
        data.load_dataset([tmp_path])
