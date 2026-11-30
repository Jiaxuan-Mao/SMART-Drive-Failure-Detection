import json
import subprocess
import sys
from pathlib import Path


def run(*args):
    return subprocess.run([sys.executable, "-m", "hdd_failure", *map(str, args)],
                          capture_output=True, text=True)


def test_help_lists_reproducible_workflows():
    result = run("--help")
    assert result.returncode == 0, result.stderr
    assert all(word in result.stdout for word in ["train", "demo", "predict"])


def test_predict_requires_explicit_trust_before_loading_serialized_code(tmp_path):
    result = run("predict", "--model", tmp_path / "missing.joblib",
                 "--input", tmp_path / "missing.csv", "--out", tmp_path / "result.csv")
    assert result.returncode == 2
    assert "--trust-model" in result.stderr


def test_demo_end_to_end_and_overwrite_protection(tmp_path):
    destination = tmp_path / "demo"
    result = run("demo", "--out", destination, "--seed", "42")
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((destination / "metrics.json").read_text())
    assert metrics["data_kind"] == "synthetic"
    assert metrics["split"]["shared_drives"] == 0
    assert "hybrid_knn" in metrics["models"]
    assert (destination / "model.joblib").is_file()
    assert (destination / "curves.png").is_file()
    first = (destination / "metrics.json").read_bytes()
    again = run("demo", "--out", destination)
    assert again.returncode != 0
    assert (destination / "metrics.json").read_bytes() == first


def test_cli_saved_model_predicts_unlabelled_snapshots(tmp_path):
    import pandas as pd
    destination = tmp_path / "demo"
    assert run("demo", "--out", destination).returncode == 0
    input_path = tmp_path / "new.csv"
    frame = pd.read_csv(destination / "synthetic_data" / "snapshots.csv").head(10)
    frame["serial_number"] = [f"{i:04d}" for i in range(10)]
    frame.drop(columns="failure").to_csv(input_path, index=False)
    output = tmp_path / "predictions.csv"
    result = run("predict", "--model", destination / "model.joblib", "--trust-model",
                 "--input", input_path, "--out", output, "--batch-size", "3")
    assert result.returncode == 0, result.stdout + result.stderr
    predicted = pd.read_csv(output, dtype={"serial_number": "string"})
    assert len(predicted) == len(frame)
    assert "hybrid_knn_prediction" in predicted
    assert "hybrid_knn_score" in predicted
    assert list(predicted.serial_number) == list(frame.serial_number)
