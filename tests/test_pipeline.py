"""End-to-end smoke tests of the pipeline and the CLI."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.pipeline import load_and_split, predict_survival, train_random_forest
from tests.synthetic import make_titanic_like_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("run")
    return train_random_forest(output_dir=output_dir, n_estimators=5, cv_folds=2)


def test_pipeline_writes_all_artifacts(small_run):
    output_dir = small_run["metrics_path"].parent
    expected = [
        "metrics.json",
        "titanic_train_processed.csv",
        "titanic_test_processed.csv",
        "plots/feature_importance.png",
        "plots/confusion_matrix.png",
        "plots/class_distribution.png",
        "plots/prediction_distribution.png",
    ]
    for name in expected:
        assert (output_dir / name).is_file(), name


def test_metrics_file_is_consistent_with_the_run(small_run):
    metrics = json.loads(small_run["metrics_path"].read_text(encoding="utf-8"))

    assert metrics["test"]["accuracy"] == round(small_run["accuracy"], 4)
    assert metrics["split"]["n_train"] == 1047
    assert metrics["split"]["n_test"] == 262
    assert sum(map(sum, metrics["test"]["confusion_matrix"]["matrix"])) == 262
    assert len(metrics["cross_validation"]["fold_accuracy"]) == 2
    assert not {"boat", "body"} & {name.casefold() for name in metrics["features"]}
    assert metrics["excluded_columns"]["post_outcome_leakage"] == ["boat", "body"]


def test_metrics_file_contains_no_absolute_paths(small_run):
    text = small_run["metrics_path"].read_text(encoding="utf-8")
    assert str(PROJECT_ROOT) not in text
    assert str(small_run["metrics_path"].parent) not in text


def test_inference_on_raw_rows_matches_the_evaluated_predictions(small_run):
    split = load_and_split()
    keep = [i for i, name in enumerate(split.header) if name != "survived"]
    rows = split.test_rows[:, keep]
    header = [split.header[i] for i in keep]

    predictions = predict_survival(
        small_run["model"], small_run["preprocessor"], rows, header
    )
    np.testing.assert_array_equal(predictions, small_run["y_pred"])


def test_pipeline_is_deterministic(tmp_path, small_run):
    again = train_random_forest(output_dir=tmp_path, n_estimators=5, cv_folds=2)
    assert again["metrics"] == small_run["metrics"]


def test_pipeline_runs_on_another_csv_with_the_same_columns(tmp_path):
    data, header = make_titanic_like_rows(n_rows=120, seed=3)
    csv_path = tmp_path / "synthetic.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(data.tolist())

    result = train_random_forest(
        csv_path=csv_path, output_dir=tmp_path / "out", n_estimators=3, cv_folds=0
    )
    assert "cross_validation" not in result["metrics"]
    assert result["metrics"]["dataset"]["path"] == "synthetic.csv"


def test_missing_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        train_random_forest(csv_path=tmp_path / "missing.csv", output_dir=tmp_path)


def test_cli_smoke(tmp_path):
    output_dir = tmp_path / "cli"
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            "--n-estimators",
            "3",
            "--cv-folds",
            "0",
            "--output-dir",
            str(output_dir),
            "--log-level",
            "WARNING",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (output_dir / "metrics.json").is_file()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cli"]


def test_cli_rejects_invalid_cv_folds(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--cv-folds", "1"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "cv-folds" in completed.stderr
