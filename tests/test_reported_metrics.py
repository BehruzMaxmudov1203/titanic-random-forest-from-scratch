"""The README must report exactly what the pipeline writes to outputs/metrics.json."""

import json
import re
from pathlib import Path

import pytest

from src.pipeline import train_random_forest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"
README_PATH = PROJECT_ROOT / "README.md"

TABLE_ROW = re.compile(r"^\|[^|]+\|\s*([0-9.]+)\s*\|\s*`([a-z0-9_.]+)`\s*\|\s*$")
MATRIX_ROW = re.compile(r"^Actual (\d)\s+(\d+)\s+(\d+)\s*$")


def _lookup(metrics, dotted_key):
    value = metrics
    for part in dotted_key.split("."):
        value = value[part]
    return value


@pytest.fixture(scope="module")
def committed_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def readme_lines():
    return README_PATH.read_text(encoding="utf-8").splitlines()


def test_readme_results_table_matches_metrics_file(committed_metrics, readme_lines):
    rows = [match.groups() for line in readme_lines if (match := TABLE_ROW.match(line))]

    assert len(rows) >= 8
    for value, key in rows:
        assert float(value) == pytest.approx(_lookup(committed_metrics, key)), key


def test_readme_confusion_matrix_matches_metrics_file(committed_metrics, readme_lines):
    matrix = committed_metrics["test"]["confusion_matrix"]["matrix"]
    rows = [
        match.groups() for line in readme_lines if (match := MATRIX_ROW.match(line))
    ]

    assert [[int(a), int(b)] for _, a, b in rows] == matrix


def test_committed_metrics_have_no_post_outcome_features(committed_metrics):
    features = {name.casefold() for name in committed_metrics["features"]}
    assert not {"boat", "body"} & features
    assert not {"boat", "body"} & {
        name.casefold() for name in committed_metrics["feature_importances"]["values"]
    }


@pytest.mark.slow
def test_pipeline_reproduces_the_committed_metrics(tmp_path, committed_metrics):
    result = train_random_forest(output_dir=tmp_path)
    assert result["metrics"] == committed_metrics
