"""Plotting code must be side-effect free and return figures."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_prediction_distribution,
    save_result_plots,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_importing_the_package_creates_no_files(tmp_path):
    code = (
        "import src.visualization, src.pipeline, src.models, src.preprocessing, src.io"
    )
    env_path = str(PROJECT_ROOT)
    subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {env_path!r}); {code}"],
        cwd=tmp_path,
        check=True,
    )
    assert list(tmp_path.iterdir()) == []


def test_library_code_never_calls_pyplot_show():
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "plt.show(" not in text, path
        assert "print(" not in text, path


def test_plot_functions_return_figures():
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    figures = [
        plot_feature_importance(["a", "b"], np.array([0.3, 0.7])),
        plot_confusion_matrix(y_true, y_pred),
        plot_class_distribution(y_true, y_pred),
        plot_prediction_distribution(y_true, y_pred),
    ]
    assert all(isinstance(fig, Figure) for fig in figures)


def test_save_result_plots_writes_four_pngs(tmp_path):
    (tmp_path / "plots").mkdir()
    y = np.array([0, 1, 1, 0])
    paths = save_result_plots(tmp_path, ["a", "b"], np.array([0.4, 0.6]), y, y, y)
    assert len(paths) == 4
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)
