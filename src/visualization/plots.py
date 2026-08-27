from pathlib import Path
import os

matplotlib_config_dir = Path.cwd() / "outputs" / ".matplotlib"
matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config_dir))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_feature_importance(feature_names, importances, output_dir):
    sorted_indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[index] for index in sorted_indices]
    sorted_importances = importances[sorted_indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(sorted_names[::-1], sorted_importances[::-1], color="#2f80ed")
    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.25)

    return _save_figure(fig, output_dir / "feature_importance.png")


def _plot_confusion_matrix(y_test, y_pred, output_dir):
    labels = np.unique(np.concatenate([y_test, y_pred]))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    label_to_index = {label: index for index, label in enumerate(labels)}

    for actual, predicted in zip(y_test, y_pred):
        matrix[label_to_index[actual], label_to_index[predicted]] += 1

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
            )

    return _save_figure(fig, output_dir / "confusion_matrix.png")


def _plot_class_distribution(y_train, y_test, output_dir):
    labels = np.unique(np.concatenate([y_train, y_test]))
    train_counts = [np.sum(y_train == label) for label in labels]
    test_counts = [np.sum(y_test == label) for label in labels]
    x_positions = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x_positions - width / 2, train_counts, width, label="Train", color="#27ae60")
    ax.bar(x_positions + width / 2, test_counts, width, label="Test", color="#f2994a")
    ax.set_title("Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Samples")
    ax.set_xticks(x_positions, labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    return _save_figure(fig, output_dir / "class_distribution.png")


def _plot_prediction_distribution(y_test, y_pred, output_dir):
    labels = np.unique(np.concatenate([y_test, y_pred]))
    actual_counts = [np.sum(y_test == label) for label in labels]
    predicted_counts = [np.sum(y_pred == label) for label in labels]
    x_positions = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(
        x_positions - width / 2,
        actual_counts,
        width,
        label="Actual",
        color="#9b51e0",
    )
    ax.bar(
        x_positions + width / 2,
        predicted_counts,
        width,
        label="Predicted",
        color="#eb5757",
    )
    ax.set_title("Actual vs Predicted Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Samples")
    ax.set_xticks(x_positions, labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    return _save_figure(fig, output_dir / "prediction_distribution.png")


def save_result_plots(
    output_dir,
    feature_names,
    feature_importances,
    y_train,
    y_test,
    y_pred,
):
    """Save model result plots and return the generated paths."""
    plot_dir = Path(output_dir) / "plots"

    return [
        _plot_feature_importance(feature_names, feature_importances, plot_dir),
        _plot_confusion_matrix(y_test, y_pred, plot_dir),
        _plot_class_distribution(y_train, y_test, plot_dir),
        _plot_prediction_distribution(y_test, y_pred, plot_dir),
    ]
