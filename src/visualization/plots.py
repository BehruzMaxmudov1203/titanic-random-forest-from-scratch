"""Result plots.

Every ``plot_*`` function builds and returns a :class:`matplotlib.figure.Figure`
without touching global pyplot state, so importing this module has no side
effects and nothing is ever shown interactively. :func:`save_result_plots`
writes the figures into an existing directory chosen by the caller.
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def save_figure(fig, path, dpi=160):
    """Save ``fig`` to ``path`` (the parent directory must exist)."""
    path = Path(path)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    return path


def plot_feature_importance(feature_names, importances):
    """Horizontal bar chart of feature importances, largest at the top."""
    importances = np.asarray(importances, dtype=float)
    sorted_indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[index] for index in sorted_indices]
    sorted_importances = importances[sorted_indices]

    fig = Figure(figsize=(10, 6))
    ax = fig.subplots()
    ax.barh(sorted_names[::-1], sorted_importances[::-1], color="#2f80ed")
    ax.set_title("Feature Importance (mean decrease in impurity)")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.25)
    return fig


def plot_confusion_matrix(y_true, y_pred):
    """Confusion matrix with actual labels on rows and predictions on columns."""
    labels = np.unique(np.concatenate([y_true, y_pred]))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    label_to_index = {label: index for index, label in enumerate(labels)}

    for actual, predicted in zip(y_true, y_pred, strict=True):
        matrix[label_to_index[actual], label_to_index[predicted]] += 1

    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)

    # The colour scale spans [min, max], so dark cells are above its midpoint.
    midpoint = (matrix.max() + matrix.min()) / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > midpoint else "black",
            )

    return fig


def _grouped_bar_chart(first, second, labels, names, colors, title):
    """Side-by-side class counts for two label arrays."""
    first_counts = [np.sum(first == label) for label in labels]
    second_counts = [np.sum(second == label) for label in labels]
    x_positions = np.arange(len(labels))
    width = 0.36

    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    ax.bar(
        x_positions - width / 2, first_counts, width, label=names[0], color=colors[0]
    )
    ax.bar(
        x_positions + width / 2, second_counts, width, label=names[1], color=colors[1]
    )
    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Samples")
    ax.set_xticks(x_positions, labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    return fig


def plot_class_distribution(y_train, y_test):
    """Class counts in the training and test splits."""
    labels = np.unique(np.concatenate([y_train, y_test]))
    return _grouped_bar_chart(
        y_train,
        y_test,
        labels,
        names=("Train", "Test"),
        colors=("#27ae60", "#f2994a"),
        title="Class Distribution",
    )


def plot_prediction_distribution(y_true, y_pred):
    """Actual versus predicted class counts on the test split."""
    labels = np.unique(np.concatenate([y_true, y_pred]))
    return _grouped_bar_chart(
        y_true,
        y_pred,
        labels,
        names=("Actual", "Predicted"),
        colors=("#9b51e0", "#eb5757"),
        title="Actual vs Predicted Distribution",
    )


def save_result_plots(
    output_dir,
    feature_names,
    feature_importances,
    y_train,
    y_test,
    y_pred,
):
    """Save the four result plots into ``output_dir / "plots"``.

    The ``plots`` directory must already exist (the CLI creates it).
    Returns the list of written paths.
    """
    plot_dir = Path(output_dir) / "plots"
    figures = {
        "feature_importance.png": plot_feature_importance(
            feature_names, feature_importances
        ),
        "confusion_matrix.png": plot_confusion_matrix(y_test, y_pred),
        "class_distribution.png": plot_class_distribution(y_train, y_test),
        "prediction_distribution.png": plot_prediction_distribution(y_test, y_pred),
    }
    return [save_figure(fig, plot_dir / name) for name, fig in figures.items()]
