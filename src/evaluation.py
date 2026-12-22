"""Classification metrics and stratified K-fold splitting implemented with numpy."""

import numpy as np


def _as_label_arrays(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of the same length")
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on empty arrays")
    return y_true, y_pred


def accuracy_score(y_true, y_pred):
    y_true, y_pred = _as_label_arrays(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None):
    """Counts with actual labels on rows and predicted labels on columns."""
    y_true, y_pred = _as_label_arrays(y_true, y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    index = {label: position for position, label in enumerate(labels.tolist())}

    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for actual, predicted in zip(y_true.tolist(), y_pred.tolist(), strict=True):
        matrix[index[actual], index[predicted]] += 1
    return matrix


def precision_recall_f1(y_true, y_pred, positive_label=1):
    """Precision, recall and F1 for ``positive_label`` (0.0 when undefined)."""
    y_true, y_pred = _as_label_arrays(y_true, y_pred)
    true_positive = int(np.sum((y_pred == positive_label) & (y_true == positive_label)))
    predicted_positive = int(np.sum(y_pred == positive_label))
    actual_positive = int(np.sum(y_true == positive_label))

    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / actual_positive if actual_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)


def stratified_k_fold(y, n_splits=5, random_state=None):
    """Return ``[(train_indices, validation_indices), ...]`` with class balance.

    Each class is shuffled with a local generator and dealt round-robin into
    the folds, so fold class proportions differ by at most one sample.
    """
    y = np.asarray(y)
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError(f"n_splits must be an int >= 2, got {n_splits!r}")

    _, y_index, counts = np.unique(y, return_inverse=True, return_counts=True)
    if np.any(counts < n_splits):
        raise ValueError(f"Every class needs at least n_splits={n_splits} samples")

    rng = np.random.default_rng(random_state)
    fold_of = np.empty(len(y), dtype=int)
    offset = 0
    for class_index in range(len(counts)):
        members = rng.permutation(np.flatnonzero(y_index == class_index))
        fold_of[members] = (offset + np.arange(len(members))) % n_splits
        offset += len(members)

    return [
        (np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold))
        for fold in range(n_splits)
    ]
