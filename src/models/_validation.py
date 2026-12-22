"""Parameter and input validation shared by the tree models."""

import numbers

import numpy as np

TASKS = {"classification", "regression"}
CRITERIA = {"gini", "entropy"}
MAX_FEATURES_STRINGS = {"sqrt", "log2"}


class NotFittedError(ValueError, AttributeError):
    """Raised when a model is used before ``fit`` was called."""


def _is_int(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def check_int(name, value, minimum, allow_none=False):
    if value is None and allow_none:
        return
    if not _is_int(value) or value < minimum:
        expected = f"an int >= {minimum}" + (" or None" if allow_none else "")
        raise ValueError(f"{name} must be {expected}, got {value!r}")


def check_tree_params(
    max_depth, min_samples_split, min_samples_leaf, max_features, criterion, task
):
    check_int("max_depth", max_depth, 1, allow_none=True)
    check_int("min_samples_split", min_samples_split, 2)
    check_int("min_samples_leaf", min_samples_leaf, 1)

    if task not in TASKS:
        raise ValueError(f"task must be one of {sorted(TASKS)}, got {task!r}")
    if task == "classification" and criterion not in CRITERIA:
        raise ValueError(
            f"criterion must be one of {sorted(CRITERIA)}, got {criterion!r}"
        )

    if max_features is None or max_features in MAX_FEATURES_STRINGS:
        return
    if _is_int(max_features):
        check_int("max_features", max_features, 1)
        return
    if isinstance(max_features, float) and 0.0 < max_features <= 1.0:
        return
    raise ValueError(
        "max_features must be None, 'sqrt', 'log2', an int >= 1 or a float in "
        f"(0, 1], got {max_features!r}"
    )


def resolve_max_features(max_features, n_features):
    if max_features is None:
        return n_features
    if max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if max_features == "log2":
        return max(1, int(np.log2(n_features)))
    if isinstance(max_features, float):
        return max(1, int(max_features * n_features))
    return min(n_features, int(max_features))


def check_X(X, n_features=None):
    """Return ``X`` as a finite 2D float array."""
    try:
        X = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("X must contain numeric values only") from error

    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array, got {X.ndim}D")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X must have at least one row and one column, got {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(
            f"X has {X.shape[1]} features, but the model was fitted with {n_features}"
        )

    return X


def check_X_y(X, y, task):
    X = check_X(X)
    y = np.asarray(y)

    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(f"y must be a 1D array, got shape {y.shape}")
    if len(y) != X.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but y has {len(y)} values")

    if task == "regression":
        try:
            y = y.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("y must be numeric for regression") from error
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or infinite values")
    elif y.dtype.kind == "f" and not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN or infinite values")

    return X, y


def encode_labels(y, classes=None):
    """Map labels to ``0..n_classes-1`` using the sorted ``classes``."""
    if classes is None:
        classes = np.unique(y)
    else:
        classes = np.asarray(classes)
        if np.any(classes[1:] <= classes[:-1]):
            raise ValueError("classes must be sorted and unique")

    encoded = np.searchsorted(classes, y)
    encoded = np.clip(encoded, 0, len(classes) - 1)
    if not np.all(classes[encoded] == y):
        raise ValueError("y contains labels that are not in classes")

    return classes, encoded
