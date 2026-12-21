"""The vectorised split search must pick exactly the splits of a brute-force scan."""

import numpy as np
import pytest

from src.models import DecisionTree


class BruteForceTree(DecisionTree):
    """Reference: score every threshold separately (the original algorithm)."""

    def _find_best_split(self, X, y, feature_indices):
        n_samples = X.shape[0]
        best_gain = -1
        best_split = None
        current_impurity = self._compute_impurity(y)

        for feature in feature_indices:
            values = X[:, feature]
            for threshold in np.unique(values):
                left_mask = values <= threshold
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                gain = current_impurity - (
                    (n_left / n_samples) * self._compute_impurity(y[left_mask])
                    + (n_right / n_samples) * self._compute_impurity(y[~left_mask])
                )
                if gain > best_gain:
                    best_gain = gain
                    best_split = {"feature": feature, "threshold": threshold}
                    best_split["gain"] = gain

        return best_split


def _structure(node):
    if node.is_leaf:
        return ("leaf", node.samples, node.value)
    return (
        node.feature_index,
        float(node.threshold),
        _structure(node.left),
        _structure(node.right),
    )


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("min_samples_leaf", [1, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_classification_trees_are_identical(
    criterion, n_classes, min_samples_leaf, seed
):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 6, size=(160, 4)).astype(float)  # many tied values
    y = (X[:, 0] + X[:, 1] + rng.integers(0, 3, 160)) % n_classes

    params = {
        "criterion": criterion,
        "min_samples_leaf": min_samples_leaf,
        "max_features": 2,
        "random_state": seed,
    }
    fast = DecisionTree(**params).fit(X, y)
    reference = BruteForceTree(**params).fit(X, y)

    assert _structure(fast.root) == _structure(reference.root)
    np.testing.assert_array_equal(
        fast.feature_importances_, reference.feature_importances_
    )


def test_regression_trees_are_identical_on_continuous_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 3))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=150)

    params = {"task": "regression", "max_depth": 6, "min_samples_leaf": 2}
    fast = DecisionTree(**params).fit(X, y)
    reference = BruteForceTree(**params).fit(X, y)

    assert _structure(fast.root) == _structure(reference.root)
