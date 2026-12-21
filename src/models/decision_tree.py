import numpy as np

from ._validation import (
    NotFittedError,
    check_tree_params,
    check_X,
    check_X_y,
    encode_labels,
    resolve_max_features,
)


class Node:
    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.is_leaf = False
        self.gain = 0
        self.samples = 0
        self.probs = None


class DecisionTree:
    """CART-style decision tree for classification and regression.

    Splits are chosen by the largest impurity decrease (Gini or entropy for
    classification, variance for regression). A sample goes left when
    ``x[feature] <= threshold``; thresholds are observed feature values.

    ``random_state`` (``None``, an int or a ``numpy.random.Generator``)
    controls the random feature subset drawn at each split when
    ``max_features`` is smaller than the number of features.
    """

    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        criterion="gini",
        task="classification",
        random_state=None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.task = task
        self.random_state = random_state
        self.root = None
        self.n_features = None
        self.n_classes = None
        self.classes_ = None
        self.feature_importances = None

    @property
    def feature_importances_(self):
        return self.feature_importances

    @property
    def n_features_in_(self):
        return self.n_features

    def _check_params(self):
        check_tree_params(
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
            self.max_features,
            self.criterion,
            self.task,
        )

    def fit(self, X, y, classes=None):
        """Grow the tree on ``X`` and ``y``.

        For classification, ``classes`` (sorted unique labels) can be passed
        so that ``predict_proba`` has one column per class even when some
        classes are missing from ``y`` (for example in a bootstrap sample).
        """
        self._check_params()
        X, y = check_X_y(X, y, self.task)
        self.n_features = X.shape[1]
        max_features = resolve_max_features(self.max_features, self.n_features)
        self._rng = np.random.default_rng(self.random_state)

        if self.task == "classification":
            self.classes_, y = encode_labels(y, classes)
            self.n_classes = len(self.classes_)

        self.root = self._grow_tree(X, y, depth=0, max_features=max_features)

        self.feature_importances = np.zeros(self.n_features)
        self._compute_feature_importance(self.root)
        total = np.sum(self.feature_importances)

        if total > 0:
            self.feature_importances /= total

        return self

    def _grow_tree(self, X, y, depth, max_features):
        n_samples = X.shape[0]

        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or n_samples < self.min_samples_split
            or (self.task == "classification" and len(np.unique(y)) == 1)
            or (self.task == "regression" and np.var(y) < 1e-7)
        ):
            return self._create_leaf(y)

        if max_features < self.n_features:
            feature_indices = self._rng.choice(
                self.n_features,
                max_features,
                replace=False,
            )
        else:
            feature_indices = np.arange(self.n_features)

        best_split = self._find_best_split(X, y, feature_indices)

        if best_split is None or best_split["gain"] <= 0:
            return self._create_leaf(y)

        left_mask = X[:, best_split["feature"]] <= best_split["threshold"]
        right_mask = ~left_mask

        node = Node()
        node.feature_index = best_split["feature"]
        node.threshold = best_split["threshold"]
        node.left = self._grow_tree(X[left_mask], y[left_mask], depth + 1, max_features)
        node.right = self._grow_tree(
            X[right_mask], y[right_mask], depth + 1, max_features
        )
        node.gain = best_split["gain"]
        node.samples = n_samples
        node.is_leaf = False

        return node

    def _find_best_split(self, X, y, feature_indices):
        """Best ``(feature, threshold)`` by impurity decrease.

        Every distinct feature value is a candidate threshold (``x <= t``
        goes left). Per feature the samples are sorted once and the child
        impurities of all thresholds come from cumulative class counts
        (or sums for regression), which gives the same result as scoring
        each threshold separately. Ties keep the first candidate in
        (feature order, ascending threshold) order.
        """
        n_samples = X.shape[0]
        best_gain = -1
        best_split = None
        current_impurity = self._compute_impurity(y)

        if self.task == "classification":
            targets = np.zeros((n_samples, self.n_classes))
            targets[np.arange(n_samples), y] = 1.0
        else:
            # Centring keeps the running sums of squares well conditioned.
            centred = y - np.mean(y)
            targets = np.column_stack([centred, centred**2])

        for feature in feature_indices:
            values = X[:, feature]
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]

            # Last position of each distinct value except the maximum
            # (splitting at the maximum would leave the right side empty).
            boundaries = np.flatnonzero(sorted_values[1:] != sorted_values[:-1])
            n_left = boundaries + 1
            n_right = n_samples - n_left
            valid = (n_left >= self.min_samples_leaf) & (
                n_right >= self.min_samples_leaf
            )
            if not np.any(valid):
                continue

            cumulative = np.cumsum(targets[order], axis=0)
            left = cumulative[boundaries]
            right = cumulative[-1] - left

            weighted_impurity = (n_left / n_samples) * self._impurity_from_stats(
                left, n_left
            ) + (n_right / n_samples) * self._impurity_from_stats(right, n_right)
            gains = current_impurity - weighted_impurity
            gains[~valid] = -np.inf

            position = int(np.argmax(gains))
            if gains[position] > best_gain:
                best_gain = gains[position]
                best_split = {
                    "feature": feature,
                    "threshold": sorted_values[boundaries[position]],
                    "gain": gains[position],
                }

        return best_split

    def _impurity_from_stats(self, stats, counts):
        """Impurity of many candidate children at once.

        ``stats`` holds class counts (classification) or the sums of the
        centred target and its square (regression) for each child.
        """
        if self.task == "regression":
            mean = stats[:, 0] / counts
            return np.maximum(stats[:, 1] / counts - mean**2, 0.0)

        probs = stats / counts[:, None]

        if self.criterion == "gini":
            return 1 - np.sum(probs**2, axis=1)

        safe = np.where(probs > 0, probs, 1.0)
        return -np.sum(np.where(probs > 0, probs * np.log2(safe), 0.0), axis=1)

    def _compute_impurity(self, y):
        if len(y) == 0:
            return 0

        if self.task == "regression":
            return np.var(y)

        probs = np.bincount(y, minlength=self.n_classes) / len(y)

        if self.criterion == "gini":
            return 1 - np.sum(probs**2)

        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))

    def _create_leaf(self, y):
        node = Node()
        node.is_leaf = True
        node.samples = len(y)

        if self.task == "classification":
            counts = np.bincount(y, minlength=self.n_classes)
            node.value = int(np.argmax(counts))
            node.probs = counts / len(y)
        else:
            node.value = float(np.mean(y))

        return node

    def _check_is_fitted(self):
        if self.root is None:
            raise NotFittedError(
                f"This {type(self).__name__} is not fitted yet. Call fit() first."
            )

    def _leaf(self, row):
        node = self.root
        while not node.is_leaf:
            go_left = row[node.feature_index] <= node.threshold
            node = node.left if go_left else node.right
        return node

    def _leaves(self, X):
        self._check_is_fitted()
        X = check_X(X, self.n_features)
        return [self._leaf(row) for row in X]

    def _predict_encoded(self, X):
        """Leaf values: class indices for classification, means for regression."""
        return np.array([leaf.value for leaf in self._leaves(X)])

    def predict(self, X):
        values = self._predict_encoded(X)
        if self.task == "classification":
            return self.classes_[values]
        return values

    def predict_proba(self, X):
        """Class probabilities, shape ``(n_samples, n_classes)``."""
        if self.task != "classification":
            raise ValueError("predict_proba only for classification")

        return np.array([leaf.probs for leaf in self._leaves(X)])

    def _compute_feature_importance(self, node):
        if node is None or node.is_leaf:
            return

        self.feature_importances[node.feature_index] += node.gain * node.samples
        self._compute_feature_importance(node.left)
        self._compute_feature_importance(node.right)
