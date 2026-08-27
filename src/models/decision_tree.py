import numpy as np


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
    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        criterion="gini",
        task="classification",
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.task = task
        self.root = None
        self.n_features = None
        self.n_classes = None
        self.feature_importances = None

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.n_features = X.shape[1]
        max_features = self._resolve_max_features()

        if self.task == "classification":
            y = y.astype(int)
            self.n_classes = len(np.unique(y))

        self.root = self._grow_tree(X, y, depth=0, max_features=max_features)

        self.feature_importances = np.zeros(self.n_features)
        self._compute_feature_importance(self.root)
        total = np.sum(self.feature_importances)

        if total > 0:
            self.feature_importances /= total

        return self

    def _resolve_max_features(self):
        if self.max_features is None:
            return self.n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(self.n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(self.n_features)))
        return min(self.n_features, max(1, int(self.max_features)))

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
            feature_indices = np.random.choice(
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

        if (
            np.sum(left_mask) < self.min_samples_leaf
            or np.sum(right_mask) < self.min_samples_leaf
        ):
            return self._create_leaf(y)

        left_subtree = self._grow_tree(
            X[left_mask],
            y[left_mask],
            depth + 1,
            max_features,
        )
        right_subtree = self._grow_tree(
            X[right_mask],
            y[right_mask],
            depth + 1,
            max_features,
        )

        node = Node()
        node.feature_index = best_split["feature"]
        node.threshold = best_split["threshold"]
        node.left = left_subtree
        node.right = right_subtree
        node.gain = best_split["gain"]
        node.samples = n_samples
        node.is_leaf = False

        return node

    def _find_best_split(self, X, y, feature_indices):
        n_samples = X.shape[0]
        best_gain = -1
        best_split = None

        if self.task == "classification":
            current_impurity = self._compute_impurity(y)
        else:
            current_impurity = np.var(y)

        for feature in feature_indices:
            values = X[:, feature]
            unique_values = np.unique(values)

            for threshold in unique_values:
                left_mask = values <= threshold
                right_mask = ~left_mask

                if (
                    np.sum(left_mask) < self.min_samples_leaf
                    or np.sum(right_mask) < self.min_samples_leaf
                ):
                    continue

                y_left = y[left_mask]
                y_right = y[right_mask]

                if self.task == "classification":
                    left_impurity = self._compute_impurity(y_left)
                    right_impurity = self._compute_impurity(y_right)
                else:
                    left_impurity = np.var(y_left)
                    right_impurity = np.var(y_right)

                weighted_impurity = (
                    (len(y_left) / n_samples) * left_impurity
                    + (len(y_right) / n_samples) * right_impurity
                )
                gain = current_impurity - weighted_impurity

                if gain > best_gain:
                    best_gain = gain
                    best_split = {
                        "feature": feature,
                        "threshold": threshold,
                        "gain": gain,
                    }

        return best_split

    def _compute_impurity(self, y):
        if len(y) == 0:
            return 0

        if self.task == "regression":
            return np.var(y)

        counts = np.bincount(y.astype(int))
        probs = counts / len(y)

        if self.criterion == "gini":
            return 1 - np.sum(probs**2)
        if self.criterion == "entropy":
            probs = probs[probs > 0]
            return -np.sum(probs * np.log2(probs))

        raise ValueError(f"Unknown criterion: {self.criterion}")

    def _create_leaf(self, y):
        node = Node()
        node.is_leaf = True
        node.samples = len(y)

        if self.task == "classification":
            counts = np.bincount(y.astype(int))
            node.value = int(np.argmax(counts))

            if self.n_classes is not None:
                probs = np.zeros(self.n_classes)

                for index, count in enumerate(counts):
                    if index < len(probs):
                        probs[index] = count / len(y)

                node.probs = probs
        else:
            node.value = np.mean(y)

        return node

    def predict(self, X):
        X = np.array(X)
        return np.array([self._predict_single(row, self.root) for row in X])

    def _predict_single(self, row, node):
        if node.is_leaf:
            return node.value

        if row[node.feature_index] <= node.threshold:
            return self._predict_single(row, node.left)

        return self._predict_single(row, node.right)

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba only for classification")

        X = np.array(X)
        return np.array([self._predict_proba_single(row, self.root) for row in X])

    def _predict_proba_single(self, row, node):
        if node.is_leaf:
            return node.probs

        if row[node.feature_index] <= node.threshold:
            return self._predict_proba_single(row, node.left)

        return self._predict_proba_single(row, node.right)

    def _compute_feature_importance(self, node):
        if node is None or node.is_leaf:
            return

        self.feature_importances[node.feature_index] += node.gain * node.samples
        self._compute_feature_importance(node.left)
        self._compute_feature_importance(node.right)
