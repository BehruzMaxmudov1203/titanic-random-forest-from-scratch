import logging

import numpy as np

from ._validation import (
    NotFittedError,
    check_int,
    check_X,
    check_X_y,
    encode_labels,
)
from .decision_tree import DecisionTree

logger = logging.getLogger(__name__)


class RandomForest:
    """Random forest of :class:`DecisionTree` estimators.

    Each tree is trained on a bootstrap sample (when ``bootstrap=True``) and
    considers a random subset of ``max_features`` features at every split.
    Classification uses a majority vote of the trees (ties go to the smallest
    class label); regression averages the tree predictions.

    All randomness comes from ``numpy.random.default_rng(random_state)``
    created inside :meth:`fit`, so two forests with the same ``random_state``
    are identical and the global numpy random state is never modified.
    """

    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        criterion="gini",
        task="classification",
        bootstrap=True,
        oob_score=False,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.task = task
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state

        self.trees = []
        self.oob_indices = []
        self.oob_score_ = None
        self.oob_mse_ = None
        self.feature_importances_ = None
        self.n_features_ = None
        self.classes_ = None

    @property
    def n_features_in_(self):
        return self.n_features_

    def _make_tree(self, random_state):
        return DecisionTree(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            criterion=self.criterion,
            task=self.task,
            random_state=random_state,
        )

    def _check_params(self):
        check_int("n_estimators", self.n_estimators, 1)
        if not isinstance(self.bootstrap, bool):
            raise ValueError(f"bootstrap must be a bool, got {self.bootstrap!r}")
        if not isinstance(self.oob_score, bool):
            raise ValueError(f"oob_score must be a bool, got {self.oob_score!r}")
        if self.oob_score and not self.bootstrap:
            raise ValueError("oob_score=True requires bootstrap=True")
        self._make_tree(None)._check_params()

    def fit(self, X, y):
        self._check_params()
        X, y = check_X_y(X, y, self.task)
        self.n_features_ = X.shape[1]
        n_samples = X.shape[0]

        if self.task == "classification":
            self.classes_, _ = encode_labels(y)

        rng = np.random.default_rng(self.random_state)
        tree_rngs = rng.spawn(self.n_estimators)

        self.trees = []
        self.oob_indices = []

        for tree_rng in tree_rngs:
            if self.bootstrap:
                indices = rng.integers(0, n_samples, n_samples)
                oob_indices = np.setdiff1d(np.arange(n_samples), indices)
            else:
                indices = np.arange(n_samples)
                oob_indices = np.array([], dtype=int)

            tree = self._make_tree(tree_rng)
            if self.task == "classification":
                tree.fit(X[indices], y[indices], classes=self.classes_)
            else:
                tree.fit(X[indices], y[indices])

            self.trees.append(tree)
            self.oob_indices.append(oob_indices)

        if self.oob_score:
            self._compute_oob_score(X, y)

        self._compute_feature_importances()

        return self

    def _check_is_fitted(self):
        if not self.trees:
            raise NotFittedError(
                f"This {type(self).__name__} is not fitted yet. Call fit() first."
            )

    def _vote_counts(self, X, trees, rows_per_tree=None):
        """Matrix ``votes[i, k]``: number of trees voting class ``k`` for row ``i``."""
        votes = np.zeros((X.shape[0], len(self.classes_)), dtype=int)

        all_rows = np.arange(X.shape[0])
        for position, tree in enumerate(trees):
            rows = all_rows if rows_per_tree is None else rows_per_tree[position]
            if len(rows) > 0:
                votes[rows, tree._predict_encoded(X[rows])] += 1

        return votes

    def predict(self, X):
        self._check_is_fitted()
        X = check_X(X, self.n_features_)

        if self.task == "classification":
            return self._predict_classification(X)

        return self._predict_regression(X)

    def _predict_classification(self, X):
        votes = self._vote_counts(X, self.trees)
        return self.classes_[np.argmax(votes, axis=1)]

    def _predict_regression(self, X):
        return np.mean([tree.predict(X) for tree in self.trees], axis=0)

    def predict_proba(self, X):
        """Mean of the tree class probabilities, shape ``(n_samples, n_classes)``."""
        if self.task != "classification":
            raise ValueError("predict_proba only for classification")

        self._check_is_fitted()
        X = check_X(X, self.n_features_)
        return np.mean([tree.predict_proba(X) for tree in self.trees], axis=0)

    def _compute_oob_score(self, X, y):
        """Score each sample using only the trees that did not see it.

        Classification: accuracy of the majority vote of the out-of-bag trees.
        Regression: R^2 of the mean out-of-bag prediction (``oob_mse_`` keeps
        the mean squared error).
        """
        n_samples = X.shape[0]

        if self.task == "classification":
            votes = self._vote_counts(X, self.trees, self.oob_indices)
            scored_mask = votes.sum(axis=1) > 0
            predictions = self.classes_[np.argmax(votes[scored_mask], axis=1)]
            self.oob_score_ = float(np.mean(predictions == y[scored_mask]))
        else:
            sums = np.zeros(n_samples)
            counts = np.zeros(n_samples)

            for tree, oob_index in zip(self.trees, self.oob_indices, strict=True):
                if len(oob_index) > 0:
                    sums[oob_index] += tree.predict(X[oob_index])
                    counts[oob_index] += 1

            scored_mask = counts > 0
            predictions = sums[scored_mask] / counts[scored_mask]
            self.oob_mse_ = float(np.mean((predictions - y[scored_mask]) ** 2))
            self.oob_score_ = _r2_score(y[scored_mask], predictions)

        n_unscored = int(n_samples - scored_mask.sum())
        if n_unscored:
            logger.warning(
                "%d sample(s) were never out-of-bag; the OOB score ignores them. "
                "Use more estimators for a reliable OOB estimate.",
                n_unscored,
            )

    def _compute_feature_importances(self):
        self.feature_importances_ = np.zeros(self.n_features_)

        for tree in self.trees:
            self.feature_importances_ += tree.feature_importances

        self.feature_importances_ /= len(self.trees)

    def score(self, X, y):
        y = np.asarray(y)
        y_pred = self.predict(X)

        if self.task == "classification":
            return float(np.mean(y_pred == y))

        return _r2_score(y.astype(float), y_pred)


def _r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)
