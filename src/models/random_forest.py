from collections import Counter

import numpy as np

from .decision_tree import DecisionTree


class RandomForest:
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
        self.feature_importances_ = None
        self.n_features_ = None

        if random_state is not None:
            np.random.seed(random_state)

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.n_features_ = X.shape[1]
        n_samples = X.shape[0]

        self.trees = []
        self.oob_indices = []

        for _ in range(self.n_estimators):
            if self.bootstrap:
                indices = np.random.choice(n_samples, n_samples, replace=True)
                oob_indices = np.setdiff1d(np.arange(n_samples), indices)
            else:
                indices = np.arange(n_samples)
                oob_indices = np.array([])

            X_bootstrap = X[indices]
            y_bootstrap = y[indices]

            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                criterion=self.criterion,
                task=self.task,
            )
            tree.fit(X_bootstrap, y_bootstrap)

            self.trees.append(tree)
            self.oob_indices.append(oob_indices)

        if self.oob_score:
            self._compute_oob_score(X, y)

        self._compute_feature_importances()

        return self

    def predict(self, X):
        X = np.array(X)

        if self.task == "classification":
            return self._predict_classification(X)

        return self._predict_regression(X)

    def _predict_classification(self, X):
        tree_predictions = []

        for tree in self.trees:
            tree_predictions.append(tree.predict(X))

        tree_predictions = np.array(tree_predictions)
        predictions = []

        for index in range(X.shape[0]):
            votes = tree_predictions[:, index]
            counter = Counter(votes)
            predictions.append(counter.most_common(1)[0][0])

        return np.array(predictions)

    def _predict_regression(self, X):
        tree_predictions = []

        for tree in self.trees:
            tree_predictions.append(tree.predict(X))

        tree_predictions = np.array(tree_predictions)
        return np.mean(tree_predictions, axis=0)

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba only for classification")

        X = np.array(X)
        tree_probs = []

        for tree in self.trees:
            tree_probs.append(tree.predict_proba(X))

        tree_probs = np.array(tree_probs)
        return np.mean(tree_probs, axis=0)

    def _compute_oob_score(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n_samples = X.shape[0]
        oob_counts = np.zeros(n_samples)

        if self.task == "classification":
            oob_predictions = np.zeros(n_samples)

            for tree, oob_index in zip(self.trees, self.oob_indices):
                if len(oob_index) > 0:
                    predictions = tree.predict(X[oob_index])
                    oob_predictions[oob_index] += predictions
                    oob_counts[oob_index] += 1

            scored_mask = oob_counts > 0
            final_predictions = np.round(
                oob_predictions[scored_mask] / oob_counts[scored_mask]
            )
            self.oob_score_ = np.mean(final_predictions == y[scored_mask])
        else:
            oob_predictions = np.zeros(n_samples)

            for tree, oob_index in zip(self.trees, self.oob_indices):
                if len(oob_index) > 0:
                    predictions = tree.predict(X[oob_index])
                    oob_predictions[oob_index] += predictions
                    oob_counts[oob_index] += 1

            scored_mask = oob_counts > 0
            final_predictions = oob_predictions[scored_mask] / oob_counts[scored_mask]
            self.oob_score_ = np.mean((final_predictions - y[scored_mask]) ** 2)

    def _compute_feature_importances(self):
        self.feature_importances_ = np.zeros(self.n_features_)

        for tree in self.trees:
            self.feature_importances_ += tree.feature_importances

        self.feature_importances_ /= len(self.trees)

    def score(self, X, y):
        X = np.array(X)
        y = np.array(y)
        y_pred = self.predict(X)

        if self.task == "classification":
            return np.mean(y_pred == y)

        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
