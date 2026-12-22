"""Parity of the from-scratch models with scikit-learn's reference implementations.

Differences are expected only where the algorithms legitimately differ:
scikit-learn places thresholds half-way between neighbouring values (we use
the observed value, which splits the training rows identically) and breaks
ties between equally good splits by a random feature order.
"""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.models import DecisionTree, RandomForest

DATASETS = {"breast_cancer": load_breast_cancer, "wine": load_wine}


@pytest.fixture(scope="module", params=sorted(DATASETS))
def dataset(request):
    X, y = DATASETS[request.param](return_X_y=True)
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("max_depth", [1, 3, 5])
def test_single_tree_matches_sklearn_decision_tree(dataset, criterion, max_depth):
    X_train, X_test, y_train, _ = dataset
    # One tree without bootstrap and without feature subsampling.
    forest = RandomForest(
        n_estimators=1,
        bootstrap=False,
        max_features=None,
        max_depth=max_depth,
        criterion=criterion,
        random_state=0,
    ).fit(X_train, y_train)
    ours = forest.trees[0]
    reference = DecisionTreeClassifier(
        max_depth=max_depth, criterion=criterion, random_state=0
    ).fit(X_train, y_train)
    tree = reference.tree_

    # Same root split: feature, partition of the training rows and gain.
    assert ours.root.feature_index == tree.feature[0]
    np.testing.assert_array_equal(
        X_train[:, ours.root.feature_index] <= ours.root.threshold,
        X_train[:, tree.feature[0]] <= tree.threshold[0],
    )
    left, right = tree.children_left[0], tree.children_right[0]
    weights = tree.weighted_n_node_samples
    reference_gain = (
        tree.impurity[0]
        - (weights[left] * tree.impurity[left] + weights[right] * tree.impurity[right])
        / weights[0]
    )
    assert ours.root.gain == pytest.approx(reference_gain, rel=1e-9)

    np.testing.assert_array_equal(forest.predict(X_train), reference.predict(X_train))
    agreement = np.mean(forest.predict(X_test) == reference.predict(X_test))
    assert agreement >= 0.85


def test_forest_of_one_unbootstrapped_tree_equals_a_decision_tree(dataset):
    X_train, X_test, y_train, _ = dataset
    params = {"max_depth": 4, "max_features": None, "criterion": "gini"}
    forest = RandomForest(
        n_estimators=1, bootstrap=False, random_state=0, **params
    ).fit(X_train, y_train)
    tree = DecisionTree(**params).fit(X_train, y_train)

    np.testing.assert_array_equal(forest.predict(X_test), tree.predict(X_test))
    np.testing.assert_allclose(forest.predict_proba(X_test), tree.predict_proba(X_test))


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(DATASETS))
def test_forest_accuracy_is_close_to_sklearn_random_forest(name):
    X, y = DATASETS[name](return_X_y=True)
    ours, reference = [], []

    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        forest = RandomForest(n_estimators=50, max_features="sqrt", random_state=0)
        sk_forest = RandomForestClassifier(
            n_estimators=50, max_features="sqrt", random_state=0
        )
        ours.append(forest.fit(X[train], y[train]).score(X[test], y[test]))
        reference.append(sk_forest.fit(X[train], y[train]).score(X[test], y[test]))

    assert abs(np.mean(ours) - np.mean(reference)) <= 0.03
