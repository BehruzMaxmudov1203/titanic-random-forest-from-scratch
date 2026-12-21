"""Reproducibility, label handling, OOB scoring and input contracts."""

from collections import Counter

import numpy as np
import pytest
from sklearn.datasets import load_wine, make_classification

from src.models import DecisionTree, NotFittedError, RandomForest

FOREST_KWARGS = {"n_estimators": 15, "max_depth": 5, "random_state": 0}


@pytest.fixture(scope="module")
def binary_data():
    X, y = make_classification(
        n_samples=150, n_features=6, n_informative=4, random_state=0
    )
    return X, y


@pytest.fixture(scope="module")
def wine():
    return load_wine(return_X_y=True)


def test_same_seed_gives_identical_forests_in_one_process(binary_data):
    X, y = binary_data
    first = RandomForest(oob_score=True, **FOREST_KWARGS).fit(X, y)
    second = RandomForest(oob_score=True, **FOREST_KWARGS).fit(X, y)

    np.testing.assert_array_equal(
        first.feature_importances_, second.feature_importances_
    )
    np.testing.assert_array_equal(first.predict_proba(X), second.predict_proba(X))
    assert first.oob_score_ == second.oob_score_


def test_refitting_the_same_forest_is_reproducible(binary_data):
    X, y = binary_data
    forest = RandomForest(**FOREST_KWARGS)
    first = forest.fit(X, y).feature_importances_.copy()
    second = forest.fit(X, y).feature_importances_
    np.testing.assert_array_equal(first, second)


def test_different_seeds_give_different_forests(binary_data):
    X, y = binary_data
    a = RandomForest(n_estimators=15, max_depth=5, random_state=0).fit(X, y)
    b = RandomForest(n_estimators=15, max_depth=5, random_state=1).fit(X, y)
    assert not np.array_equal(a.feature_importances_, b.feature_importances_)


def test_fit_does_not_touch_the_global_random_state(binary_data):
    X, y = binary_data
    np.random.seed(0)
    expected = np.random.rand()

    np.random.seed(0)
    RandomForest(**FOREST_KWARGS).fit(X, y)
    assert np.random.rand() == expected


def test_predict_proba_has_one_column_per_class_on_imbalanced_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = np.zeros(100, dtype=int)
    y[:2] = 1  # 98/2 imbalance: most bootstrap samples miss the minority class

    forest = RandomForest(n_estimators=25, max_depth=3, random_state=0).fit(X, y)
    proba = forest.predict_proba(X)

    assert proba.shape == (100, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(np.unique(forest.predict(X))) <= {0, 1}


def test_multiclass_predict_proba_shape_and_classes(wine):
    X, y = wine
    forest = RandomForest(**FOREST_KWARGS).fit(X, y)

    np.testing.assert_array_equal(forest.classes_, [0, 1, 2])
    assert forest.predict_proba(X).shape == (len(X), 3)


def test_non_integer_labels_are_returned_unchanged(binary_data):
    X, y = binary_data
    labels = np.where(y == 1, "survived", "died")

    forest = RandomForest(**FOREST_KWARGS).fit(X, labels)
    tree = DecisionTree(max_depth=3).fit(X, labels)

    assert set(forest.predict(X)) <= {"died", "survived"}
    assert set(tree.predict(X)) <= {"died", "survived"}
    np.testing.assert_array_equal(forest.classes_, ["died", "survived"])


def _majority_vote_oob_reference(forest, X, y):
    votes = [[] for _ in range(len(X))]
    for tree, oob in zip(forest.trees, forest.oob_indices, strict=True):
        for row, label in zip(oob, tree.predict(X[oob]), strict=True):
            votes[row].append(label)

    correct, scored = 0, 0
    for row, row_votes in enumerate(votes):
        if not row_votes:
            continue
        counts = Counter(row_votes)
        best = max(counts.values())
        prediction = min(label for label, count in counts.items() if count == best)
        correct += prediction == y[row]
        scored += 1
    return correct / scored


def test_oob_score_matches_majority_vote_reference_on_multiclass(wine):
    X, y = wine
    forest = RandomForest(
        n_estimators=40, max_depth=6, oob_score=True, random_state=3
    ).fit(X, y)

    assert forest.oob_score_ == pytest.approx(
        _majority_vote_oob_reference(forest, X, y)
    )


def test_oob_requires_bootstrap(binary_data):
    X, y = binary_data
    with pytest.raises(ValueError, match="bootstrap"):
        RandomForest(bootstrap=False, oob_score=True).fit(X, y)


def test_regression_forest_and_oob(binary_data):
    X, _ = binary_data
    y = X[:, 0] * 2.0 + X[:, 1]
    forest = RandomForest(
        task="regression", n_estimators=20, max_depth=6, oob_score=True, random_state=0
    ).fit(X, y)

    assert forest.score(X, y) > 0.8
    assert 0.0 < forest.oob_score_ <= 1.0
    assert forest.oob_mse_ > 0.0
    with pytest.raises(ValueError):
        forest.predict_proba(X)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_estimators": 0},
        {"n_estimators": 2.5},
        {"max_depth": 0},
        {"min_samples_split": 1},
        {"min_samples_leaf": 0},
        {"max_features": 0},
        {"max_features": 1.5},
        {"max_features": "all"},
        {"criterion": "mse"},
        {"task": "ranking"},
        {"bootstrap": "yes"},
    ],
)
def test_invalid_parameters_raise(binary_data, kwargs):
    X, y = binary_data
    with pytest.raises(ValueError):
        RandomForest(**kwargs).fit(X, y)


@pytest.mark.parametrize("model", [RandomForest(), DecisionTree()])
def test_predict_before_fit_raises(binary_data, model):
    X, _ = binary_data
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_invalid_inputs_raise(binary_data):
    X, y = binary_data
    forest = RandomForest(n_estimators=3, random_state=0)

    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        forest.fit(X_nan, y)
    with pytest.raises(ValueError, match="rows"):
        forest.fit(X, y[:-1])
    with pytest.raises(ValueError, match="2D"):
        forest.fit(X[:, 0], y)

    forest.fit(X, y)
    with pytest.raises(ValueError, match="features"):
        forest.predict(X[:, :3])


def test_float_max_features_is_a_fraction(binary_data):
    X, y = binary_data
    tree = DecisionTree(max_features=0.5, random_state=0).fit(X, y)
    assert tree.n_features_in_ == X.shape[1]
    from src.models._validation import resolve_max_features

    assert resolve_max_features(0.5, 6) == 3
    assert resolve_max_features("sqrt", 12) == 3
    assert resolve_max_features(20, 6) == 6
