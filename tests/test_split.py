import numpy as np
import pytest

from src.pipeline import train_test_split


def _data(n=101):
    X = np.arange(n * 2).reshape(n, 2)
    y = (np.arange(n) % 3 == 0).astype(int)
    return X, y


def test_split_is_deterministic_and_disjoint():
    X, y = _data()
    first = train_test_split(X, y, random_state=7, stratify=y)
    second = train_test_split(X, y, random_state=7, stratify=y)

    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)

    train_ids = set(first[0][:, 0])
    test_ids = set(first[1][:, 0])
    assert not train_ids & test_ids
    assert len(train_ids | test_ids) == len(X)


def test_split_sizes_follow_the_original_rule():
    X, y = _data(1309)
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2)
    assert len(X_train) == int(1309 * 0.8)
    assert len(X_test) == 1309 - int(1309 * 0.8)


def test_stratified_split_keeps_class_proportions():
    X, y = _data(1000)
    _, _, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)
    assert abs(y_train.mean() - y.mean()) < 0.01
    assert abs(y_test.mean() - y.mean()) < 0.01


@pytest.mark.parametrize("stratified", [False, True])
def test_split_does_not_touch_the_global_random_state(stratified):
    X, y = _data()
    np.random.seed(123)
    expected = np.random.rand()

    np.random.seed(123)
    train_test_split(X, y, random_state=1, stratify=y if stratified else None)
    assert np.random.rand() == expected


def test_unstratified_split_reproduces_the_original_rows():
    X, y = _data(1309)
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    np.random.seed(42)
    legacy = np.random.permutation(1309)
    np.testing.assert_array_equal(X_train, X[legacy[:1047]])
    np.testing.assert_array_equal(X_test, X[legacy[1047:]])


@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1, 2])
def test_invalid_test_size_raises(test_size):
    X, y = _data()
    with pytest.raises(ValueError):
        train_test_split(X, y, test_size=test_size)


def test_stratify_requires_two_members_per_class():
    X, y = _data(10)
    y = y.copy()
    y[:] = 0
    y[0] = 1
    with pytest.raises(ValueError, match="at least 2"):
        train_test_split(X, y, stratify=y)
