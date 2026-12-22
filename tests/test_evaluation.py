import numpy as np
import pytest
from sklearn import metrics as sk_metrics

from src.evaluation import (
    accuracy_score,
    confusion_matrix,
    precision_recall_f1,
    stratified_k_fold,
)


@pytest.fixture
def predictions():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 200)
    y_pred = np.where(rng.random(200) < 0.8, y_true, 1 - y_true)
    return y_true, y_pred


def test_metrics_match_scikit_learn(predictions):
    y_true, y_pred = predictions
    precision, recall, f1 = precision_recall_f1(y_true, y_pred, positive_label=1)

    assert accuracy_score(y_true, y_pred) == pytest.approx(
        sk_metrics.accuracy_score(y_true, y_pred)
    )
    assert precision == pytest.approx(sk_metrics.precision_score(y_true, y_pred))
    assert recall == pytest.approx(sk_metrics.recall_score(y_true, y_pred))
    assert f1 == pytest.approx(sk_metrics.f1_score(y_true, y_pred))
    np.testing.assert_array_equal(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        sk_metrics.confusion_matrix(y_true, y_pred, labels=[0, 1]),
    )


def test_undefined_precision_is_zero():
    assert precision_recall_f1([0, 0, 1], [0, 0, 0]) == (0.0, 0.0, 0.0)


def test_metric_inputs_are_validated():
    with pytest.raises(ValueError):
        accuracy_score([0, 1], [0])
    with pytest.raises(ValueError):
        accuracy_score([], [])


def test_stratified_k_fold_partitions_and_balances():
    y = np.array([0] * 70 + [1] * 30)
    folds = stratified_k_fold(y, n_splits=5, random_state=0)

    validation = np.concatenate([val for _, val in folds])
    assert sorted(validation.tolist()) == list(range(100))
    for train, val in folds:
        assert not set(train) & set(val)
        assert len(train) + len(val) == 100
        assert y[val].sum() == 6

    again = stratified_k_fold(y, n_splits=5, random_state=0)
    for (a_train, a_val), (b_train, b_val) in zip(folds, again, strict=True):
        np.testing.assert_array_equal(a_val, b_val)
        np.testing.assert_array_equal(a_train, b_train)


@pytest.mark.parametrize("n_splits", [1, 2.0])
def test_stratified_k_fold_rejects_bad_n_splits(n_splits):
    with pytest.raises(ValueError):
        stratified_k_fold(np.array([0, 1] * 10), n_splits=n_splits)


def test_stratified_k_fold_needs_enough_members_per_class():
    with pytest.raises(ValueError):
        stratified_k_fold(np.array([0] * 10 + [1] * 2), n_splits=5)
