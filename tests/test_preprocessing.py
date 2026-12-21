"""DataPreprocessor learns its statistics from training rows only."""

import numpy as np
import pytest

from src.pipeline import build_feature_matrix, extract_target, train_test_split
from src.preprocessing import DataPreprocessor, find_column_index


def _column(data, header, name):
    return data[:, find_column_index(header, [name], required=True)]


def _split(data, header, seed=42):
    rows, y = extract_target(data, header)
    return train_test_split(rows, y, random_state=seed, stratify=y)


def test_imputation_and_scaling_use_training_rows_only(titanic_raw):
    data, header = titanic_raw
    train_rows, test_rows, _, _ = _split(data, header)

    preprocessor = DataPreprocessor().fit(train_rows, header)

    train_age = _column(train_rows, header, "age")
    observed = train_age[train_age != ""].astype(float)
    assert preprocessor.fill_values["age"] == pytest.approx(np.median(observed))

    imputed_age = np.where(train_age == "", np.median(observed), 0.0)
    imputed_age[train_age != ""] = observed
    assert preprocessor.scaler_params["age"]["mean"] == pytest.approx(
        imputed_age.mean()
    )
    assert preprocessor.scaler_params["age"]["std"] == pytest.approx(
        imputed_age.std()
    )

    X_train = preprocessor.transform(train_rows, header)
    np.testing.assert_allclose(X_train.mean(axis=0), 0.0, atol=1e-9)


def test_changing_test_rows_does_not_change_the_fitted_preprocessor(titanic_like):
    data, header = titanic_like
    train_rows, test_rows, _, _ = _split(data, header)

    reference = DataPreprocessor().fit(train_rows, header)
    X_train_reference = reference.transform(train_rows, header)

    corrupted = test_rows.copy()
    fare_index = find_column_index(header, ["fare"])
    corrupted[:, fare_index] = (corrupted[:, fare_index].astype(float) * 1000).astype(
        str
    )
    combined = np.vstack([train_rows, corrupted])
    fitted_on_all = DataPreprocessor().fit(combined, header)
    assert fitted_on_all.scaler_params["fare"] != reference.scaler_params["fare"]

    refit = DataPreprocessor().fit(train_rows, header)
    refit.transform(corrupted, header)
    assert refit.scaler_params == reference.scaler_params
    assert refit.fill_values == reference.fill_values
    np.testing.assert_array_equal(
        refit.transform(train_rows, header), X_train_reference
    )


def test_transform_accepts_inference_rows_without_target_or_leakage_columns(
    titanic_like,
):
    data, header = titanic_like
    preprocessor = DataPreprocessor().fit(data, header)

    dropped = {"survived", "boat", "body"}
    keep = [i for i, name in enumerate(header) if name not in dropped]
    reduced = data[:, keep]
    reduced_header = [header[i] for i in keep]

    np.testing.assert_array_equal(
        preprocessor.transform(reduced, reduced_header),
        preprocessor.transform(data, header),
    )


def test_feature_names_exclude_target_identifiers_and_leakage(titanic_like):
    data, header = titanic_like
    preprocessor = DataPreprocessor().fit(data, header)
    names = {name.casefold() for name in preprocessor.feature_names_}

    assert not names & {"survived", "boat", "body", "name", "ticket", "cabin"}
    assert {"pclass", "sex", "age", "familysize", "title", "isalone"} <= names


def test_missing_values_in_test_rows_use_training_fill_values(titanic_like):
    data, header = titanic_like
    preprocessor = DataPreprocessor().fit(data, header)

    row = data[:1].copy()
    row[0, find_column_index(header, ["fare"])] = ""
    row[0, find_column_index(header, ["embarked"])] = ""
    X = preprocessor.transform(row, header)

    fare_position = preprocessor.feature_names_.index("fare")
    params = preprocessor.scaler_params["fare"]
    expected = (preprocessor.fill_values["fare"] - params["mean"]) / params["std"]
    assert X[0, fare_position] == pytest.approx(expected)
    assert np.isfinite(X).all()


def test_unseen_category_is_encoded_as_unknown(titanic_like):
    data, header = titanic_like
    preprocessor = DataPreprocessor().fit(data, header)

    row = data[:1].copy()
    row[0, find_column_index(header, ["embarked"])] = "X"
    X = preprocessor.transform(row, header)

    position = preprocessor.feature_names_.index("embarked")
    params = preprocessor.scaler_params["embarked"]
    assert X[0, position] == pytest.approx((-1 - params["mean"]) / params["std"])


def test_transform_before_fit_raises(titanic_like):
    data, header = titanic_like
    with pytest.raises(RuntimeError, match="not fitted"):
        DataPreprocessor().transform(data, header)


def test_transform_without_a_required_column_raises(titanic_like):
    data, header = titanic_like
    preprocessor = DataPreprocessor().fit(data, header)
    keep = [i for i, name in enumerate(header) if name != "sex"]

    with pytest.raises(ValueError, match="sex"):
        preprocessor.transform(data[:, keep], [header[i] for i in keep])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"missing_strategy": "mode"},
        {"scaling_method": "robust"},
        {"max_categories": 1},
    ],
)
def test_invalid_preprocessor_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        DataPreprocessor(**kwargs)


def test_header_and_data_width_must_match(titanic_like):
    data, header = titanic_like
    with pytest.raises(ValueError, match="columns"):
        DataPreprocessor().fit(data, header[:-1])


def test_legacy_step_methods_still_work(titanic_like):
    data, header = titanic_like
    preprocessor = DataPreprocessor()

    table = preprocessor.handle_missing_values(data, header, strategy="median")
    table = preprocessor.encode_categorical(table, header)
    table, table_header = preprocessor.feature_engineering(table, header)
    table, table_header = preprocessor.select_features(table, table_header)
    table = preprocessor.normalize_features(table, table_header, method="standard")
    X, y, names = build_feature_matrix(table, table_header)

    assert X.shape == (len(data), len(names))
    assert set(np.unique(y)) <= {0, 1}
    assert not {"boat", "body"} & {name.casefold() for name in names}
