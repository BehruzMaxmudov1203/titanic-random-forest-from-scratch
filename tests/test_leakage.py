"""Post-outcome columns must never reach the model."""

from src.pipeline import prepare_titanic_data
from src.preprocessing import LEAKAGE_COLUMNS

FORBIDDEN_FEATURES = {"boat", "body"}


def test_leakage_columns_cover_post_outcome_fields():
    assert FORBIDDEN_FEATURES <= LEAKAGE_COLUMNS


def test_no_post_outcome_features(tmp_path):
    *_, feature_names, _ = prepare_titanic_data(output_dir=tmp_path)

    assert not FORBIDDEN_FEATURES & {name.casefold() for name in feature_names}
    assert "survived" not in {name.casefold() for name in feature_names}
