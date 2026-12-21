import pytest

from src.io import load_local_csv
from src.pipeline import DEFAULT_DATASET
from tests.synthetic import make_titanic_like_rows


@pytest.fixture
def titanic_like():
    return make_titanic_like_rows()


@pytest.fixture(scope="session")
def titanic_raw():
    data, header = load_local_csv(DEFAULT_DATASET, has_header=True)
    return data, header
