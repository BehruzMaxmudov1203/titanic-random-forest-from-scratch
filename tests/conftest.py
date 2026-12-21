import numpy as np
import pytest

from src.io import load_local_csv
from src.pipeline import DEFAULT_DATASET

TITANIC_HEADER = [
    "pclass",
    "survived",
    "name",
    "sex",
    "age",
    "sibsp",
    "parch",
    "ticket",
    "fare",
    "cabin",
    "embarked",
    "boat",
    "body",
    "home.dest",
]


def make_titanic_like_rows(n_rows=200, seed=0):
    """Small synthetic table with the Titanic columns and some missing values."""
    rng = np.random.default_rng(seed)
    titles = ["Mr.", "Mrs.", "Miss.", "Master.", "Dr."]
    rows = []

    for index in range(n_rows):
        sex = "female" if rng.random() < 0.4 else "male"
        survived = int(rng.random() < (0.7 if sex == "female" else 0.2))
        age = "" if rng.random() < 0.15 else f"{rng.uniform(1, 75):.1f}"
        rows.append(
            [
                str(rng.integers(1, 4)),
                str(survived),
                f"Person{index}, {titles[index % len(titles)]} Test",
                sex,
                age,
                str(rng.integers(0, 3)),
                str(rng.integers(0, 3)),
                f"T{index}",
                f"{rng.uniform(5, 200):.2f}",
                "",
                "" if rng.random() < 0.02 else str(rng.choice(["S", "C", "Q"])),
                str(rng.integers(1, 16)) if survived else "",
                "" if survived or rng.random() < 0.8 else str(rng.integers(1, 300)),
                "Somewhere",
            ]
        )

    return np.array(rows, dtype=object), list(TITANIC_HEADER)


@pytest.fixture
def titanic_like():
    return make_titanic_like_rows()


@pytest.fixture(scope="session")
def titanic_raw():
    data, header = load_local_csv(DEFAULT_DATASET, has_header=True)
    return data, header
