import logging
from pathlib import Path

import numpy as np

from src.io import load_local_csv, save_numpy_to_csv
from src.models import RandomForest
from src.preprocessing import DataPreprocessor, find_column_index, normalize_column_name
from src.preprocessing.preprocessor import NON_FEATURE_COLUMNS
from src.visualization import save_result_plots

logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "titanic.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def resolve_output_dir(output_dir=None):
    return Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR


def ensure_output_dirs(output_dir=None):
    """Create the output directory and its ``plots`` subdirectory."""
    output_path = resolve_output_dir(output_dir)
    (output_path / "plots").mkdir(parents=True, exist_ok=True)
    return output_path


def resolve_dataset_path(csv_path=None):
    if csv_path is None:
        return DEFAULT_DATASET

    path = Path(csv_path).expanduser()

    if path.exists():
        return path

    project_path = PROJECT_ROOT / path
    if project_path.exists():
        return project_path

    data_path = PROJECT_ROOT / "data" / path.name
    if data_path.exists():
        return data_path

    return path


def train_test_split(X, y, test_size=0.2, random_state=42):
    n_samples = X.shape[0]
    n_train = int(n_samples * (1 - test_size))

    np.random.seed(random_state)
    indices = np.random.permutation(n_samples)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def build_feature_matrix(data, header, target_name="survived"):
    target_index = find_column_index(header, [target_name, "Survived"], required=True)
    excluded_columns = NON_FEATURE_COLUMNS | {
        normalize_column_name(header[target_index])
    }
    feature_indices = []
    skipped_columns = []

    for index, name in enumerate(header):
        if index == target_index or normalize_column_name(name) in excluded_columns:
            continue

        try:
            data[:, index].astype(float)
            feature_indices.append(index)
        except (TypeError, ValueError):
            skipped_columns.append(name)

    if skipped_columns:
        logger.info("\nNon-numeric columns removed from model features:")
        for name in skipped_columns:
            logger.info(f"  - {name}")

    if not feature_indices:
        raise ValueError("No numeric features were found for the model.")

    feature_names = [header[index] for index in feature_indices]
    X = data[:, feature_indices].astype(float)
    y = data[:, target_index].astype(float).astype(int)

    return X, y, feature_names


def prepare_titanic_data(csv_path=None, output_dir=None):
    logger.info("=" * 70)
    logger.info("TITANIC - LOCAL DATA PREPROCESSING")
    logger.info("=" * 70)

    dataset_path = resolve_dataset_path(csv_path)
    data, header = load_local_csv(dataset_path, has_header=True)

    if data is None:
        raise FileNotFoundError(f"CSV file was not found: {dataset_path}")

    preprocessor = DataPreprocessor()
    preprocessor.feature_names = header

    data = preprocessor.analyze_data(data, header)
    data = preprocessor.handle_missing_values(data, header, strategy="median")
    data = preprocessor.encode_categorical(data, header)
    data, header = preprocessor.feature_engineering(data, header)
    data, header = preprocessor.select_features(data, header, target_name="survived")
    data = preprocessor.normalize_features(data, header, method="standard")

    logger.info("\n" + "=" * 60)
    logger.info("TRAIN-TEST SPLIT")
    logger.info("=" * 60)

    X, y, feature_names = build_feature_matrix(data, header, target_name="survived")
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    logger.info(f"Train: {X_train.shape[0]} samples")
    logger.info(f"Test: {X_test.shape[0]} samples")
    logger.info(f"Features: {X_train.shape[1]}")

    output_path = ensure_output_dirs(output_dir)

    logger.info("\n" + "=" * 60)
    logger.info("SAVING PROCESSED DATA")
    logger.info("=" * 60)

    train_data = np.column_stack([X_train, y_train])
    test_data = np.column_stack([X_test, y_test])
    processed_header = feature_names + ["survived"]

    train_file = output_path / "titanic_train_processed.csv"
    test_file = output_path / "titanic_test_processed.csv"
    save_numpy_to_csv(train_data, train_file, processed_header)
    save_numpy_to_csv(test_data, test_file, processed_header)

    logger.info(f"Train data saved: {train_file}")
    logger.info(f"Test data saved: {test_file}")

    logger.info("\n" + "=" * 60)
    logger.info("FINAL STATISTICS")
    logger.info("=" * 60)

    logger.info("\nDataset summary:")
    logger.info(f"  Total samples: {X.shape[0]}")
    logger.info(f"  Features: {len(feature_names)}")
    logger.info(f"  Classes: {np.unique(y)}")

    logger.info("\nClass distribution:")
    for cls in np.unique(y):
        count = np.sum(y == cls)
        logger.info(f"  Class {cls}: {count:3d} ({count / len(y) * 100:.1f}%)")

    logger.info("\nFeature list:")
    for index, name in enumerate(feature_names):
        column = X[:, index]
        logger.info(
            f"  {index + 1:2d}. {name:20s} | "
            f"mean={np.mean(column):.4f}, std={np.std(column):.4f}"
        )

    return X_train, X_test, y_train, y_test, feature_names, preprocessor


def train_random_forest(csv_path=None, output_dir=None, n_estimators=100):
    logger.info("\n" + "=" * 70)
    logger.info("RANDOM FOREST - TITANIC DATASET")
    logger.info("=" * 70)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        feature_names,
        preprocessor,
    ) = prepare_titanic_data(csv_path=csv_path, output_dir=output_dir)

    logger.info("\nTraining Random Forest...")

    random_forest = RandomForest(
        n_estimators=n_estimators,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        criterion="gini",
        task="classification",
        bootstrap=True,
        oob_score=True,
        random_state=42,
    )
    random_forest.fit(X_train, y_train)

    y_pred = random_forest.predict(X_test)
    accuracy = np.mean(y_pred == y_test)

    logger.info("\nRESULTS:")
    logger.info(f"  Accuracy: {accuracy:.4f}")
    logger.info(f"  OOB Score: {random_forest.oob_score_:.4f}")

    logger.info("\nTop 5 most important features:")
    sorted_indices = np.argsort(random_forest.feature_importances_)[::-1]

    for rank, feature_index in enumerate(sorted_indices[:5], start=1):
        logger.info(
            f"  {rank}. {feature_names[feature_index]}: "
            f"{random_forest.feature_importances_[feature_index]:.4f}"
        )

    output_path = ensure_output_dirs(output_dir)
    plot_paths = save_result_plots(
        output_path,
        feature_names,
        random_forest.feature_importances_,
        y_train,
        y_test,
        y_pred,
    )

    logger.info("\nPlots saved:")
    for path in plot_paths:
        logger.info(f"  - {path}")

    return {
        "model": random_forest,
        "accuracy": accuracy,
        "feature_names": feature_names,
        "preprocessor": preprocessor,
        "y_test": y_test,
        "y_pred": y_pred,
        "plots": plot_paths,
    }
