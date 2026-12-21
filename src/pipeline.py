import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.evaluation import (
    accuracy_score,
    confusion_matrix,
    precision_recall_f1,
    stratified_k_fold,
)
from src.io import load_local_csv, save_numpy_to_csv
from src.models import RandomForest
from src.preprocessing import DataPreprocessor, find_column_index, normalize_column_name
from src.preprocessing.preprocessor import (
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    NON_FEATURE_COLUMNS,
    feature_target_correlations,
    log_feature_correlations,
    select_feature_columns,
)
from src.visualization import save_result_plots

logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "titanic.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
POSITIVE_LABEL = 1

# Fixed hyperparameters of the evaluated model (n_estimators comes from the CLI).
# They are not tuned against the test set.
RANDOM_FOREST_PARAMS = {
    "max_depth": 8,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "criterion": "gini",
    "task": "classification",
    "bootstrap": True,
    "oob_score": True,
    "random_state": RANDOM_STATE,
}


@dataclass
class RawSplit:
    """Raw (unprocessed) rows of the train/test split."""

    dataset_path: Path
    header: list
    train_rows: np.ndarray
    test_rows: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    n_dropped_missing_target: int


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


def _validate_test_size(test_size):
    if not isinstance(test_size, float) or not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be a float in (0, 1), got {test_size!r}")


def _stratified_test_indices(y, n_test, rng):
    classes, y_index = np.unique(y, return_inverse=True)
    counts = np.bincount(y_index)

    if np.any(counts < 2):
        raise ValueError("Every class needs at least 2 samples for a stratified split")

    # Largest-remainder allocation keeps the class proportions and the total.
    exact = counts * n_test / len(y)
    allocation = np.floor(exact).astype(int)
    remainder = n_test - int(allocation.sum())
    allocation[np.argsort(-(exact - allocation), kind="stable")[:remainder]] += 1

    return np.concatenate(
        [
            rng.permutation(np.flatnonzero(y_index == class_index))[:n_class_test]
            for class_index, n_class_test in enumerate(allocation)
        ]
    )


def train_test_split(X, y, test_size=0.2, random_state=42, stratify=None):
    """Split rows into train and test sets without touching the global RNG.

    ``n_train = int(n_samples * (1 - test_size))`` as before. Without
    ``stratify`` the rows are shuffled with a local ``RandomState``, which
    reproduces exactly the split the original code made with
    ``np.random.seed(random_state)``, so before/after results refer to the
    same test rows. Pass the labels as ``stratify`` to keep the class
    proportions in both splits (uses a local ``numpy.random.Generator``).
    """
    X = np.asarray(X)
    y = np.asarray(y)
    _validate_test_size(test_size)

    n_samples = X.shape[0]
    if len(y) != n_samples:
        raise ValueError(f"X has {n_samples} rows but y has {len(y)}")

    n_train = int(n_samples * (1 - test_size))
    n_test = n_samples - n_train
    if n_train == 0 or n_test == 0:
        raise ValueError("test_size leaves an empty train or test split")

    if stratify is None:
        indices = np.random.RandomState(random_state).permutation(n_samples)
        train_indices = indices[:n_train]
        test_indices = indices[n_train:]
    else:
        rng = np.random.default_rng(random_state)
        stratify = np.asarray(stratify)
        if len(stratify) != n_samples:
            raise ValueError("stratify must have one label per row")
        test_indices = _stratified_test_indices(stratify, n_test, rng)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[test_indices] = False
        train_indices = rng.permutation(np.flatnonzero(train_mask))
        test_indices = rng.permutation(test_indices)

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def build_feature_matrix(data, header, target_name="survived"):
    """Return ``(X, y, feature_names)`` from an already preprocessed table.

    Identifier, post-outcome (leakage) and target columns are never features.
    """
    target_index = find_column_index(header, [target_name, "Survived"], required=True)
    excluded_columns = NON_FEATURE_COLUMNS | {
        normalize_column_name(header[target_index])
    }
    feature_indices, feature_names, _ = select_feature_columns(
        data, header, excluded_columns
    )

    if not feature_indices:
        raise ValueError("No numeric features were found for the model.")

    X = data[:, feature_indices].astype(float)
    y = data[:, target_index].astype(float).astype(int)

    return X, y, feature_names


def extract_target(data, header, target_name="survived"):
    """Return ``(rows, y)``, dropping rows whose target value is missing."""
    target_index = find_column_index(header, [target_name, "Survived"], required=True)
    target = data[:, target_index]
    missing = np.array([str(value).strip() == "" for value in target], dtype=bool)

    if missing.any():
        logger.info("Dropped %d row(s) with a missing target value", missing.sum())

    try:
        y = target[~missing].astype(float).astype(int)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Target column {target_name!r} must be numeric") from error

    return data[~missing], y


def predict_survival(model, preprocessor, data, header):
    """Predict survival for raw passenger rows.

    ``data`` uses the same columns as the training CSV; the target and the
    excluded columns are not required. Preprocessing statistics come from the
    fitted ``preprocessor`` only.
    """
    return model.predict(preprocessor.transform(data, header))


def load_and_split(csv_path=None, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Load the CSV, drop rows without a target and split the raw rows.

    The split happens before any preprocessing and uses the same 80/20 rows
    as the original code.
    """
    dataset_path = resolve_dataset_path(csv_path)
    data, header = load_local_csv(dataset_path, has_header=True)

    if data is None:
        raise FileNotFoundError(f"CSV file was not found: {dataset_path}")

    rows, y = extract_target(data, header, target_name="survived")

    logger.info("\n" + "=" * 60)
    logger.info("TRAIN-TEST SPLIT (before any preprocessing)")
    logger.info("=" * 60)

    train_rows, test_rows, y_train, y_test = train_test_split(
        rows, y, test_size=test_size, random_state=random_state
    )
    logger.info(f"Train: {len(train_rows)} samples")
    logger.info(f"Test: {len(test_rows)} samples")

    return RawSplit(
        dataset_path=Path(dataset_path),
        header=list(header),
        train_rows=train_rows,
        test_rows=test_rows,
        y_train=y_train,
        y_test=y_test,
        n_dropped_missing_target=len(data) - len(rows),
    )


def prepare_titanic_data(
    csv_path=None,
    output_dir=None,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    split=None,
):
    """Load, split and preprocess the data without test-set leakage.

    The raw rows are split first (same 80/20 rows as the original code);
    every preprocessing statistic is then fitted on the training rows only
    and applied unchanged to the test rows. Pass ``split`` (from
    :func:`load_and_split`) to reuse an existing split.
    """
    logger.info("=" * 70)
    logger.info("TITANIC - LOCAL DATA PREPROCESSING")
    logger.info("=" * 70)

    if split is None:
        split = load_and_split(csv_path, test_size=test_size, random_state=random_state)

    header = split.header
    y_train, y_test = split.y_train, split.y_test

    preprocessor = DataPreprocessor()
    preprocessor.analyze_data(split.train_rows, header)
    preprocessor.fit(split.train_rows, header)

    X_train = preprocessor.transform(split.train_rows, header)
    X_test = preprocessor.transform(split.test_rows, header)
    feature_names = list(preprocessor.feature_names_)

    logger.info("\n" + "=" * 60)
    logger.info("FEATURE-TARGET CORRELATIONS (training split)")
    logger.info("=" * 60)
    log_feature_correlations(
        feature_target_correlations(X_train, y_train, feature_names)
    )

    output_path = ensure_output_dirs(output_dir)

    logger.info("\n" + "=" * 60)
    logger.info("SAVING PROCESSED DATA")
    logger.info("=" * 60)

    processed_header = feature_names + ["survived"]
    train_file = output_path / "titanic_train_processed.csv"
    test_file = output_path / "titanic_test_processed.csv"
    save_numpy_to_csv(np.column_stack([X_train, y_train]), train_file, processed_header)
    save_numpy_to_csv(np.column_stack([X_test, y_test]), test_file, processed_header)

    logger.info(f"Train data saved: {train_file}")
    logger.info(f"Test data saved: {test_file}")

    logger.info("\n" + "=" * 60)
    logger.info("FINAL STATISTICS")
    logger.info("=" * 60)

    y = np.concatenate([y_train, y_test])
    logger.info("\nDataset summary:")
    logger.info(f"  Total samples: {len(y)}")
    logger.info(f"  Features: {len(feature_names)}")
    logger.info(f"  Classes: {np.unique(y)}")

    logger.info("\nClass distribution (train / test):")
    for cls in np.unique(y):
        n_train_cls = int(np.sum(y_train == cls))
        n_test_cls = int(np.sum(y_test == cls))
        logger.info(
            f"  Class {cls}: {n_train_cls:3d} ({n_train_cls / len(y_train):.1%}) / "
            f"{n_test_cls:3d} ({n_test_cls / len(y_test):.1%})"
        )

    logger.info("\nFeature list (training split after scaling):")
    for index, name in enumerate(feature_names):
        column = X_train[:, index]
        logger.info(
            f"  {index + 1:2d}. {name:20s} | "
            f"mean={np.mean(column):.4f}, std={np.std(column):.4f}"
        )

    return X_train, X_test, y_train, y_test, feature_names, preprocessor


def _majority_class(y):
    labels, counts = np.unique(y, return_counts=True)
    return labels[np.argmax(counts)]


def cross_validate_forest(
    rows, y, header, model_params, n_splits=CV_FOLDS, random_state=RANDOM_STATE
):
    """Stratified K-fold accuracy on raw training rows.

    The preprocessor is refitted inside every fold, so validation rows never
    influence imputation, encoding or scaling. Returns per-fold accuracies
    of the forest and of the majority-class baseline.
    """
    params = {**model_params, "oob_score": False}
    forest_scores, baseline_scores = [], []

    for fold, (train_index, val_index) in enumerate(
        stratified_k_fold(y, n_splits=n_splits, random_state=random_state), start=1
    ):
        preprocessor = DataPreprocessor(verbose=False).fit(rows[train_index], header)
        model = RandomForest(**params).fit(
            preprocessor.transform(rows[train_index], header), y[train_index]
        )
        y_val_pred = predict_survival(model, preprocessor, rows[val_index], header)

        forest_scores.append(accuracy_score(y[val_index], y_val_pred))
        baseline_scores.append(
            float(np.mean(y[val_index] == _majority_class(y[train_index])))
        )
        logger.info(
            "  Fold %d/%d: accuracy=%.4f (majority baseline %.4f)",
            fold,
            n_splits,
            forest_scores[-1],
            baseline_scores[-1],
        )

    return forest_scores, baseline_scores


def _display_path(path):
    """Project-relative path for reports (never an absolute local path)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _class_counts(y):
    labels, counts = np.unique(y, return_counts=True)
    return {str(label): int(count) for label, count in zip(labels, counts, strict=True)}


def _rounded(value, digits=4):
    return round(float(value), digits)


def build_metrics(
    split,
    feature_names,
    model,
    model_params,
    y_pred,
    cv_scores=None,
    cv_baseline_scores=None,
    cv_folds=CV_FOLDS,
):
    """Collect every reported number in one JSON-serialisable dictionary."""
    y_test = split.y_test
    labels = np.unique(np.concatenate([split.y_train, y_test]))
    precision, recall, f1 = precision_recall_f1(y_test, y_pred, POSITIVE_LABEL)
    majority = _majority_class(split.y_train)

    metrics = {
        "dataset": {
            "path": _display_path(split.dataset_path),
            "n_rows": int(len(split.y_train) + len(y_test)),
            "n_rows_dropped_missing_target": int(split.n_dropped_missing_target),
            "class_counts": _class_counts(np.concatenate([split.y_train, y_test])),
        },
        "split": {
            "method": "random permutation (seed 42), same rows as the original code",
            "stratified": False,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "n_train": int(len(split.y_train)),
            "n_test": int(len(y_test)),
            "train_class_counts": _class_counts(split.y_train),
            "test_class_counts": _class_counts(y_test),
        },
        "excluded_columns": {
            "identifiers": sorted(IDENTIFIER_COLUMNS),
            "post_outcome_leakage": sorted(LEAKAGE_COLUMNS),
        },
        "features": list(feature_names),
        "model": {
            "type": "RandomForest (implemented from scratch in src/models)",
            "params": {"n_estimators": model.n_estimators, **model_params},
        },
        "test": {
            "accuracy": _rounded(accuracy_score(y_test, y_pred)),
            "precision": _rounded(precision),
            "recall": _rounded(recall),
            "f1": _rounded(f1),
            "positive_label": POSITIVE_LABEL,
            "confusion_matrix": {
                "labels": [int(label) for label in labels],
                "rows": "actual",
                "columns": "predicted",
                "matrix": confusion_matrix(y_test, y_pred, labels).tolist(),
            },
        },
        "oob_accuracy": _rounded(model.oob_score_),
        "baseline": {
            "strategy": "always predict the majority class of the training split",
            "majority_class": int(majority),
            "test_accuracy": _rounded(np.mean(y_test == majority)),
        },
        "feature_importances": {
            "method": "mean decrease in Gini impurity, averaged over trees",
            "values": {
                name: _rounded(value)
                for name, value in sorted(
                    zip(feature_names, model.feature_importances_, strict=True),
                    key=lambda item: item[1],
                    reverse=True,
                )
            },
        },
    }

    if cv_scores:
        metrics["cross_validation"] = {
            "n_splits": cv_folds,
            "stratified": True,
            "data": "training split only; preprocessing refitted in every fold",
            "fold_accuracy": [_rounded(score) for score in cv_scores],
            "accuracy_mean": _rounded(np.mean(cv_scores)),
            "accuracy_std": _rounded(np.std(cv_scores)),
            "baseline_accuracy_mean": _rounded(np.mean(cv_baseline_scores)),
        }

    return metrics


def save_metrics(metrics, path):
    path = Path(path)
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return path


def train_random_forest(
    csv_path=None, output_dir=None, n_estimators=100, cv_folds=CV_FOLDS
):
    """Run the full pipeline and write processed data, plots and metrics.json.

    ``cv_folds=0`` skips the cross-validation estimate.
    """
    logger.info("\n" + "=" * 70)
    logger.info("RANDOM FOREST - TITANIC DATASET")
    logger.info("=" * 70)

    output_path = ensure_output_dirs(output_dir)
    split = load_and_split(csv_path)
    (
        X_train,
        X_test,
        y_train,
        y_test,
        feature_names,
        preprocessor,
    ) = prepare_titanic_data(output_dir=output_path, split=split)

    model_params = dict(RANDOM_FOREST_PARAMS)
    forest_params = {"n_estimators": n_estimators, **model_params}

    cv_scores, cv_baseline_scores = None, None
    if cv_folds:
        logger.info("\n" + "=" * 60)
        logger.info(f"{cv_folds}-FOLD STRATIFIED CROSS-VALIDATION (training split)")
        logger.info("=" * 60)
        cv_scores, cv_baseline_scores = cross_validate_forest(
            split.train_rows, y_train, split.header, forest_params, cv_folds
        )

    logger.info("\nTraining Random Forest...")

    random_forest = RandomForest(**forest_params)
    random_forest.fit(X_train, y_train)

    # Inference path: raw test rows -> fitted preprocessor -> model.
    y_pred = predict_survival(
        random_forest, preprocessor, split.test_rows, split.header
    )
    accuracy = accuracy_score(y_test, y_pred)

    metrics = build_metrics(
        split,
        feature_names,
        random_forest,
        model_params,
        y_pred,
        cv_scores,
        cv_baseline_scores,
        cv_folds,
    )
    metrics_path = save_metrics(metrics, output_path / "metrics.json")

    test_metrics = metrics["test"]
    logger.info("\nRESULTS:")
    logger.info(f"  Accuracy: {accuracy:.4f}")
    logger.info(f"  OOB Score: {random_forest.oob_score_:.4f}")
    logger.info(
        f"  Precision: {test_metrics['precision']:.4f} | "
        f"Recall: {test_metrics['recall']:.4f} | F1: {test_metrics['f1']:.4f} "
        f"(positive class = {POSITIVE_LABEL})"
    )
    logger.info(
        f"  Majority-class baseline accuracy: "
        f"{metrics['baseline']['test_accuracy']:.4f}"
    )
    if cv_scores:
        cv = metrics["cross_validation"]
        logger.info(
            f"  {cv_folds}-fold CV accuracy (training split): "
            f"{cv['accuracy_mean']:.4f} +/- {cv['accuracy_std']:.4f}"
        )

    logger.info("\nTop 5 most important features:")
    sorted_indices = np.argsort(random_forest.feature_importances_)[::-1]

    for rank, feature_index in enumerate(sorted_indices[:5], start=1):
        logger.info(
            f"  {rank}. {feature_names[feature_index]}: "
            f"{random_forest.feature_importances_[feature_index]:.4f}"
        )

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
    logger.info(f"Metrics saved: {metrics_path}")

    return {
        "model": random_forest,
        "accuracy": accuracy,
        "feature_names": feature_names,
        "preprocessor": preprocessor,
        "y_test": y_test,
        "y_pred": y_pred,
        "plots": plot_paths,
        "metrics": metrics,
        "metrics_path": metrics_path,
    }
