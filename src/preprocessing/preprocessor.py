"""Leakage-safe preprocessing for the Titanic table, implemented with numpy.

Typical use::

    preprocessor = DataPreprocessor().fit(train_rows, header)
    X_train = preprocessor.transform(train_rows, header)
    X_test = preprocessor.transform(test_rows, header)

``fit`` learns every statistic (imputation values, category codes, scaler
parameters) from the rows it is given; ``transform`` only applies them, so the
test split and inference rows never influence preprocessing.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

IDENTIFIER_COLUMNS = {
    "passengerid",
    "passenger_id",
    "name",
    "ticket",
    "cabin",
    "home.dest",
}

# Post-outcome columns: they were recorded after survival was already known
# (`boat` = lifeboat number, `body` = body identification number), so using
# them as features leaks the target into the model.
LEAKAGE_COLUMNS = {
    "boat",
    "body",
}

# Columns that must never become model features.
NON_FEATURE_COLUMNS = IDENTIFIER_COLUMNS | LEAKAGE_COLUMNS

DEFAULT_EXCLUDE_COLUMNS = NON_FEATURE_COLUMNS | {"survived"}
MISSING_VALUES = {"", "?", "na", "nan", "none", "null"}

MISSING_STRATEGIES = {"median", "mean"}
SCALING_METHODS = {"standard", "minmax"}

# Source columns of every engineered feature (used to validate inference input).
ENGINEERED_FEATURE_SOURCES = {
    "FamilySize": ("sibsp", "parch"),
    "Title": ("name",),
    "AgeGroup": ("age",),
    "FarePerPerson": ("fare", "sibsp", "parch"),
    "IsAlone": ("sibsp", "parch"),
}

UNKNOWN_CATEGORY_CODE = -1


def normalize_column_name(name):
    return str(name).strip().casefold()


def find_column_index(header, names, required=False):
    aliases = {normalize_column_name(name) for name in names}

    for index, column_name in enumerate(header):
        if normalize_column_name(column_name) in aliases:
            return index

    if required:
        joined_names = ", ".join(names)
        raise ValueError(f"Column not found: {joined_names}")

    return None


def _is_missing(value):
    return normalize_column_name(value) in MISSING_VALUES


def _missing_mask(column):
    return np.array([_is_missing(value) for value in column], dtype=bool)


def _is_numeric_column(column):
    try:
        column.astype(float)
        return True
    except (TypeError, ValueError):
        return False


def _to_float(column, name):
    try:
        return column.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Column {name!r} contains non-numeric values") from error


def _normalized_set(columns):
    return {normalize_column_name(column) for column in columns}


def select_feature_columns(data, header, exclude_cols):
    """Return ``(indices, names, skipped)`` of numeric, non-excluded columns."""
    excluded = _normalized_set(exclude_cols)
    indices, names, skipped = [], [], []

    for index, name in enumerate(header):
        if normalize_column_name(name) in excluded:
            continue
        if _is_numeric_column(data[:, index]):
            indices.append(index)
            names.append(name)
        else:
            skipped.append(name)

    if skipped:
        logger.info("\nNon-numeric columns removed from model features:")
        for name in skipped:
            logger.info("  - %s", name)

    return indices, names, skipped


def feature_target_correlations(X, y, feature_names):
    """Pearson correlation of every feature column with the target.

    Returns ``(name, correlation)`` pairs sorted by absolute correlation;
    constant columns (undefined correlation) are left out.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    correlations = []

    for index, name in enumerate(feature_names):
        column = X[:, index]
        if np.std(column) == 0 or np.std(y) == 0:
            continue
        correlations.append((name, float(np.corrcoef(column, y)[0, 1])))

    correlations.sort(key=lambda item: abs(item[1]), reverse=True)
    return correlations


def log_feature_correlations(correlations, top_k=10):
    logger.info("Top %d features by correlation:", min(top_k, len(correlations)))
    logger.info("-" * 40)
    for rank, (name, correlation) in enumerate(correlations[:top_k], start=1):
        logger.info(f"{rank:2d}. {name:20s}: {correlation:+.4f}")


class DataPreprocessor:
    """Impute, encode, engineer and scale tabular data with numpy.

    Use :meth:`fit` on training rows and :meth:`transform` on any rows
    (training, test or inference). The older step methods
    (``handle_missing_values``, ``encode_categorical``, ``normalize_features``)
    remain available; with their default ``fit=True`` they learn their
    statistics from the data they are given, exactly as before.

    ``verbose=False`` moves the fitting report from INFO to DEBUG level
    (useful when fitting once per cross-validation fold).
    """

    def __init__(
        self,
        missing_strategy="median",
        scaling_method="standard",
        max_categories=50,
        exclude_cols=None,
        verbose=True,
    ):
        if missing_strategy not in MISSING_STRATEGIES:
            raise ValueError(
                f"missing_strategy must be one of {sorted(MISSING_STRATEGIES)}, "
                f"got {missing_strategy!r}"
            )
        if scaling_method not in SCALING_METHODS:
            raise ValueError(
                f"scaling_method must be one of {sorted(SCALING_METHODS)}, "
                f"got {scaling_method!r}"
            )
        if not isinstance(max_categories, int) or max_categories < 2:
            raise ValueError("max_categories must be an int >= 2")

        self.missing_strategy = missing_strategy
        self.scaling_method = scaling_method
        self.max_categories = max_categories
        self.exclude_cols = set(
            DEFAULT_EXCLUDE_COLUMNS if exclude_cols is None else exclude_cols
        )
        self.verbose = verbose
        self._reporting = True
        self._reset()

    def _report(self, message, *args):
        """Log fitting details at INFO (or DEBUG when ``verbose=False``)."""
        (logger.info if self._reporting else logger.debug)(message, *args)

    def _reset(self):
        self.mean_values = {}
        self.median_values = {}
        self.mode_values = {}
        self.fill_values = {}
        self.scaler_params = {}
        self.encodings = {}
        self.feature_names = None
        self.feature_names_ = None
        self.required_columns_ = None
        self.is_fitted_ = False

    # ------------------------------------------------------------------
    # Leakage-safe API
    # ------------------------------------------------------------------
    def fit(self, data, header):
        """Learn all preprocessing statistics from ``data`` (training rows)."""
        data, header = self._validate_table(data, header)
        self._reset()

        table, table_header = self._run_steps(data, header, fit=True)
        _, feature_names, _ = select_feature_columns(
            table, table_header, self.exclude_cols
        )
        if not feature_names:
            raise ValueError("No numeric features were found for the model.")

        self.feature_names_ = list(feature_names)
        self.feature_names = list(feature_names)
        self.required_columns_ = self._required_input_columns(header)
        self.is_fitted_ = True
        return self

    def transform(self, data, header):
        """Apply the fitted preprocessing and return the float feature matrix.

        ``data`` may omit the target and the excluded columns, but it must
        contain every column listed in ``required_columns_``.
        """
        self._check_is_fitted()
        data, header = self._validate_table(data, header)

        missing = [
            column
            for column in self.required_columns_
            if find_column_index(header, [column]) is None
        ]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        table, table_header = self._run_steps(data, header, fit=False)
        columns = [
            _to_float(table[:, find_column_index(table_header, [name], True)], name)
            for name in self.feature_names_
        ]
        X = np.column_stack(columns)

        if not np.all(np.isfinite(X)):
            raise ValueError("Preprocessed features contain NaN or infinite values")

        return X

    def fit_transform(self, data, header):
        return self.fit(data, header).transform(data, header)

    def _run_steps(self, data, header, fit):
        self._reporting = self.verbose
        try:
            data = self.handle_missing_values(
                data, header, exclude_cols=self.exclude_cols, fit=fit
            )
            data = self.encode_categorical(
                data, header, exclude_cols=self.exclude_cols, fit=fit
            )
            data, header = self.feature_engineering(
                data, header, verbose=fit and self.verbose
            )
            data = self.normalize_features(
                data, header, exclude_cols=self.exclude_cols, fit=fit
            )
        finally:
            self._reporting = True
        return data, header

    def _required_input_columns(self, header):
        needed = _normalized_set(self.feature_names_)
        for feature in self.feature_names_:
            needed |= set(ENGINEERED_FEATURE_SOURCES.get(feature, ()))
        return [name for name in header if normalize_column_name(name) in needed]

    def _check_is_fitted(self):
        if not self.is_fitted_:
            raise RuntimeError(
                "This DataPreprocessor is not fitted yet. Call fit() first."
            )

    @staticmethod
    def _validate_table(data, header):
        data = np.asarray(data, dtype=object)
        header = list(header)

        if data.ndim != 2:
            raise ValueError(f"Expected a 2D table, got {data.ndim}D input")
        if data.shape[0] == 0:
            raise ValueError("Expected at least one data row")
        if data.shape[1] != len(header):
            raise ValueError(
                f"Header has {len(header)} columns but data has {data.shape[1]}"
            )

        return data, header

    # ------------------------------------------------------------------
    # Step methods
    # ------------------------------------------------------------------
    def analyze_data(self, data, header):
        """Log a short data analysis report."""
        logger.info("\n" + "=" * 60)
        logger.info("DATA ANALYSIS")
        logger.info("=" * 60)

        logger.info(f"\nShape: {data.shape[0]} x {data.shape[1]}")
        logger.info(f"Columns: {len(header)}")

        logger.info("\nColumn analysis:")
        logger.info("-" * 60)

        for index, name in enumerate(header):
            column = data[:, index]
            missing_mask = _missing_mask(column)
            n_missing = int(np.sum(missing_mask))
            n_unique = len(np.unique(column))
            non_empty = column[~missing_mask]

            if len(non_empty) > 0 and _is_numeric_column(non_empty):
                values = non_empty.astype(float)
                logger.info(
                    f"{index:2d}. {name:20s} | numeric  | "
                    f"{n_unique:3d} unique | missing: {n_missing:3d} | "
                    f"mean: {np.mean(values):.2f}"
                )
            else:
                logger.info(
                    f"{index:2d}. {name:20s} | categoric | "
                    f"{n_unique:3d} unique | missing: {n_missing:3d}"
                )

        return data

    def handle_missing_values(
        self, data, header, strategy=None, exclude_cols=None, fit=True
    ):
        """Fill missing values: median/mean for numeric columns, mode otherwise.

        With ``fit=True`` the fill values are learned from ``data`` and stored
        in ``fill_values``; with ``fit=False`` the stored values are applied.
        Columns in ``exclude_cols`` are left untouched.
        """
        strategy = self.missing_strategy if strategy is None else strategy
        if strategy not in MISSING_STRATEGIES:
            raise ValueError(f"Unknown missing-value strategy: {strategy!r}")
        excluded = _normalized_set(exclude_cols or ())

        if fit:
            self._report("\n" + "=" * 60)
            self._report("MISSING VALUE IMPUTATION")
            self._report("=" * 60)

        data_clean = data.copy()

        for index, name in enumerate(header):
            if normalize_column_name(name) in excluded:
                continue

            column = data[:, index]
            missing_mask = _missing_mask(column)
            n_missing = int(np.sum(missing_mask))

            if fit:
                self._fit_fill_value(name, column[~missing_mask], strategy)

            if name not in self.fill_values or n_missing == 0:
                continue

            fill_value = self.fill_values[name]
            data_clean[missing_mask, index] = (
                str(fill_value) if isinstance(fill_value, float) else fill_value
            )

            if fit and isinstance(fill_value, float):
                self._report(
                    "%s: %d missing -> %s=%.2f", name, n_missing, strategy, fill_value
                )
            elif fit:
                self._report(f"{name}: {n_missing} missing -> mode='{fill_value}'")
            else:
                logger.debug("%s: filled %d missing values", name, n_missing)

        return data_clean

    def _fit_fill_value(self, name, non_missing, strategy):
        if len(non_missing) == 0:
            return

        if _is_numeric_column(non_missing):
            values = non_missing.astype(float)
            if strategy == "median":
                fill_value = float(np.median(values))
                self.median_values[name] = fill_value
            else:
                fill_value = float(np.mean(values))
                self.mean_values[name] = fill_value
        else:
            unique, counts = np.unique(non_missing, return_counts=True)
            fill_value = unique[np.argmax(counts)]
            self.mode_values[name] = fill_value

        self.fill_values[name] = fill_value

    def encode_categorical(
        self, data, header, exclude_cols=None, max_categories=None, fit=True
    ):
        """Encode low-cardinality categorical columns as integer labels.

        Codes follow the sorted order of the categories seen during fitting.
        Categories that were not seen during fitting are encoded as -1.
        """
        if exclude_cols is None:
            exclude_cols = DEFAULT_EXCLUDE_COLUMNS
        if max_categories is None:
            max_categories = self.max_categories

        excluded = _normalized_set(exclude_cols)

        if fit:
            self._report("\n" + "=" * 60)
            self._report("CATEGORICAL ENCODING")
            self._report("=" * 60)

        data_encoded = data.copy()

        for index, name in enumerate(header):
            if normalize_column_name(name) in excluded:
                continue

            column = data[:, index]

            if fit:
                if _is_numeric_column(column):
                    continue

                unique_values = np.unique(column)
                n_unique = len(unique_values)

                if n_unique >= max_categories:
                    self._report(f"{name}: {n_unique} categories -> skipped")
                    continue

                encoding = {value: code for code, value in enumerate(unique_values)}
                self.encodings[name] = encoding
                self._log_encoding(name, encoding)

            if name not in self.encodings:
                continue

            encoding = self.encodings[name]
            codes = np.array(
                [encoding.get(value, UNKNOWN_CATEGORY_CODE) for value in column]
            )
            n_unknown = int(np.sum(codes == UNKNOWN_CATEGORY_CODE))
            if n_unknown:
                logger.warning(
                    "%s: %d value(s) not seen during fitting -> %d",
                    name,
                    n_unknown,
                    UNKNOWN_CATEGORY_CODE,
                )
            data_encoded[:, index] = codes

        return data_encoded

    def _log_encoding(self, name, encoding):
        n_unique = len(encoding)
        self._report(f"{name}: {n_unique} category -> encoded")
        for value, code in list(encoding.items())[:5]:
            self._report(f"   '{value}' -> {code}")
        if n_unique > 5:
            self._report(f"   ... and {n_unique - 5} more")

    def feature_engineering(self, data, header, verbose=True):
        """Create Titanic-specific engineered features when source columns exist.

        This step is stateless: it learns nothing from the data.
        """
        log = logger.info if verbose else logger.debug
        log("\n" + "=" * 60)
        log("FEATURE ENGINEERING")
        log("=" * 60)

        new_columns = []
        new_names = []

        sibsp_index = find_column_index(header, ["sibsp", "SibSp"])
        parch_index = find_column_index(header, ["parch", "Parch"])
        name_index = find_column_index(header, ["name", "Name"])
        age_index = find_column_index(header, ["age", "Age"])
        fare_index = find_column_index(header, ["fare", "Fare"])

        family_size = None
        if sibsp_index is not None and parch_index is not None:
            sibsp = data[:, sibsp_index].astype(float)
            parch = data[:, parch_index].astype(float)
            family_size = sibsp + parch + 1

            new_columns.append(family_size)
            new_names.append("FamilySize")
            log("New feature: FamilySize (sibsp + parch + 1)")
        else:
            log("SibSp or Parch column was not found")

        if name_index is not None:
            title_encoding = {"Mr": 0, "Mrs": 1, "Miss": 2, "Master": 3, "Other": 4}
            titles = [_extract_title(name) for name in data[:, name_index]]

            new_columns.append(np.array([title_encoding[title] for title in titles]))
            new_names.append("Title")
            log("New feature: Title (Mr/Mrs/Miss/Master/Other)")
        else:
            log("Name column was not found")

        if age_index is not None:
            age = data[:, age_index].astype(float)
            age_group = np.zeros_like(age)
            age_group[age < 12] = 0
            age_group[(age >= 12) & (age < 18)] = 1
            age_group[(age >= 18) & (age < 60)] = 2
            age_group[age >= 60] = 3

            new_columns.append(age_group)
            new_names.append("AgeGroup")
            log("New feature: AgeGroup (0:Child, 1:Teen, 2:Adult, 3:Senior)")
        else:
            log("Age column was not found")

        if fare_index is not None and family_size is not None:
            fare = data[:, fare_index].astype(float)

            new_columns.append(fare / family_size)
            new_names.append("FarePerPerson")
            log("New feature: FarePerPerson (fare / FamilySize)")
        else:
            log("Fare, SibSp, or Parch column was not found")

        if family_size is not None:
            new_columns.append(((sibsp == 0) & (parch == 0)).astype(int))
            new_names.append("IsAlone")
            log("New feature: IsAlone (1: alone, 0: not alone)")
        else:
            log("SibSp or Parch column was not found")

        log(f"\n{len(new_names)} new features added")

        data_new = data
        for column in new_columns:
            data_new = np.column_stack([data_new, column])

        return data_new, list(header) + new_names

    def normalize_features(
        self, data, header, method=None, exclude_cols=None, fit=True
    ):
        """Scale numeric feature columns (``standard`` or ``minmax``).

        With ``fit=True`` the scaler parameters are learned from ``data``;
        with ``fit=False`` the stored ``scaler_params`` are applied. Columns
        that are constant during fitting are mapped to 0.
        """
        method = self.scaling_method if method is None else method
        if method not in SCALING_METHODS:
            raise ValueError(f"Unknown scaling method: {method!r}")
        if exclude_cols is None:
            exclude_cols = DEFAULT_EXCLUDE_COLUMNS

        excluded = _normalized_set(exclude_cols)

        if fit:
            self._report("\n" + "=" * 60)
            self._report("FEATURE NORMALIZATION")
            self._report("=" * 60)

        data_norm = data.copy()

        for index, name in enumerate(header):
            if normalize_column_name(name) in excluded:
                continue

            column = data_norm[:, index]

            if fit:
                if not _is_numeric_column(column):
                    continue
                self._fit_scaler_column(name, column.astype(float), method)

            if name not in self.scaler_params:
                continue

            data_norm[:, index] = self._scale_column(
                _to_float(column, name), self.scaler_params[name]
            )

        return data_norm

    def _fit_scaler_column(self, name, values, method):
        if method == "minmax":
            min_value = float(np.min(values))
            max_value = float(np.max(values))
            self.scaler_params[name] = {"min": min_value, "max": max_value}
            if max_value > min_value:
                self._report(
                    "%s: min=%.2f, max=%.2f -> minmax", name, min_value, max_value
                )
            else:
                self._report(f"{name}: all values are identical -> 0")
        else:
            mean_value = float(np.mean(values))
            std_value = float(np.std(values))
            self.scaler_params[name] = {"mean": mean_value, "std": std_value}
            if std_value > 0:
                self._report(
                    f"{name}: mean={mean_value:.2f}, std={std_value:.2f} -> standard"
                )
            else:
                self._report(f"{name}: std=0 -> 0")

    @staticmethod
    def _scale_column(values, params):
        if "std" in params:
            if params["std"] > 0:
                return (values - params["mean"]) / params["std"]
            return np.zeros_like(values)

        span = params["max"] - params["min"]
        if span > 0:
            return (values - params["min"]) / span
        return np.zeros_like(values)

    def select_features(self, data, header, target_name="survived", top_k=10):
        """Log the strongest absolute Pearson correlations with the target.

        This is a report only: no columns are removed. Call it on training
        rows only, because it looks at the target.
        """
        logger.info("\n" + "=" * 60)
        logger.info("FEATURE SELECTION")
        logger.info("=" * 60)

        target_index = find_column_index(header, [target_name])

        if target_index is None:
            logger.info(f"Target '{target_name}' was not found")
            return data, header

        y = data[:, target_index].astype(float)
        indices, names, _ = select_feature_columns(
            data, header, NON_FEATURE_COLUMNS | {normalize_column_name(target_name)}
        )
        X = data[:, indices].astype(float) if indices else np.empty((len(y), 0))
        log_feature_correlations(feature_target_correlations(X, y, names), top_k)

        return data, header


def _extract_title(name):
    name_lower = str(name).casefold()

    if "mr." in name_lower:
        return "Mr"
    if "mrs." in name_lower:
        return "Mrs"
    if "miss." in name_lower:
        return "Miss"
    if "master." in name_lower:
        return "Master"
    return "Other"
