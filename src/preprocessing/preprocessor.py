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


def _is_numeric_column(column):
    try:
        column.astype(float)
        return True
    except (TypeError, ValueError):
        return False


class DataPreprocessor:
    """Clean, encode, engineer, and normalize tabular data with numpy."""

    def __init__(self):
        self.mean_values = {}
        self.median_values = {}
        self.mode_values = {}
        self.scaler_params = {}
        self.encodings = {}
        self.feature_names = None

    def analyze_data(self, data, header):
        """Print a short data analysis report."""
        logger.info("\n" + "=" * 60)
        logger.info("DATA ANALYSIS")
        logger.info("=" * 60)

        logger.info(f"\nShape: {data.shape[0]} x {data.shape[1]}")
        logger.info(f"Columns: {len(header)}")

        logger.info("\nColumn analysis:")
        logger.info("-" * 60)

        for index, name in enumerate(header):
            column = data[:, index]
            missing_mask = np.array([_is_missing(value) for value in column])
            n_missing = int(np.sum(missing_mask))
            unique_values = np.unique(column)
            n_unique = len(unique_values)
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

    def handle_missing_values(self, data, header, strategy="median"):
        """Fill missing values with median/mean for numeric and mode for categoric."""
        logger.info("\n" + "=" * 60)
        logger.info("MISSING VALUE IMPUTATION")
        logger.info("=" * 60)

        data_clean = data.copy()

        for index, name in enumerate(header):
            column = data[:, index]
            missing_mask = np.array([_is_missing(value) for value in column])
            n_missing = int(np.sum(missing_mask))

            if n_missing == 0:
                continue

            non_missing = column[~missing_mask]
            is_numeric = len(non_missing) > 0 and _is_numeric_column(non_missing)

            if is_numeric:
                non_missing_numeric = non_missing.astype(float)

                if strategy == "median":
                    fill_value = np.median(non_missing_numeric)
                    self.median_values[name] = fill_value
                else:
                    fill_value = np.mean(non_missing_numeric)
                    self.mean_values[name] = fill_value

                data_clean[missing_mask, index] = str(fill_value)
                logger.info(
                    "%s: %d missing -> %s=%.2f", name, n_missing, strategy, fill_value
                )
            elif len(non_missing) > 0:
                unique, counts = np.unique(non_missing, return_counts=True)
                mode_index = np.argmax(counts)
                fill_value = unique[mode_index]
                self.mode_values[name] = fill_value

                data_clean[missing_mask, index] = fill_value
                logger.info(f"{name}: {n_missing} missing -> mode='{fill_value}'")

        return data_clean

    def encode_categorical(self, data, header, exclude_cols=None, max_categories=50):
        """Encode low-cardinality categorical columns as integer labels."""
        if exclude_cols is None:
            exclude_cols = DEFAULT_EXCLUDE_COLUMNS

        excluded = {normalize_column_name(column) for column in exclude_cols}

        logger.info("\n" + "=" * 60)
        logger.info("CATEGORICAL ENCODING")
        logger.info("=" * 60)

        data_encoded = data.copy()

        for index, name in enumerate(header):
            if normalize_column_name(name) in excluded:
                continue

            column = data[:, index]

            if _is_numeric_column(column):
                continue

            unique_values = np.unique(column)
            n_unique = len(unique_values)

            if n_unique >= max_categories:
                logger.info(f"{name}: {n_unique} categories -> skipped")
                continue

            encoding = {value: code for code, value in enumerate(unique_values)}
            self.encodings[name] = encoding

            encoded_column = np.array([encoding[value] for value in column])
            data_encoded[:, index] = encoded_column

            logger.info(f"{name}: {n_unique} category -> encoded")
            for value, code in list(encoding.items())[:5]:
                logger.info(f"   '{value}' -> {code}")
            if n_unique > 5:
                logger.info(f"   ... and {n_unique - 5} more")

        return data_encoded

    def feature_engineering(self, data, header):
        """Create Titanic-specific engineered features when source columns exist."""
        logger.info("\n" + "=" * 60)
        logger.info("FEATURE ENGINEERING")
        logger.info("=" * 60)

        data_new = data.copy()
        header_new = header.copy()
        new_features = []

        sibsp_index = find_column_index(header, ["sibsp", "SibSp"])
        parch_index = find_column_index(header, ["parch", "Parch"])
        name_index = find_column_index(header, ["name", "Name"])
        age_index = find_column_index(header, ["age", "Age"])
        fare_index = find_column_index(header, ["fare", "Fare"])

        if sibsp_index is not None and parch_index is not None:
            sibsp = data[:, sibsp_index].astype(float)
            parch = data[:, parch_index].astype(float)
            family_size = sibsp + parch + 1

            data_new = np.column_stack([data_new, family_size])
            header_new.append("FamilySize")
            new_features.append("FamilySize")
            logger.info("New feature: FamilySize (sibsp + parch + 1)")
        else:
            logger.info("SibSp or Parch column was not found")

        if name_index is not None:
            titles = []

            for name in data[:, name_index]:
                name_lower = str(name).casefold()

                if "mr." in name_lower:
                    titles.append("Mr")
                elif "mrs." in name_lower:
                    titles.append("Mrs")
                elif "miss." in name_lower:
                    titles.append("Miss")
                elif "master." in name_lower:
                    titles.append("Master")
                else:
                    titles.append("Other")

            title_encoding = {"Mr": 0, "Mrs": 1, "Miss": 2, "Master": 3, "Other": 4}
            title_encoded = np.array([title_encoding[title] for title in titles])

            data_new = np.column_stack([data_new, title_encoded])
            header_new.append("Title")
            new_features.append("Title")
            logger.info("New feature: Title (Mr/Mrs/Miss/Master/Other)")
        else:
            logger.info("Name column was not found")

        if age_index is not None:
            age = data[:, age_index].astype(float)
            age_group = np.zeros_like(age)
            age_group[age < 12] = 0
            age_group[(age >= 12) & (age < 18)] = 1
            age_group[(age >= 18) & (age < 60)] = 2
            age_group[age >= 60] = 3

            data_new = np.column_stack([data_new, age_group])
            header_new.append("AgeGroup")
            new_features.append("AgeGroup")
            logger.info("New feature: AgeGroup (0:Child, 1:Teen, 2:Adult, 3:Senior)")
        else:
            logger.info("Age column was not found")

        if (
            fare_index is not None
            and sibsp_index is not None
            and parch_index is not None
        ):
            fare = data[:, fare_index].astype(float)
            sibsp = data[:, sibsp_index].astype(float)
            parch = data[:, parch_index].astype(float)
            family_size = sibsp + parch + 1
            fare_per_person = fare / family_size

            data_new = np.column_stack([data_new, fare_per_person])
            header_new.append("FarePerPerson")
            new_features.append("FarePerPerson")
            logger.info("New feature: FarePerPerson (fare / FamilySize)")
        else:
            logger.info("Fare, SibSp, or Parch column was not found")

        if sibsp_index is not None and parch_index is not None:
            sibsp = data[:, sibsp_index].astype(float)
            parch = data[:, parch_index].astype(float)
            is_alone = ((sibsp == 0) & (parch == 0)).astype(int)

            data_new = np.column_stack([data_new, is_alone])
            header_new.append("IsAlone")
            new_features.append("IsAlone")
            logger.info("New feature: IsAlone (1: alone, 0: not alone)")
        else:
            logger.info("SibSp or Parch column was not found")

        logger.info(f"\n{len(new_features)} new features added")

        return data_new, header_new

    def normalize_features(self, data, header, method="standard", exclude_cols=None):
        """Normalize numeric feature columns."""
        if exclude_cols is None:
            exclude_cols = DEFAULT_EXCLUDE_COLUMNS

        excluded = {normalize_column_name(column) for column in exclude_cols}

        logger.info("\n" + "=" * 60)
        logger.info("FEATURE NORMALIZATION")
        logger.info("=" * 60)

        data_norm = data.copy()

        for index, name in enumerate(header):
            if normalize_column_name(name) in excluded:
                continue

            column = data_norm[:, index]

            if not _is_numeric_column(column):
                continue

            column_float = column.astype(float)

            if method == "minmax":
                min_value = np.min(column_float)
                max_value = np.max(column_float)

                if max_value > min_value:
                    data_norm[:, index] = (column_float - min_value) / (
                        max_value - min_value
                    )
                    self.scaler_params[name] = {"min": min_value, "max": max_value}
                    logger.info(
                        "%s: min=%.2f, max=%.2f -> minmax", name, min_value, max_value
                    )
                else:
                    data_norm[:, index] = 0
                    logger.info(f"{name}: all values are identical -> 0")
            elif method == "standard":
                mean_value = np.mean(column_float)
                std_value = np.std(column_float)

                if std_value > 0:
                    data_norm[:, index] = (column_float - mean_value) / std_value
                    self.scaler_params[name] = {"mean": mean_value, "std": std_value}
                    logger.info(
                        f"{name}: mean={mean_value:.2f}, "
                        f"std={std_value:.2f} -> standard"
                    )
                else:
                    data_norm[:, index] = 0
                    logger.info(f"{name}: std=0 -> 0")

        return data_norm

    def select_features(self, data, header, target_name="survived", top_k=10):
        """Print strongest absolute Pearson correlations with the target."""
        logger.info("\n" + "=" * 60)
        logger.info("FEATURE SELECTION")
        logger.info("=" * 60)

        target_index = find_column_index(header, [target_name])

        if target_index is None:
            logger.info(f"Target '{target_name}' was not found")
            return data, header

        y = data[:, target_index].astype(float)
        correlations = []

        for index, name in enumerate(header):
            normalized_name = normalize_column_name(name)

            if index == target_index or normalized_name in NON_FEATURE_COLUMNS:
                continue

            try:
                column = data[:, index].astype(float)
                correlation = np.corrcoef(column, y)[0, 1]
            except (TypeError, ValueError):
                continue

            if not np.isnan(correlation):
                correlations.append((name, abs(correlation), correlation))

        correlations.sort(key=lambda item: item[1], reverse=True)

        logger.info(f"Top {min(top_k, len(correlations))} features by correlation:")
        logger.info("-" * 40)

        for index, (name, _, correlation) in enumerate(correlations[:top_k]):
            logger.info(f"{index + 1:2d}. {name:20s}: {correlation:+.4f}")

        return data, header
