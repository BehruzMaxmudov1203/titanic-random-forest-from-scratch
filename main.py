import argparse
import logging

from src.pipeline import (
    CV_FOLDS,
    DEFAULT_DATASET,
    DEFAULT_OUTPUT_DIR,
    ensure_output_dirs,
    train_random_forest,
)


def _cv_folds(value):
    folds = int(value)
    if folds != 0 and folds < 2:
        raise argparse.ArgumentTypeError("must be 0 (skip) or an integer >= 2")
    return folds


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Titanic Random Forest pipeline")
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_DATASET),
        help="CSV dataset path. Default: data/titanic.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Folder for processed CSV files and plots. Default: outputs/",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of trees in the Random Forest. Default: 100",
    )
    parser.add_argument(
        "--cv-folds",
        type=_cv_folds,
        default=CV_FOLDS,
        help=(
            "Stratified cross-validation folds on the training split "
            f"(0 skips it). Default: {CV_FOLDS}"
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity. Default: INFO",
    )

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(message)s")
    ensure_output_dirs(args.output_dir)
    train_random_forest(
        csv_path=args.csv,
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
        cv_folds=args.cv_folds,
    )


if __name__ == "__main__":
    main()
