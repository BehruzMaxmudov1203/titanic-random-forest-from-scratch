import argparse

from src.pipeline import DEFAULT_DATASET, DEFAULT_OUTPUT_DIR, train_random_forest


def parse_args():
    parser = argparse.ArgumentParser(description="Titanic Random Forest pipeline")
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_DATASET),
        help="CSV dataset path. Default: data/titanic.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Folder for processed CSV files. Default: outputs/",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of trees in the Random Forest.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    train_random_forest(
        csv_path=args.csv,
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
