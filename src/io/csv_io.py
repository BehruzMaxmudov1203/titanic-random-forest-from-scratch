import csv
from pathlib import Path

import numpy as np


def _list_available_csv_files():
    seen = set()
    csv_files = []

    for folder in (Path("."), Path("data")):
        if not folder.exists():
            continue

        for path in sorted(folder.glob("*.csv")):
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                csv_files.append(path)

    return csv_files


def load_local_csv(filename, has_header=True, delimiter=","):
    """Read a local CSV file into a numpy object array."""
    path = Path(filename).expanduser()

    if not path.exists():
        print(f"File not found: {path}")
        csv_files = _list_available_csv_files()

        if csv_files:
            print("Available CSV files:")
            for csv_file in csv_files:
                print(f"  - {csv_file}")

        return None, None

    print(f"File found: {path}")

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter=delimiter)
        rows = [row for row in reader if any(cell.strip() for cell in row)]

    if not rows:
        print("The CSV file is empty.")
        return np.array([], dtype=object), []

    if has_header:
        header = [cell.strip().lstrip("\ufeff") for cell in rows[0]]
        data_rows = rows[1:]
    else:
        header = [f"col_{index}" for index in range(len(rows[0]))]
        data_rows = rows

    data = np.array(
        [[cell.strip() for cell in row] for row in data_rows],
        dtype=object,
    )

    print(f"{len(data)} data rows loaded")
    print(f"{len(header)} columns found")

    return data, header


def save_numpy_to_csv(data, filename, header=None):
    """Save a numpy array to CSV."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)

        if header is not None:
            writer.writerow(header)

        writer.writerows(data)
