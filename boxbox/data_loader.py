
from pathlib import Path

import pandas as pd


def load_data(file_path):

    path = Path(file_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise IsADirectoryError(f"Expected a file, received a directory: {path}")

    extension = path.suffix.lower()

    if extension not in {".csv", ".json"}:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            "Supported formats are CSV and JSON."
        )

    try:
        if extension == ".csv":
            data = pd.read_csv(path)
        else:
            data = pd.read_json(path)

    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The file is empty: {path}") from exc

    except (pd.errors.ParserError, ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Unable to parse dataset: {path}") from exc

    if data.empty:
        raise ValueError(f"The dataset contains no records: {path}")

    return data
