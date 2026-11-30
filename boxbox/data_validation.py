
import pandas as pd


# Minimum columns needed for the core race analysis.
REQUIRED_COLUMNS = [
    "drv",
    "team",
    "lap",
    "time",
    "compound",
    "stint",
]

# Missing values in the source dataset may be stored as strings.
MISSING_MARKERS = {"none", "nan", "null", "", "na", "n/a"}


def validate_race_data(df, required_columns=None):
    """
    Validate the basic structure of a race-lap DataFrame.

    Missing lap times are allowed because some records in the
    original dataset may legitimately have incomplete timing data.

    Raises:
        TypeError: If the input is not a pandas DataFrame.
        ValueError: If the dataset is empty or structurally invalid.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    if required_columns is None:
        required_columns = REQUIRED_COLUMNS

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Driver identifiers must be present.
    invalid_drivers = (
        df["drv"].isna()
        | df["drv"].astype("string").str.strip().eq("")
    )

    if invalid_drivers.any():
        raise ValueError(
            "Some records have missing driver identifiers."
        )

    # Lap numbers must be numeric and positive.
    lap_numbers = pd.to_numeric(df["lap"], errors="coerce")

    if lap_numbers.isna().any() or (lap_numbers <= 0).any():
        raise ValueError(
            "Lap numbers must be valid positive numeric values."
        )

    return True


def _is_missing_marker(value):
    """Check whether a value represents a missing-value marker."""
    if isinstance(value, str):
        return value.strip().lower() in MISSING_MARKERS

    return False


def generate_data_quality_report(df):
    """
    Generate a data-quality report without modifying the input.

    Returns:
        A dictionary containing dataset overview and column-level
        missing-value statistics.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot generate a report for an empty dataset.")

    column_reports = []

    for column in df.columns:
        series = df[column]

        missing_mask = (
            series.isna()
            | series.map(_is_missing_marker)
        )

        missing_count = int(missing_mask.sum())
        missing_percentage = (
            missing_count / len(df) * 100
        )

        string_marker_count = int(
            series.map(_is_missing_marker).sum()
        )

        column_reports.append({
            "column": column,
            "data_type": str(series.dtype),
            "missing_values": missing_count,
            "missing_percentage": round(
                missing_percentage, 2
            ),
            "string_missing_markers": string_marker_count,
        })

    duplicate_laps = 0

    if {"drv", "lap"}.issubset(df.columns):
        duplicate_laps = int(
            df.duplicated(subset=["drv", "lap"]).sum()
        )

    return {
        "overview": {
            "rows": len(df),
            "columns": len(df.columns),
            "duplicate_driver_lap_rows": duplicate_laps,
        },
        "columns": pd.DataFrame(column_reports),
    }
