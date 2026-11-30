
import pandas as pd

from boxbox.data_validation import MISSING_MARKERS, validate_race_data


# Numerical measurements, expressed as floating-point values.
NUMERIC_COLUMNS = [
    "time",
    "s1",
    "s2",
    "s3",
    "pin",
    "pout",
    "s1T",
    "s2T",
    "s3T",
    "vi1",
    "vi2",
    "vfl",
    "vst",
]

# Columns that should contain whole numbers.
INTEGER_COLUMNS = [
    "lap",
    "stint",
    "life",
    "pos",
]

# Source quality flags represented as Boolean values.
BOOLEAN_COLUMNS = [
    "pb",
    "del",
    "ff1G",
    "iacc",
]


def normalize_missing_values(df):
    """
    Replace string representations of missing values with pd.NA.

    Returns a copy and does not modify the original DataFrame.
    """
    result = df.copy(deep=True)

    def normalize(value):
        if isinstance(value, str):
            if value.strip().lower() in MISSING_MARKERS:
                return pd.NA
        return value

    for column in result.columns:
        result[column] = result[column].map(normalize)

    return result


def convert_numeric_columns(df):
    """
    Convert known numerical columns into appropriate numeric types.

    Raises ValueError if a non-missing value cannot be converted.
    Integer columns use pandas nullable Int64.
    """
    result = df.copy(deep=True)

    for column in NUMERIC_COLUMNS + INTEGER_COLUMNS:
        if column not in result.columns:
            continue

        original = result[column]
        converted = pd.to_numeric(original, errors="coerce")

        invalid_mask = original.notna() & converted.isna()

        if invalid_mask.any():
            invalid_values = original[invalid_mask].unique()[:5]

            raise ValueError(
                f"Invalid numeric values in '{column}': "
                f"{invalid_values}"
            )

        if column in INTEGER_COLUMNS:
            fractional_values = (
                converted.notna()
                & (converted % 1 != 0)
            )

            if fractional_values.any():
                raise ValueError(
                    f"Column '{column}' contains non-integer values."
                )

            result[column] = converted.astype("Int64")

        else:
            result[column] = converted.astype("float64")

    return result


def convert_boolean_columns(df):
    """
    Convert source quality flags to nullable Boolean columns.

    Supports Python booleans and string representations of booleans.
    Missing values remain pd.NA.
    """
    result = df.copy(deep=True)

    for column in BOOLEAN_COLUMNS:
        if column not in result.columns:
            continue

        def convert_boolean(value):
            if pd.isna(value):
                return pd.NA

            normalized = str(value).strip().lower()

            if normalized == "true":
                return True

            if normalized == "false":
                return False

            raise ValueError(
                f"Unexpected boolean value in '{column}': {value}"
            )

        result[column] = (
            result[column]
            .map(convert_boolean)
            .astype("boolean")
        )

    return result


def preserve_track_status(df):
    """
    Preserve track status codes as strings.

    Multiple status codes can occur during a single lap.
    They must not be interpreted as ordinary numerical values.
    """
    result = df.copy(deep=True)

    if "status" in result.columns:
        result["status"] = result["status"].astype("string")

    return result


def preserve_driver_number(df):
    """
    Preserve driver numbers as strings rather than integers.

    This avoids treating identifiers as numerical measurements
    and preserves any leading zeros.
    """
    result = df.copy(deep=True)

    if "dNum" in result.columns:
        result["dNum"] = result["dNum"].astype("string")

    return result


def preprocess_race_data(df):
    """
    Execute the complete race-data preprocessing pipeline.

    Processing steps:
    1. Validate the input dataset.
    2. Normalize missing values.
    3. Convert numerical measurements and integer columns.
    4. Convert quality flags to nullable booleans.
    5. Preserve track status codes as strings.
    6. Preserve driver numbers as strings.

    The original DataFrame remains unchanged.
    """
    validate_race_data(df)

    result = normalize_missing_values(df)
    result = convert_numeric_columns(result)
    result = convert_boolean_columns(result)
    result = preserve_track_status(result)
    result = preserve_driver_number(result)

    return result
