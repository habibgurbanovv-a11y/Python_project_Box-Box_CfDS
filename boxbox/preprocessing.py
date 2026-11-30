
import pandas as pd

from boxbox.data_validation import MISSING_MARKERS, validate_race_data


# Columns that represent numerical measurements.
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
]

# Columns that should contain whole numbers.
INTEGER_COLUMNS = [
    "lap",
    "stint",
    "life",
    "pos",
    "dNum",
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
    Convert the pb column to pandas nullable Boolean.

    Recognizes True, False and missing values.
    """
    result = df.copy(deep=True)

    if "pb" not in result.columns:
        return result

    def convert_boolean(value):
        if pd.isna(value):
            return pd.NA

        if isinstance(value, bool):
            return value

        if isinstance(value, str):
            normalized = value.strip().lower()

            if normalized == "true":
                return True

            if normalized == "false":
                return False

        raise ValueError(
            f"Unexpected boolean value in 'pb': {value}"
        )

    result["pb"] = (
        result["pb"]
        .map(convert_boolean)
        .astype("boolean")
    )

    return result


def preprocess_race_data(df):
    """
    Run the complete preprocessing pipeline.

    The original DataFrame remains unchanged.
    """
    validate_race_data(df)

    result = normalize_missing_values(df)
    result = convert_numeric_columns(result)
    result = convert_boolean_columns(result)

    return result
