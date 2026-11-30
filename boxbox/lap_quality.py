
import numpy as np
import pandas as pd

from boxbox.data_validation import (
    MISSING_MARKERS,
    validate_race_data,
)


def _is_missing(value):
    """Recognize pandas missing values and source missing markers."""
    if pd.isna(value):
        return True

    if isinstance(value, str):
        return value.strip().lower() in MISSING_MARKERS

    return False


def _present_mask(series):
    """Identify non-missing values."""
    return series.map(
        lambda value: not _is_missing(value)
    ).to_numpy(dtype=bool)


def _true_mask(series, column_name):
    """Convert quality flags into Boolean values."""
    def parse(value):
        if _is_missing(value):
            return False

        normalized = str(value).strip().lower()

        if normalized == "true":
            return True

        if normalized == "false":
            return False

        raise ValueError(
            f"Unexpected Boolean value in '{column_name}': {value}"
        )

    return series.map(parse).to_numpy(dtype=bool)


def filter_laps(
    df,
    *,
    exclude_pit_in=True,
    exclude_pit_out=True,
    exclude_non_green=True,
    exclude_deleted=True,
    exclude_generated=True,
    exclude_inaccurate_sync=False,
    exclude_first_lap=False,
    require_valid_time=True,
):
    """
    Filter race laps for race-quality and representative-pace analysis.

    The original DataFrame is never modified.

    First laps and iacc=False records are retained by default.

    Returns:
        filtered_df: DataFrame containing retained laps.
        report: Dictionary containing summary and row-level details.

    Exclusion counts by reason may overlap.
    """
    validate_race_data(df)

    reason_masks = {}

    # 1. Missing, invalid or non-positive lap times.
    if require_valid_time:
        numeric_time = pd.to_numeric(
            df["time"].map(
                lambda value: pd.NA if _is_missing(value) else value
            ),
            errors="coerce",
        )

        valid_time = (
            numeric_time.notna()
            & np.isfinite(numeric_time.fillna(0))
            & numeric_time.gt(0)
        ).to_numpy(dtype=bool)

        reason_masks["missing_or_invalid_time"] = ~valid_time

    # 2. Pit-in laps.
    if exclude_pit_in and "pin" in df.columns:
        reason_masks["pit_in_lap"] = _present_mask(df["pin"])

    # 3. Pit-out laps.
    if exclude_pit_out and "pout" in df.columns:
        reason_masks["pit_out_lap"] = _present_mask(df["pout"])

    # 4. Track conditions.
    if exclude_non_green and "status" in df.columns:
        status = df["status"].astype("string").str.strip()

        missing_status = (
            status.isna()
            | status.str.lower().isin(MISSING_MARKERS)
        ).to_numpy(dtype=bool)

        non_green_status = (
            status.fillna("").str.contains(r"[^1]", regex=True)
        ).to_numpy(dtype=bool)

        reason_masks["missing_track_status"] = missing_status

        reason_masks["non_green_track_status"] = (
            non_green_status & ~missing_status
        )

    # 5. Steward-deleted laps.
    if exclude_deleted and "del" in df.columns:
        reason_masks["steward_deleted"] = _true_mask(
            df["del"], "del"
        )

    # 6. Generated records.
    if exclude_generated and "ff1G" in df.columns:
        reason_masks["generated_record"] = _true_mask(
            df["ff1G"], "ff1G"
        )

    # 7. Optional timing synchronization exclusion.
    if exclude_inaccurate_sync and "iacc" in df.columns:
        reason_masks["inaccurate_timing_sync"] = (
            ~_true_mask(df["iacc"], "iacc")
        )

    # 8. Optional first-lap exclusion.
    if exclude_first_lap:
        lap_numbers = pd.to_numeric(
            df["lap"], errors="coerce"
        )

        reason_masks["first_lap"] = (
            lap_numbers.eq(1)
            .fillna(False)
            .to_numpy(dtype=bool)
        )

    # Combine all exclusion reasons.
    excluded = np.zeros(len(df), dtype=bool)

    for mask in reason_masks.values():
        excluded |= mask

    included = ~excluded

    # Preserve original index and columns.
    filtered_df = df.iloc[np.flatnonzero(included)].copy()

    # Build row-level exclusion details.
    exclusion_reasons = []

    for row_number in range(len(df)):
        reasons = [
            reason
            for reason, mask in reason_masks.items()
            if mask[row_number]
        ]

        exclusion_reasons.append("; ".join(reasons))

    details = pd.DataFrame({
        "original_index": df.index.to_list(),
        "drv": df["drv"].to_numpy(),
        "lap": df["lap"].to_numpy(),
        "time": df["time"].to_numpy(),
        "included": included,
        "exclusion_reasons": exclusion_reasons,
    })

    summary = {
        "total_laps": len(df),
        "retained_laps": int(included.sum()),
        "excluded_laps": int(excluded.sum()),
        "excluded_by_reason": {
            reason: int(mask.sum())
            for reason, mask in reason_masks.items()
        },
    }

    report = {
        "summary": summary,
        "details": details,
    }

    return filtered_df, report

