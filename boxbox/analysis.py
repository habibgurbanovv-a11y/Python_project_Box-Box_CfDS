
import numpy as np
import pandas as pd


# ============================================================
# DRIVER LAP-TIME PREPARATION
# ============================================================

def _prepare_lap_data(df):
    """
    Return a copy containing valid driver identifiers and lap times.

    Missing timing markers are excluded.
    Invalid non-missing values raise an error.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required_columns = {"drv", "time"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = df.copy(deep=True)

    raw_time = result["time"]
    numeric_time = pd.to_numeric(raw_time, errors="coerce")

    missing_markers = (
        raw_time.astype("string")
        .str.strip()
        .str.lower()
        .isin({"none", "nan", "null", "", "na", "n/a"})
    )

    invalid_values = (
        raw_time.notna()
        & numeric_time.isna()
        & ~missing_markers
    )

    if invalid_values.any():
        examples = raw_time[invalid_values].unique()[:5]
        raise ValueError(
            f"Invalid lap-time values: {examples}"
        )

    result["time"] = numeric_time

    valid_rows = (
        result["drv"].notna()
        & result["drv"].astype("string").str.strip().ne("")
        & result["time"].notna()
        & np.isfinite(result["time"])
        & result["time"].gt(0)
    )

    return result.loc[valid_rows].copy()


# ============================================================
# DRIVER ANALYSIS
# ============================================================

def calculate_average_lap_time(df):
    """Calculate average valid lap time for each driver."""
    valid_df = _prepare_lap_data(df)

    return (
        valid_df.groupby("drv")["time"]
        .mean()
        .sort_values(ascending=True)
    )


def calculate_fastest_driver(df):
    """
    Return the driver with the lowest average valid lap time.

    This measures average pace, not the fastest individual lap.
    """
    average_times = calculate_average_lap_time(df)

    if average_times.empty:
        raise ValueError("No valid lap times available.")

    return average_times.idxmin()


def calculate_fastest_lap(df):
    """
    Return all records tied for the fastest individual lap.
    """
    valid_df = _prepare_lap_data(df)

    if valid_df.empty:
        raise ValueError("No valid lap times available.")

    fastest_time = valid_df["time"].min()

    result_columns = [
        column for column in
        ["drv", "team", "lap", "time", "compound", "stint"]
        if column in valid_df.columns
    ]

    return (
        valid_df.loc[
            valid_df["time"].eq(fastest_time),
            result_columns
        ]
        .sort_values(
            ["drv", "lap"] if "lap" in result_columns else ["drv"]
        )
        .reset_index(drop=True)
    )


def calculate_driver_ranking(df, min_laps=1):
    """
    Rank drivers by average valid lap time.

    Lower average lap time receives a better rank.
    Tied averages receive the same rank.
    """
    if min_laps < 1:
        raise ValueError("min_laps must be at least 1.")

    valid_df = _prepare_lap_data(df)

    ranking = (
        valid_df.groupby("drv")["time"]
        .agg(["mean", "count"])
        .rename(columns={
            "mean": "time",
            "count": "lap_count"
        })
    )

    ranking = ranking[
        ranking["lap_count"] >= min_laps
    ].copy()

    if ranking.empty:
        raise ValueError(
            "No drivers meet the minimum lap requirement."
        )

    ranking["rank"] = ranking["time"].rank(
        method="min",
        ascending=True
    ).astype(int)

    return (
        ranking.reset_index()
        [["rank", "drv", "time", "lap_count"]]
        .sort_values(["rank", "drv"])
        .reset_index(drop=True)
    )


def calculate_driver_consistency(df, min_laps=2):
    """
    Calculate sample standard deviation of lap times.

    Lower standard deviation indicates more consistent lap times.
    """
    if min_laps < 2:
        raise ValueError("min_laps must be at least 2.")

    valid_df = _prepare_lap_data(df)

    statistics = valid_df.groupby("drv")["time"].agg(
        ["std", "count"]
    )

    consistency = statistics["std"].where(
        statistics["count"] >= min_laps
    )

    return consistency.sort_values(ascending=True)


def calculate_driver_statistics(df):
    """
    Calculate average, standard deviation, minimum,
    maximum and number of valid laps for each driver.
    """
    valid_df = _prepare_lap_data(df)

    statistics = (
        valid_df.groupby("drv")["time"]
        .agg(["mean", "std", "min", "max", "count"])
        .rename(columns={"count": "lap_count"})
    )

    return statistics.sort_values("mean", ascending=True)


# ============================================================
# TYRE DEGRADATION
# ============================================================

def calculate_tyre_degradation(
    df,
    max_lap_time=100,
    min_observations=8
):
    """
    Calculate average lap time by tyre compound and tyre life.

    Filters unusually slow laps and groups with insufficient
    observations.
    """
    tyre_df = df[
        df["time"] < max_lap_time
    ].copy()

    tyre_analysis = (
        tyre_df.groupby(["compound", "life"])["time"]
        .agg(["mean", "count"])
        .reset_index()
    )

    reliable_tyre_ages = tyre_analysis[
        tyre_analysis["count"] >= min_observations
    ].copy()

    return reliable_tyre_ages


# ============================================================
# PIT-STOP ANALYSIS
# ============================================================

def calculate_pit_stop_counts(df):
    """Count recorded pit entries for each driver."""
    pit_entries = df[df["pin"] != "None"]

    pit_stop_counts = (
        pit_entries.groupby("drv")
        .size()
        .reset_index(name="pit_stops")
        .sort_values(
            by="pit_stops",
            ascending=False
        )
    )

    return pit_stop_counts


# ============================================================
# TYRE STRATEGY
# ============================================================

def calculate_tyre_strategy(df):
    """Summarize tyre strategy by driver and stint."""
    tyre_strategy = (
        df.groupby(["drv", "stint", "compound"])
        .agg(
            first_lap=("lap", "min"),
            last_lap=("lap", "max"),
            recorded_laps=("lap", "count")
        )
        .reset_index()
        .sort_values(by=["drv", "stint"])
    )

    return tyre_strategy


# ============================================================
# SECTOR DATA PREPARATION
# ============================================================

def _prepare_sector_data(df, sector):
    """
    Prepare valid observations for one sector independently.

    Missing sector times are excluded.
    Invalid non-missing values raise an error.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    sector = str(sector).strip().lower()

    if sector not in {"s1", "s2", "s3"}:
        raise ValueError(
            "sector must be one of: 's1', 's2', 's3'."
        )

    required_columns = {"drv", sector}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = df.copy(deep=True)
    raw_time = result[sector]

    numeric_time = pd.to_numeric(
        raw_time,
        errors="coerce"
    )

    missing_markers = (
        raw_time.astype("string")
        .str.strip()
        .str.lower()
        .isin({"none", "nan", "null", "", "na", "n/a"})
    )

    invalid_values = (
        raw_time.notna()
        & numeric_time.isna()
        & ~missing_markers
    )

    if invalid_values.any():
        examples = raw_time[invalid_values].unique()[:5]
        raise ValueError(
            f"Invalid {sector} values: {examples}"
        )

    result[sector] = numeric_time

    valid_rows = (
        result["drv"].notna()
        & result["drv"].astype("string").str.strip().ne("")
        & result[sector].notna()
        & np.isfinite(result[sector])
        & result[sector].gt(0)
    )

    return result.loc[valid_rows].copy()


# ============================================================
# DRIVER SECTOR ANALYSIS
# ============================================================

def calculate_average_sector_time(df, sector):
    """Calculate average sector time for each driver."""
    valid_df = _prepare_sector_data(df, sector)
    sector = str(sector).strip().lower()

    return (
        valid_df.groupby("drv")[sector]
        .mean()
        .sort_values(ascending=True)
    )


def calculate_fastest_sector(df, sector):
    """Return all records tied for the fastest individual sector."""
    valid_df = _prepare_sector_data(df, sector)
    sector = str(sector).strip().lower()

    if valid_df.empty:
        raise ValueError(
            f"No valid {sector} observations available."
        )

    fastest_time = valid_df[sector].min()

    result_columns = [
        column for column in
        ["drv", "team", "lap", "compound", "stint", sector]
        if column in valid_df.columns
    ]

    return (
        valid_df.loc[
            valid_df[sector].eq(fastest_time),
            result_columns
        ]
        .sort_values(
            ["drv", "lap"] if "lap" in result_columns else ["drv"]
        )
        .reset_index(drop=True)
    )


def calculate_sector_ranking(df, sector, min_laps=1):
    """
    Rank drivers by average sector time.

    Drivers need at least min_laps valid observations.
    """
    if min_laps < 1:
        raise ValueError("min_laps must be at least 1.")

    valid_df = _prepare_sector_data(df, sector)
    sector = str(sector).strip().lower()

    ranking = (
        valid_df.groupby("drv")[sector]
        .agg(["mean", "count"])
        .rename(columns={
            "mean": "sector_time",
            "count": "lap_count"
        })
    )

    ranking = ranking[
        ranking["lap_count"] >= min_laps
    ].copy()

    if ranking.empty:
        raise ValueError(
            "No drivers meet the minimum sector observation requirement."
        )

    ranking["rank"] = ranking["sector_time"].rank(
        method="min",
        ascending=True
    ).astype(int)

    return (
        ranking.reset_index()
        [["rank", "drv", "sector_time", "lap_count"]]
        .sort_values(["rank", "drv"])
        .reset_index(drop=True)
    )


def calculate_sector_consistency(df, sector, min_laps=2):
    """
    Calculate sample standard deviation of sector times.

    Lower standard deviation means more consistent performance.
    """
    if min_laps < 2:
        raise ValueError("min_laps must be at least 2.")

    valid_df = _prepare_sector_data(df, sector)
    sector = str(sector).strip().lower()

    statistics = valid_df.groupby("drv")[sector].agg(
        ["std", "count"]
    )

    consistency = statistics["std"].where(
        statistics["count"] >= min_laps
    )

    return consistency.sort_values(ascending=True)


def calculate_sector_statistics(df, sector):
    """
    Calculate mean, standard deviation, minimum, maximum
    and observation count for each driver.
    """
    valid_df = _prepare_sector_data(df, sector)
    sector = str(sector).strip().lower()

    statistics = (
        valid_df.groupby("drv")[sector]
        .agg(["mean", "std", "min", "max", "count"])
        .rename(columns={
            "mean": "average",
            "std": "consistency",
            "min": "fastest",
            "max": "slowest",
            "count": "observation_count"
        })
    )

    return statistics.sort_values(
        "average",
        ascending=True
    )


# ============================================================
# TEAM LAP-TIME ANALYSIS
# ============================================================

def calculate_team_ranking(df, min_laps=1):
    """
    Rank teams using driver-balanced average lap times.

    Each eligible driver receives equal weight, regardless
    of the number of valid laps recorded.

    The lap-weighted average uses exactly the same eligible
    drivers as the driver-balanced average.
    """
    if min_laps < 1:
        raise ValueError("min_laps must be at least 1.")

    valid_df = _prepare_lap_data(df)

    if "team" not in valid_df.columns:
        raise ValueError("Missing required column: team")

    valid_df = valid_df[
        valid_df["team"].notna()
        & valid_df["team"].astype("string").str.strip().ne("")
    ].copy()

    if valid_df.empty:
        raise ValueError("No valid team lap data available.")

    # Calculate average and lap count for each driver.
    driver_stats = (
        valid_df.groupby(["team", "drv"])["time"]
        .agg(["mean", "count"])
        .reset_index()
    )

    # Apply minimum lap requirement.
    driver_stats = driver_stats[
        driver_stats["count"] >= min_laps
    ].copy()

    if driver_stats.empty:
        raise ValueError(
            "No teams meet the minimum lap requirement."
        )

    # Identify eligible drivers.
    eligible_drivers = driver_stats[["team", "drv"]]

    # Use the same drivers for both metrics.
    eligible_df = valid_df.merge(
        eligible_drivers,
        on=["team", "drv"],
        how="inner"
    )

    # Driver-balanced average.
    team_stats = (
        driver_stats.groupby("team")
        .agg(
            driver_balanced_time=("mean", "mean"),
            driver_count=("drv", "nunique"),
            lap_count=("count", "sum")
        )
    )

    # Lap-weighted average using eligible drivers only.
    lap_weighted = (
        eligible_df.groupby("team")["time"]
        .mean()
        .rename("lap_weighted_time")
    )

    team_stats = team_stats.join(lap_weighted)

    # Rank by driver-balanced average.
    team_stats["rank"] = team_stats[
        "driver_balanced_time"
    ].rank(
        method="min",
        ascending=True
    ).astype(int)

    return (
        team_stats.reset_index()
        [[
            "rank",
            "team",
            "driver_balanced_time",
            "lap_weighted_time",
            "driver_count",
            "lap_count"
        ]]
        .sort_values(["rank", "team"])
        .reset_index(drop=True)
    )


# ============================================================
# TEAM SECTOR ANALYSIS
# ============================================================

def calculate_team_sector_performance(
    df,
    sector,
    min_laps=1
):
    """
    Compare teams using driver-balanced average sector times.

    Each eligible driver receives equal weight.

    The lap-weighted average uses exactly the same eligible
    drivers as the driver-balanced average.
    """
    if min_laps < 1:
        raise ValueError("min_laps must be at least 1.")

    valid_df = _prepare_sector_data(df, sector)
    sector = str(sector).strip().lower()

    if "team" not in valid_df.columns:
        raise ValueError("Missing required column: team")

    valid_df = valid_df[
        valid_df["team"].notna()
        & valid_df["team"].astype("string").str.strip().ne("")
    ].copy()

    if valid_df.empty:
        raise ValueError(
            f"No valid {sector} observations available."
        )

    # Calculate average and count for each driver.
    driver_stats = (
        valid_df.groupby(["team", "drv"])[sector]
        .agg(["mean", "count"])
        .reset_index()
    )

    # Apply minimum observation requirement.
    driver_stats = driver_stats[
        driver_stats["count"] >= min_laps
    ].copy()

    if driver_stats.empty:
        raise ValueError(
            "No teams meet the minimum sector observation requirement."
        )

    # Identify eligible drivers.
    eligible_drivers = driver_stats[["team", "drv"]]

    # Use the same drivers for both metrics.
    eligible_df = valid_df.merge(
        eligible_drivers,
        on=["team", "drv"],
        how="inner"
    )

    # Driver-balanced sector average.
    team_stats = (
        driver_stats.groupby("team")
        .agg(
            average_sector_time=("mean", "mean"),
            driver_count=("drv", "nunique"),
            observation_count=("count", "sum")
        )
    )

    # Lap-weighted sector average using eligible drivers only.
    lap_weighted = (
        eligible_df.groupby("team")[sector]
        .mean()
        .rename("lap_weighted_sector_time")
    )

    team_stats = team_stats.join(lap_weighted)

    # Rank by driver-balanced sector average.
    team_stats["rank"] = team_stats[
        "average_sector_time"
    ].rank(
        method="min",
        ascending=True
    ).astype(int)

    return (
        team_stats.reset_index()
        [[
            "rank",
            "team",
            "average_sector_time",
            "lap_weighted_sector_time",
            "driver_count",
            "observation_count"
        ]]
        .sort_values(["rank", "team"])
        .reset_index(drop=True)
    )
