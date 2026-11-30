
import numpy as np
import pandas as pd


def _prepare_lap_data(df):
    """
    Return a copy containing valid driver identifiers and lap times.

    Missing timing markers are excluded. Invalid non-missing time
    values raise an error instead of being silently discarded.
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

    Returns a DataFrame containing the available driver, team,
    lap, time, compound and stint information.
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
        .sort_values(["drv", "lap"] if "lap" in result_columns
                     else ["drv"])
        .reset_index(drop=True)
    )


def calculate_driver_ranking(df, min_laps=1):
    """
    Rank drivers by average valid lap time.

    Lower average lap time receives a better rank.
    Tied averages receive the same rank using the 'min' method.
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

    ranking = ranking[ranking["lap_count"] >= min_laps].copy()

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
    Drivers with fewer than min_laps observations receive NaN.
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
    Calculate average, sample standard deviation, minimum,
    maximum and number of valid laps for each driver.
    """
    valid_df = _prepare_lap_data(df)

    statistics = (
        valid_df.groupby("drv")["time"]
        .agg(["mean", "std", "min", "max", "count"])
        .rename(columns={"count": "lap_count"})
    )

    return statistics.sort_values("mean", ascending=True)


def calculate_tyre_degradation(df,max_lap_time = 100, min_observations = 8):
 # Exclude laps of 100 seconds or more to reduce the influence of unusually slow laps
    
    tyre_df = df[df["time"] < max_lap_time].copy()

    tyre_analysis = (
        tyre_df.groupby(["compound", "life"])["time"].agg(["mean", "count"]).reset_index()
    )
        # Keep only tyre ages with at least 8 observations to reduces the influence of very few laps.
    reliable_tyre_ages = tyre_analysis[
        tyre_analysis["count"] >= min_observations
    ].copy()

    return reliable_tyre_ages



def calculate_pit_stop_counts(df):
    """
    Count recorded pit entries for each driver
    """

    pit_entries = df[df["pin"] != "None"]

    pit_stop_counts = (
        pit_entries.groupby("drv")
        .size()
        .reset_index(name = "pit_stops")
        .sort_values(by ="pit_stops", ascending= False)
    )
    return pit_stop_counts

def calculate_tyre_strategy(df):
    """
    Summarize tyre strategy by driver and stint

    """
    tyre_strategy = (
        df.groupby(["drv","stint","compound"])
        .agg(
            first_lap = ("lap", "min"),
            last_lap = ("lap", "max"),
            recorded_laps = ("lap","count")

        )
        .reset_index()
        .sort_values(by=["drv","stint"])


 
   )
    return tyre_strategy