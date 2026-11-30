

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from boxbox.data_loader import load_data
from boxbox.preprocessing import preprocess_race_data
from boxbox.lap_quality import filter_laps

from boxbox.analysis import (
    calculate_fastest_lap,
    calculate_driver_ranking,
    calculate_driver_statistics,
    calculate_team_ranking,
    calculate_team_sector_performance,
    calculate_tyre_degradation,
    calculate_tyre_strategy,
    calculate_pit_stop_counts,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Box, Box | F1 Race Analysis",
    page_icon="🏎️",
    layout="wide",
)

st.title("🏎️ BOX, BOX")
st.subheader("2026 Australian Grand Prix — Race Analysis")

st.markdown(
    """
    Analysis of Formula 1 lap times, driver and team performance,
    tyre strategies and pit stops.
    """
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

DATA_PATH = (
    Path(__file__).parent
    / "data"
    / "raw"
    / "2026_australian_gp"
    / "session_laptimes.json"
)


@st.cache_data
def load_race_data():

    raw_df = load_data(DATA_PATH)

    processed_df = preprocess_race_data(raw_df)

    pace_df, quality_report = filter_laps(
        processed_df,
        exclude_first_lap=True,
    )

    return raw_df, processed_df, pace_df, quality_report


try:
    raw_df, processed_df, pace_df, quality_report = load_race_data()

except Exception as error:
    st.error(f"Unable to load race data: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select analysis",
    [
        "Race Overview",
        "Driver Performance",
        "Team Performance",
        "Tyre Strategy",
        "Pit Stops",
    ],
)

st.sidebar.divider()

st.sidebar.caption("Dataset")
st.sidebar.write("2026 Australian Grand Prix")

st.sidebar.caption("Data source")
st.sidebar.markdown(
    "[TracingInsights 2026](https://github.com/TracingInsights/2026)"
)

st.sidebar.caption("Box, Box — Data Science Project")


# --------------------------------------------------
# RACE OVERVIEW
# --------------------------------------------------

if page == "Race Overview":

    st.header("Race Overview")

    fastest_lap = calculate_fastest_lap(pace_df)

    total_drivers = processed_df["drv"].nunique()

    total_teams = processed_df["team"].nunique()

    summary = quality_report["summary"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Recorded Laps", summary["total_laps"])

    col2.metric("Valid Pace Laps", summary["retained_laps"])

    col3.metric("Drivers", total_drivers)

    col4.metric("Teams", total_teams)

    st.divider()

    st.subheader("Fastest Individual Lap")

    if not fastest_lap.empty:

        st.dataframe(
            fastest_lap,
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Race Lap-Time Evolution")

    race_evolution = (
        pace_df.groupby("lap", as_index=False)["time"]
        .mean()
        .rename(columns={"time": "average_time"})
    )

    fig = px.line(
        race_evolution,
        x="lap",
        y="average_time",
        markers=True,
        title="Average Lap Time Across the Race",
        labels={
            "lap": "Race Lap",
            "average_time": "Average Lap Time (seconds)",
        },
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Lap Quality Report")

    st.write(
        f"Excluded laps: {summary['excluded_laps']}"
    )

    exclusion_data = pd.DataFrame(
        list(summary["excluded_by_reason"].items()),
        columns=["Reason", "Excluded Laps"],
    )

    st.dataframe(
        exclusion_data,
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# DRIVER PERFORMANCE
# --------------------------------------------------

elif page == "Driver Performance":

    st.header("Driver Performance")

    ranking = calculate_driver_ranking(
        pace_df,
        min_laps=10,
    )

    statistics = calculate_driver_statistics(pace_df)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Driver Average Lap-Time Ranking")

        fig = px.bar(
            ranking.sort_values("time"),
            x="time",
            y="drv",
            orientation="h",
            color="time",
            color_continuous_scale="Turbo",
            labels={
                "time": "Average Lap Time (seconds)",
                "drv": "Driver",
            },
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Driver Statistics")

        st.dataframe(
            statistics,
            use_container_width=True,
        )

    st.subheader("Complete Driver Ranking")

    st.dataframe(
        ranking,
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# TEAM PERFORMANCE
# --------------------------------------------------

elif page == "Team Performance":

    st.header("Team Performance")

    team_ranking = calculate_team_ranking(
        pace_df,
        min_laps=10,
    )

    st.subheader("Overall Team Ranking")

    fig = px.bar(
        team_ranking.sort_values("driver_balanced_time"),
        x="driver_balanced_time",
        y="team",
        orientation="h",
        color="driver_balanced_time",
        color_continuous_scale="Turbo",
        labels={
            "driver_balanced_time": "Average Lap Time (seconds)",
            "team": "Team",
        },
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        team_ranking,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader("Team Sector Performance")

    sector = st.selectbox(
        "Select sector",
        ["s1", "s2", "s3"],
        format_func=lambda value: value.upper(),
    )

    sector_results = calculate_team_sector_performance(
        pace_df,
        sector,
        min_laps=10,
    )

    st.dataframe(
        sector_results,
        use_container_width=True,
        hide_index=True,
    )

    fig = px.bar(
        sector_results.sort_values("average_sector_time"),
        x="average_sector_time",
        y="team",
        orientation="h",
        color="average_sector_time",
        color_continuous_scale="Turbo",
        labels={
            "average_sector_time": "Average Sector Time (seconds)",
            "team": "Team",
        },
        title=f"Team {sector.upper()} Performance",
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# TYRE STRATEGY
# --------------------------------------------------

elif page == "Tyre Strategy":

    st.header("Tyre Strategy")

    st.subheader("Tyre Degradation")

    degradation = calculate_tyre_degradation(
        pace_df,
    )

    if not degradation.empty:

        fig = px.line(
            degradation,
            x="life",
            y="mean",
            color="compound",
            markers=True,
            hover_data=["count"],
            labels={
                "life": "Tyre Age (laps)",
                "mean": "Average Lap Time (seconds)",
                "compound": "Tyre Compound",
                "count": "Recorded Laps",
            },
            title="Tyre Degradation by Compound",
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            degradation,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.warning("No sufficient tyre degradation data available.")

    st.divider()

    st.subheader("Tyre Strategy by Driver")

    strategy = calculate_tyre_strategy(processed_df)

    strategy["stint_length"] = (
        strategy["last_lap"] - strategy["first_lap"] + 1
    )

    fig = px.bar(
        strategy,
        x="stint_length",
        y="drv",
        base="first_lap",
        color="compound",
        hover_data=[
            "stint",
            "first_lap",
            "last_lap",
            "recorded_laps",
        ],
        orientation="h",
        title="Tyre Strategy Timeline",
        labels={
            "drv": "Driver",
            "stint_length": "Race Lap",
            "compound": "Tyre Compound",
        },
        color_discrete_map={
            "SOFT": "#E53935",
            "MEDIUM": "#FBC02D",
            "HARD": "#E0E0E0",
        },
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        strategy,
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# PIT STOPS
# --------------------------------------------------

elif page == "Pit Stops":

    st.header("Pit-Stop Analysis")

    # Use the original data because the existing
    # pit-stop function expects source missing markers.

    pit_stops = calculate_pit_stop_counts(raw_df)

    st.subheader("Pit Stops per Driver")

    fig = px.bar(
        pit_stops,
        x="drv",
        y="pit_stops",
        color="pit_stops",
        color_continuous_scale="Turbo",
        text="pit_stops",
        labels={
            "drv": "Driver",
            "pit_stops": "Number of Pit Stops",
        },
        title="Recorded Pit Stops by Driver",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        pit_stops,
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Box, Box | Data Science for Economics and Health | "
    "University of Milan | 2026"
)
