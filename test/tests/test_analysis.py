
import pandas as pd

from boxbox.data_loader import load_data
from boxbox.analysis import(
    calculate_tyre_degradation, 
    calculate_pit_stop_counts,
    calculate_tyre_strategy
    )

def test_tyre_degradation():
    """
    Test tyre degradation analysis using the real Australian GP dataset.
    """

    # Load the real Australian GP dataset
    df = load_data(
        "data/raw/2026_australian_gp/session_laptimes.json"
    )

    # Convert lap times to numeric and remove missing values
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])

    # Calculate tyre degradation statistics
    results = calculate_tyre_degradation(df)

    # Check that results are not empty
    assert not results.empty

    # Check that every tyre age has at least 8 observations
    assert (results["count"] >= 8).all()

    # Check that all average lap times are below 100 seconds
    assert (results["mean"] < 100).all()

    print("Tyre degradation test passed!")
    print(results.head(10))



def test_pit_stop_counts():
    """
    Test pit-stop counts

    """
    df = load_data(
         "data/raw/2026_australian_gp/session_laptimes.json"
       )
    results = calculate_pit_stop_counts(df)


    # Check that the result contains pit-stop counts


    assert not results.empty
    assert "drv" in results.columns
    assert "pit_stops" in results.columns

    # Check the total number of recorded pit entries

    assert results["pit_stops"].sum() == 33
    print("Pit-stop count test passed!")
    print(results.to_string(index=False))




def test_tyre_strategy():
    """
    Test tyre strategy analysis
    """
    df = load_data(
        "data/raw/2026_australian_gp/session_laptimes.json"
    )

    results = calculate_tyre_strategy(df)

    assert not results.empty

     # Check the expected columns
    assert "drv" in results.columns
    assert "stint" in results.columns
    assert "compound" in results.columns
    assert "first_lap" in results.columns
    assert "last_lap" in results.columns
    assert "recorded_laps" in results.columns


    # Check that the first lap is not after the last lap

    assert (results["first_lap"] <= results["last_lap"]).all()


    # Check that recorded laps are positive


    assert (results["recorded_laps"] > 0).all()

    print("Tyre strategy test passed")
    print(results.head(15).to_string(index=False))

if __name__ == "__main__":
    test_tyre_degradation()
    test_pit_stop_counts()
    test_tyre_strategy()