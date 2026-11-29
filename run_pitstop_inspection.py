
from boxbox.data_loader import load_data


# 1. Load the Australian GP dataset
df = load_data(
    "data/raw/2026_australian_gp/session_laptimes.json"
)


# 2. Select columns relevant to pit-stop analysis
columns = [
    "drv", "lap", "time", "stint",
    "compound", "pin", "pout", "pos"
]


# 3. Display the first 30 records
print("\nFIRST 30 RECORDS")
print(df[columns].head(30).to_string(index=False))


# 4. Inspect the pit-stop-related columns
for column in ["stint", "pin", "pout"]:
    print(f"\n--- {column} ---")
    print("Non-missing values:", df[column].notna().sum())
    print("Unique values:", df[column].dropna().unique()[:20])


# 5. Identify records containing pit-entry or pit-exit timestamps
pit_events = df[
    (df["pin"] != "None") | (df["pout"] != "None")
].copy()


# 6. Select relevant columns and sort by driver and lap
pit_events = pit_events[
    columns
].sort_values(by=["drv", "lap"])


# 7. Display all pit-related records
print("\nALL PIT-RELATED RECORDS")
print(pit_events.to_string(index=False))

print("\nTOTAL PIT-RELATED RECORDS:", len(pit_events))


# 8. Extract records containing pit entries
pit_entries = df[df["pin"] != "None"].copy()


# 9. Count pit stops for each driver
pit_stop_counts = (
    pit_entries.groupby("drv")
    .size()
    .reset_index(name="pit_stops")
    .sort_values(by="pit_stops", ascending=False)
)


# 10. Display pit-stop counts
print("\nPIT STOPS PER DRIVER")
print(pit_stop_counts.to_string(index=False))

print("\nTOTAL RECORDED PIT ENTRIES:", len(pit_entries))


tyre_strategy = (
    df.groupby(["drv","stint","compound"])
    .agg(
        first_lap = ("lap","min"),
        last_lap = ("lap","max"),
        laps_completed = ("lap", "count")

    )
    .reset_index()
    .sort_values(by = ["drv", "stint"])

)

print("n\TYRE STRATEGY BY DRIVER")
print(tyre_strategy.to_string(index = False))