
from boxbox.data_loader import load_data
from boxbox.analysis import calculate_tyre_strategy
from boxbox.visualization import plot_tyre_strategy


# Load the Australian GP dataset
df = load_data(
    "data/raw/2026_australian_gp/session_laptimes.json"
)

# Calculate tyre strategy
tyre_strategy = calculate_tyre_strategy(df)

# Generate the tyre strategy chart
plot_tyre_strategy(
    tyre_strategy,
    "data/processed/tyre_strategy_timeline.png"
)

print("Tyre strategy visualization completed!")
print(tyre_strategy.head(15).to_string(index=False))
