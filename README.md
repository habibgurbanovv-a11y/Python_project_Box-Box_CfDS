# BOX, BOX — Formula 1 Race Data Analysis

## 1. Project Overview

**BOX, BOX** is a Python data science project developed to analyse Formula 1 lap-by-lap timing data from the 2026 Australian Grand Prix.

The project explores race performance through data loading, preprocessing, analysis and visualization. It provides a Streamlit web application that presents the results through interactive charts and tables.

The main areas of analysis are:

- Driver lap-time performance and rankings
- Team performance comparisons
- Sector performance
- Tyre degradation
- Tyre strategies
- Pit-stop analysis
- Race lap-time evolution

## 2. Dataset

The project uses the 2026 Australian Grand Prix lap-time dataset from:

[TracingInsights — 2026 F1 Data](https://github.com/TracingInsights/2026)

The dataset is stored locally at:

`data/raw/2026_australian_gp/session_laptimes.json`

The original dataset contains 1,008 records and 42 columns.

The data includes information such as:

- Driver identifiers
- Team names
- Lap numbers and lap times
- Sector times
- Tyre compounds and tyre age
- Stint information
- Track status
- Pit-in and pit-out information

## 3. Project Structure

```text
box-box/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── boxbox/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── lap_quality.py
│   ├── analysis.py
│   └── visualization.py
│
├── data/
│   ├── raw/
│   │   ├── 2026_australian_gp/
│   │   │   └── session_laptimes.json
│   │   └── sample_laps.csv
│   │
│   └── processed/
│       ├── driver_average_lap_times.png
│       ├── tyre_degradation_by_compound.png
│       └── tyre_strategy_timeline.png
│
├── test/
│   └── tests/
│       ├── test_analysis.py
│       ├── test_data_loader.py
│       ├── test_data_validation.py
│       ├── test_driver_analysis.py
│       ├── test_lap_quality.py
│       ├── test_preprocessing.py
│       ├── test_sector_analysis.py
│       └── test_team_analysis.py
│
├── run_pitstop_inspection.py
├── run_tyre_analysis.py
└── run_tyre_strategy.py
```

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Streamlit
- Plotly

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/habibgurbanovv-a11y/Python_project_Box-Box_CfDS.git
cd Python_project_Box-Box_CfDS
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

The required library versions are specified in `requirements.txt`.

## 6. Running the Application

Start the Streamlit application from the project root:

```bash
streamlit run app.py
```

The application will be available locally at:

`http://localhost:8501`

## 7. Data Processing and Quality Control

The project uses a modular data-processing pipeline.

The main processing stages are:

1. Loading the JSON dataset.
2. Validating the input data.
3. Normalizing missing values.
4. Converting numerical and Boolean columns.
5. Preserving driver identifiers and track status codes.
6. Filtering laps according to selected quality criteria.

For representative pace analysis, the application excludes first laps, pit-in laps, pit-out laps, non-green track conditions, deleted laps, generated records and invalid lap times according to the configured filtering rules.

The original dataset is not modified during preprocessing.

## 8. Analysis Methodology

### Driver Performance

Driver performance is evaluated using average lap times, fastest individual laps, rankings and consistency statistics.

Lower average lap times indicate faster average pace.

### Team Performance

Team rankings are calculated using driver-balanced average lap times. Each eligible driver receives equal weight.

Lap-weighted averages are also reported for comparison.

The application uses a minimum of 10 valid observations per driver for team comparisons.

### Sector Performance

Sector analysis compares average times and consistency across the three sectors:

- Sector 1
- Sector 2
- Sector 3

### Tyre Degradation

Average lap times are grouped by tyre compound and tyre age.

Groups with fewer than eight observations are excluded from the displayed degradation analysis.

These results represent observed lap-time patterns and are not a pure measurement of physical tyre wear.

### Tyre Strategy

Tyre strategies are summarized by driver and stint, including the compound used and the first and last recorded laps.

### Pit Stops

Pit stops are counted using recorded pit-entry information for each driver.

### Race Evolution

Average lap times are grouped by race lap to visualize changes in race pace throughout the event.

## 9. Testing

The project includes automated tests for:

- Data loading
- Data validation
- Preprocessing
- Driver analysis
- Lap-quality filtering
- Sector analysis
- Team analysis

The latest verified test run completed **90 automated tests successfully**.

To execute the complete test suite:

```bash
python -m unittest discover -s test/tests -v
```

## 10. Limitations

- The current analysis focuses on one race: the 2026 Australian Grand Prix.
- Lap times can be affected by factors such as traffic, fuel load, weather, safety-car periods and race strategy.
- Team comparisons may have limited driver coverage when only one driver meets the minimum observation requirement.
- Tyre degradation results represent observed lap-time patterns and should not be interpreted as a pure measurement of physical tyre wear.
- Recorded pit-entry information is used to count pit stops; the analysis does not independently establish the full duration of each pit stop.

## 11. Author and Academic Context

**Project:** BOX, BOX — Formula 1 Race Data Analysis

**Programme:** Data Science for Economics and Health

**University:** University of Milan

**Academic Year:** 2026/2027
