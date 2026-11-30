
import unittest
import pandas as pd

from boxbox.analysis import (
    calculate_average_lap_time,
    calculate_fastest_driver,
    calculate_fastest_lap,
    calculate_driver_ranking,
    calculate_driver_consistency,
    calculate_driver_statistics,
)


class TestDriverAnalysis(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "drv": [
                "VER", "VER", "VER",
                "HAM", "HAM", "HAM",
                "LEC", "LEC",
            ],
            "team": [
                "Red Bull", "Red Bull", "Red Bull",
                "Mercedes", "Mercedes", "Mercedes",
                "Ferrari", "Ferrari",
            ],
            "lap": [1, 2, 3, 1, 2, 3, 1, 2],
            "time": [
                90.0, 91.0, 92.0,
                89.0, 90.0, 91.0,
                88.0, 93.0,
            ],
            "compound": [
                "SOFT", "SOFT", "HARD",
                "MEDIUM", "MEDIUM", "HARD",
                "SOFT", "SOFT",
            ],
            "stint": [1, 1, 2, 1, 1, 2, 1, 1],
        })

    def test_average_lap_time(self):
        result = calculate_average_lap_time(self.df)

        self.assertAlmostEqual(result["VER"], 91.0)
        self.assertAlmostEqual(result["HAM"], 90.0)
        self.assertAlmostEqual(result["LEC"], 90.5)

    def test_fastest_driver_is_best_average_pace(self):
        self.assertEqual(
            calculate_fastest_driver(self.df), "HAM"
        )

    def test_fastest_individual_lap(self):
        result = calculate_fastest_lap(self.df)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["drv"], "LEC")
        self.assertEqual(result.iloc[0]["time"], 88.0)

    def test_ranking(self):
        result = calculate_driver_ranking(self.df)

        self.assertEqual(result.iloc[0]["drv"], "HAM")
        self.assertEqual(result.iloc[1]["drv"], "LEC")
        self.assertEqual(result.iloc[2]["drv"], "VER")

    def test_ranking_with_minimum_laps(self):
        result = calculate_driver_ranking(
            self.df, min_laps=3
        )

        self.assertEqual(result["drv"].tolist(), ["HAM", "VER"])

    def test_tied_driver_ranking(self):
        df = pd.DataFrame({
            "drv": ["VER", "VER", "HAM", "HAM"],
            "time": [90.0, 92.0, 89.0, 93.0],
        })

        result = calculate_driver_ranking(df)

        self.assertEqual(result["rank"].tolist(), [1, 1])

    def test_driver_consistency(self):
        result = calculate_driver_consistency(self.df)

        self.assertAlmostEqual(result["VER"], 1.0)
        self.assertAlmostEqual(result["HAM"], 1.0)

    def test_driver_statistics(self):
        result = calculate_driver_statistics(self.df)

        self.assertEqual(result.loc["VER", "lap_count"], 3)
        self.assertAlmostEqual(result.loc["VER", "mean"], 91.0)
        self.assertAlmostEqual(result.loc["VER", "min"], 90.0)
        self.assertAlmostEqual(result.loc["VER", "max"], 92.0)

    def test_missing_lap_times_are_excluded(self):
        df = self.df.copy()
        df["time"] = df["time"].astype("object")
        df.loc[0, "time"] = "None"

        result = calculate_driver_statistics(df)

        self.assertEqual(result.loc["VER", "lap_count"], 2)

    def test_invalid_lap_times_raise_error(self):
        df = self.df.copy()
        df["time"] = df["time"].astype("object")
        df.loc[0, "time"] = "invalid"

        with self.assertRaisesRegex(ValueError, "Invalid lap-time"):
            calculate_average_lap_time(df)

    def test_non_positive_lap_times_are_excluded(self):
        df = self.df.copy()
        df.loc[0, "time"] = 0

        result = calculate_driver_statistics(df)

        self.assertEqual(result.loc["VER", "lap_count"], 2)

    def test_no_valid_lap_times(self):
        df = pd.DataFrame({
            "drv": ["VER", "HAM"],
            "time": [None, None],
        })

        with self.assertRaisesRegex(ValueError, "No valid lap"):
            calculate_fastest_lap(df)


if __name__ == "__main__":
    unittest.main()
