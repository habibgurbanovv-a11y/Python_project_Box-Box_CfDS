
import unittest
import pandas as pd

from boxbox.analysis import (
    calculate_average_sector_time,
    calculate_fastest_sector,
    calculate_sector_ranking,
    calculate_sector_consistency,
    calculate_sector_statistics,
)


class TestSectorAnalysis(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "drv": ["A", "A", "B", "B", "C", "C", "D", "D"],
            "team": ["Team A", "Team A", "Team B", "Team B",
                     "Team C", "Team C", "Team D", "Team D"],
            "lap": [1, 2, 1, 2, 1, 2, 1, 2],
            "compound": ["SOFT"] * 8,
            "stint": [1] * 8,
            "s1": [30.0, 31.0, 32.0, 33.0, None, "None", 0, -1],
            "s2": [18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
            "s3": [36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0, 43.0],
        })

    def test_average_sector_time(self):
        result = calculate_average_sector_time(self.df, "s1")

        self.assertAlmostEqual(result["A"], 30.5)
        self.assertAlmostEqual(result["B"], 32.5)
        self.assertEqual(len(result), 2)

    def test_sector_ranking(self):
        result = calculate_sector_ranking(
            self.df, "s1", min_laps=2
        )

        self.assertEqual(result.iloc[0]["drv"], "A")
        self.assertEqual(result.iloc[1]["drv"], "B")
        self.assertEqual(result.iloc[0]["rank"], 1)

    def test_fastest_sector(self):
        result = calculate_fastest_sector(self.df, "s1")

        self.assertEqual(result.iloc[0]["drv"], "A")
        self.assertEqual(result.iloc[0]["s1"], 30.0)

    def test_sector_statistics(self):
        result = calculate_sector_statistics(self.df, "s1")

        self.assertAlmostEqual(result.loc["A", "average"], 30.5)
        self.assertEqual(result.loc["A", "observation_count"], 2)
        self.assertEqual(result.loc["A", "fastest"], 30.0)
        self.assertEqual(result.loc["A", "slowest"], 31.0)

    def test_sector_consistency(self):
        result = calculate_sector_consistency(
            self.df, "s1", min_laps=2
        )

        self.assertAlmostEqual(result.loc["A"], 0.70710678)
        self.assertAlmostEqual(result.loc["B"], 0.70710678)

    def test_missing_values_are_excluded(self):
        result = calculate_sector_ranking(
            self.df, "s1", min_laps=1
        )

        self.assertNotIn("C", result["drv"].tolist())

    def test_invalid_non_numeric_values_raise_error(self):
        invalid_df = self.df.copy()
        invalid_df.loc[0, "s1"] = "invalid"

        with self.assertRaises(ValueError):
            calculate_average_sector_time(invalid_df, "s1")

    def test_non_positive_times_are_excluded(self):
        result = calculate_average_sector_time(self.df, "s1")

        self.assertNotIn("D", result.index)

    def test_invalid_sector_name_raises_error(self):
        with self.assertRaises(ValueError):
            calculate_average_sector_time(self.df, "s4")

    def test_missing_sector_column_raises_error(self):
        incomplete_df = self.df.drop(columns=["s2"])

        with self.assertRaises(ValueError):
            calculate_average_sector_time(incomplete_df, "s2")

    def test_non_dataframe_input_raises_error(self):
        with self.assertRaises(TypeError):
            calculate_average_sector_time([], "s1")

    def test_minimum_observation_requirement(self):
        with self.assertRaises(ValueError):
            calculate_sector_ranking(
                self.df, "s1", min_laps=100
            )

    def test_no_valid_fastest_sector_raises_error(self):
        empty_df = self.df.copy()
        empty_df["s1"] = None

        with self.assertRaises(ValueError):
            calculate_fastest_sector(empty_df, "s1")

    def test_original_dataframe_is_not_modified(self):
        original = self.df.copy(deep=True)

        calculate_sector_ranking(self.df, "s1")

        pd.testing.assert_frame_equal(self.df, original)


if __name__ == "__main__":
    unittest.main()
