
import unittest
import pandas as pd

from boxbox.data_validation import (
    validate_race_data,
    generate_data_quality_report,
)


class TestRaceDataValidation(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "drv": ["VER", "HAM", "LEC"],
            "team": ["Red Bull", "Mercedes", "Ferrari"],
            "lap": [1, 2, 3],
            "time": [91.2, 92.1, 90.8],
            "compound": ["SOFT", "MEDIUM", "HARD"],
            "stint": [1, 1, 1],
        })

    def test_valid_dataset(self):
        self.assertTrue(validate_race_data(self.df))

    def test_missing_required_column(self):
        df = self.df.drop(columns=["team"])

        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            validate_race_data(df)

    def test_empty_dataset(self):
        df = self.df.iloc[0:0]

        with self.assertRaisesRegex(ValueError, "empty"):
            validate_race_data(df)

    def test_invalid_input_type(self):
        with self.assertRaises(TypeError):
            validate_race_data([1, 2, 3])

    def test_invalid_lap_number(self):
        df = self.df.copy()
        df.loc[0, "lap"] = 0

        with self.assertRaisesRegex(ValueError, "Lap numbers"):
            validate_race_data(df)

    def test_non_numeric_lap_number(self):
        df = self.df.copy()
        df["lap"] = df["lap"].astype("object")
        df.loc[0, "lap"] = "invalid"    
        with self.assertRaisesRegex(ValueError, "Lap numbers"):
            validate_race_data(df)

    def test_missing_driver_identifier(self):
        df = self.df.copy()
        df.loc[0, "drv"] = None

        with self.assertRaisesRegex(ValueError, "driver identifiers"):
            validate_race_data(df)

    def test_quality_report_detects_string_missing_values(self):
        df = self.df.copy()
        df = self.df.copy()
        df["time"] = df["time"].astype("object")
        df.loc[0, "time"] = "None"
        df.loc[1, "time"] = None
        report = generate_data_quality_report(df)
        time_report = report["columns"].set_index("column").loc["time"]

        self.assertEqual(time_report["missing_values"], 2)
        self.assertEqual(time_report["string_missing_markers"], 1)

    def test_quality_report_detects_duplicate_laps(self):
        df = pd.concat([self.df, self.df.iloc[[0]]], ignore_index=True)

        report = generate_data_quality_report(df)

        self.assertEqual(
            report["overview"]["duplicate_driver_lap_rows"], 1
        )

    def test_quality_report_does_not_modify_original_data(self):
        original = self.df.copy(deep=True)

        generate_data_quality_report(self.df)

        pd.testing.assert_frame_equal(self.df, original)


if __name__ == "__main__":
    unittest.main()
