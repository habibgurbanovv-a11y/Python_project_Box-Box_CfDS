
import unittest
import pandas as pd

from boxbox.preprocessing import (
    normalize_missing_values,
    convert_numeric_columns,
    convert_boolean_columns,
    preprocess_race_data,
)


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "drv": ["VER", "HAM", "LEC"],
            "team": ["Red Bull", "Mercedes", "Ferrari"],
            "lap": [1, 2, 3],
            "time": ["91.2", "None", "90.8"],
            "compound": ["SOFT", "MEDIUM", "HARD"],
            "stint": [1, 1, 1],
            "pos": ["1", "None", "3"],
            "pin": ["None", "4822.785", "None"],
            "pb": ["True", "False", "None"],
            "ms1": ["000100111", "111100110", "001311011"],
            "delR": ["None", "TRACK LIMITS", "None"],
        })

    def test_normalize_missing_values(self):
        result = normalize_missing_values(self.df)

        self.assertTrue(pd.isna(result.loc[1, "time"]))
        self.assertTrue(pd.isna(result.loc[0, "pin"]))
        self.assertEqual(self.df.loc[1, "time"], "None")

    def test_numeric_conversion(self):
        normalized = normalize_missing_values(self.df)
        result = convert_numeric_columns(normalized)

        self.assertEqual(result["time"].dtype, "float64")
        self.assertEqual(result.loc[0, "time"], 91.2)
        self.assertTrue(pd.isna(result.loc[1, "time"]))

    def test_integer_conversion(self):
        normalized = normalize_missing_values(self.df)
        result = convert_numeric_columns(normalized)

        self.assertEqual(str(result["lap"].dtype), "Int64")
        self.assertEqual(result.loc[0, "lap"], 1)
        self.assertTrue(pd.isna(result.loc[1, "pos"]))

    def test_invalid_numeric_value(self):
        df = self.df.copy()
        df["time"] = df["time"].astype("object")
        df.loc[0, "time"] = "invalid"

        normalized = normalize_missing_values(df)

        with self.assertRaisesRegex(ValueError, "Invalid numeric values"):
            convert_numeric_columns(normalized)

    def test_boolean_conversion(self):
        normalized = normalize_missing_values(self.df)
        result = convert_boolean_columns(normalized)

        self.assertEqual(str(result["pb"].dtype), "boolean")
        self.assertTrue(result.loc[0, "pb"])
        self.assertFalse(result.loc[1, "pb"])
        self.assertTrue(pd.isna(result.loc[2, "pb"]))

    def test_invalid_boolean_value(self):
        df = self.df.copy()
        df["pb"] = df["pb"].astype("object")
        df.loc[0, "pb"] = "unknown"

        with self.assertRaisesRegex(ValueError, "Unexpected boolean value"):
            convert_boolean_columns(df)

    def test_encoded_columns_remain_strings(self):
        result = preprocess_race_data(self.df)

        self.assertEqual(result.loc[0, "ms1"], "000100111")
        self.assertEqual(result.loc[1, "delR"], "TRACK LIMITS")

    def test_preprocessing_preserves_row_count(self):
        result = preprocess_race_data(self.df)

        self.assertEqual(len(result), len(self.df))

    def test_preprocessing_does_not_modify_original(self):
        original = self.df.copy(deep=True)

        preprocess_race_data(self.df)

        pd.testing.assert_frame_equal(self.df, original)


if __name__ == "__main__":
    unittest.main()
