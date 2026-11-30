
import unittest
import pandas as pd

from boxbox.lap_quality import filter_laps


class TestLapQuality(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "drv": [
                "VER", "HAM", "LEC", "NOR",
                "RUS", "SAI", "ALO", "PER"
            ],
            "team": [
                "Red Bull", "Mercedes", "Ferrari", "McLaren",
                "Mercedes", "Ferrari", "Aston Martin", "McLaren"
            ],
            "lap": [1, 2, 3, 4, 5, 6, 7, 8],
            "time": [90.0, 100.0, 101.0, 102.0,
                     103.0, 104.0, 105.0, None],
            "compound": [
                "SOFT", "MEDIUM", "HARD", "HARD",
                "SOFT", "MEDIUM", "HARD", "SOFT"
            ],
            "stint": [1, 1, 1, 1, 1, 1, 1, 1],
            "pin": [None, 10.0, None, None, None, None, None, None],
            "pout": [None, None, 20.0, None, None, None, None, None],
            "status": ["1", "1", "1", "6", "1", "1", "1", "1"],
            "del": [False, False, False, False, True, False, False, False],
            "ff1G": [False, False, False, False, False, True, False, False],
            "iacc": [True, False, True, True, True, True, False, True],
        })

    def test_default_filtering(self):
        filtered, report = filter_laps(self.df)

        # Only clean laps with valid timing remain.
        # iacc=False is retained by default.
        self.assertEqual(filtered["drv"].tolist(), ["VER", "ALO"])

        self.assertEqual(report["summary"]["total_laps"], 8)
        self.assertEqual(report["summary"]["retained_laps"], 2)
        self.assertEqual(report["summary"]["excluded_laps"], 6)

    def test_pit_in_laps_are_excluded(self):
        filtered, report = filter_laps(self.df)

        self.assertNotIn("HAM", filtered["drv"].tolist())
        self.assertEqual(
            report["summary"]["excluded_by_reason"]["pit_in_lap"],
            1
        )

    def test_pit_out_laps_are_excluded(self):
        filtered, report = filter_laps(self.df)

        self.assertNotIn("LEC", filtered["drv"].tolist())
        self.assertEqual(
            report["summary"]["excluded_by_reason"]["pit_out_lap"],
            1
        )

    def test_non_green_laps_are_excluded(self):
        filtered, report = filter_laps(self.df)

        self.assertNotIn("NOR", filtered["drv"].tolist())
        self.assertEqual(
            report["summary"]["excluded_by_reason"][
                "non_green_track_status"
            ],
            1
        )

    def test_steward_deleted_laps_are_excluded(self):
        filtered, report = filter_laps(self.df)

        self.assertNotIn("RUS", filtered["drv"].tolist())
        self.assertEqual(
            report["summary"]["excluded_by_reason"]["steward_deleted"],
            1
        )

    def test_generated_records_are_excluded(self):
        filtered, report = filter_laps(self.df)

        self.assertNotIn("SAI", filtered["drv"].tolist())
        self.assertEqual(
            report["summary"]["excluded_by_reason"]["generated_record"],
            1
        )

    def test_inaccurate_sync_is_optional(self):
        filtered, _ = filter_laps(self.df)

        # ALO has iacc=False but remains included by default.
        self.assertIn("ALO", filtered["drv"].tolist())

        strict_filtered, strict_report = filter_laps(
            self.df,
            exclude_inaccurate_sync=True
        )

        self.assertNotIn("ALO", strict_filtered["drv"].tolist())
        self.assertEqual(
            strict_report["summary"]["excluded_by_reason"][
                "inaccurate_timing_sync"
            ],
            2
        )

    def test_invalid_times_are_excluded(self):
        filtered, report = filter_laps(self.df)

        self.assertNotIn("PER", filtered["drv"].tolist())
        self.assertEqual(
            report["summary"]["excluded_by_reason"][
                "missing_or_invalid_time"
            ],
            1
        )

    def test_missing_track_status_is_reported(self):
        df = self.df.copy()
        df.loc[0, "status"] = None

        filtered, report = filter_laps(df)

        self.assertNotIn("VER", filtered["drv"].tolist())
        self.assertEqual(
            report["summary"]["excluded_by_reason"][
                "missing_track_status"
            ],
            1
        )

    def test_filtering_can_be_configured(self):
        filtered, report = filter_laps(
            self.df,
            exclude_pit_in=False,
            exclude_pit_out=False,
            exclude_non_green=False,
            exclude_deleted=False,
            exclude_generated=False,
            require_valid_time=False,
        )

        self.assertEqual(len(filtered), 8)
        self.assertEqual(report["summary"]["excluded_laps"], 0)

    def test_report_contains_exclusion_reasons(self):
        _, report = filter_laps(self.df)

        details = report["details"]

        self.assertIn("included", details.columns)
        self.assertIn("exclusion_reasons", details.columns)

        ham = details[details["drv"] == "HAM"].iloc[0]

        self.assertFalse(ham["included"])
        self.assertIn("pit_in_lap", ham["exclusion_reasons"])

    def test_original_dataframe_is_not_modified(self):
        original = self.df.copy(deep=True)

        filter_laps(self.df)

        pd.testing.assert_frame_equal(self.df, original)

    def test_first_lap_is_retained_by_default(self):
        filtered, _ = filter_laps(self.df)

        self.assertIn("VER", filtered["drv"].tolist())

    def test_first_lap_can_be_excluded(self):
        filtered, report = filter_laps(
            self.df,
            exclude_first_lap=True
        )

        self.assertNotIn("VER", filtered["drv"].tolist())

        self.assertEqual(
            report["summary"]["excluded_by_reason"]["first_lap"],
            1
        )
if __name__ == "__main__":
    unittest.main()
