
import unittest
import pandas as pd

from boxbox.analysis import (
    calculate_team_ranking,
    calculate_team_sector_performance,
)


class TestTeamAnalysis(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "drv": [
                "A", "A", "A",
                "B", "B",
                "C", "C",
                "D"
            ],
            "team": [
                "Team Alpha", "Team Alpha", "Team Alpha",
                "Team Alpha", "Team Alpha",
                "Team Beta", "Team Beta",
                "Team Gamma"
            ],
            "lap": [1, 2, 3, 1, 2, 1, 2, 1],

            "time": [
                80.0, 80.0, 80.0,
                100.0, 100.0,
                92.0, 92.0,
                70.0
            ],

            "s1": [
                30.0, 30.0, 30.0,
                40.0, 40.0,
                36.0, 36.0,
                25.0
            ],

            "s2": [
                18.0, 18.0, 18.0,
                20.0, 20.0,
                19.0, 19.0,
                17.0
            ],

            "s3": [
                32.0, 32.0, 32.0,
                40.0, 40.0,
                37.0, 37.0,
                30.0
            ]
        })

    # ========================================================
    # TEAM LAP-TIME TESTS
    # ========================================================

    def test_team_ranking(self):
        result = calculate_team_ranking(
            self.df,
            min_laps=2
        )

        self.assertEqual(
            result.iloc[0]["team"],
            "Team Alpha"
        )

        self.assertEqual(
            result.iloc[1]["team"],
            "Team Beta"
        )

    def test_driver_balanced_average(self):
        result = calculate_team_ranking(
            self.df,
            min_laps=2
        )

        alpha = result[
            result["team"] == "Team Alpha"
        ].iloc[0]

        # Driver A average = 80
        # Driver B average = 100
        # Driver-balanced average = 90
        self.assertAlmostEqual(
            alpha["driver_balanced_time"],
            90.0
        )

    def test_lap_weighted_average(self):
        result = calculate_team_ranking(
            self.df,
            min_laps=2
        )

        alpha = result[
            result["team"] == "Team Alpha"
        ].iloc[0]

        # (80 + 80 + 80 + 100 + 100) / 5 = 88
        self.assertAlmostEqual(
            alpha["lap_weighted_time"],
            88.0
        )

    def test_same_eligible_drivers_are_used(self):
        result = calculate_team_ranking(
            self.df,
            min_laps=2
        )

        # Team Gamma has only one lap and must be excluded.
        self.assertNotIn(
            "Team Gamma",
            result["team"].tolist()
        )

        alpha = result[
            result["team"] == "Team Alpha"
        ].iloc[0]

        self.assertEqual(alpha["driver_count"], 2)
        self.assertEqual(alpha["lap_count"], 5)

    def test_team_ranking_with_minimum_laps(self):
        result = calculate_team_ranking(
            self.df,
            min_laps=3
        )

        # Only driver A meets the requirement for Team Alpha.
        self.assertIn("Team Alpha", result["team"].tolist())
        self.assertNotIn("Team Beta", result["team"].tolist())
        self.assertNotIn("Team Gamma", result["team"].tolist())

    def test_invalid_minimum_laps(self):
        with self.assertRaises(ValueError):
            calculate_team_ranking(
                self.df,
                min_laps=0
            )

    def test_missing_team_column(self):
        incomplete_df = self.df.drop(
            columns=["team"]
        )

        with self.assertRaises(ValueError):
            calculate_team_ranking(incomplete_df)

    def test_no_eligible_teams(self):
        with self.assertRaises(ValueError):
            calculate_team_ranking(
                self.df,
                min_laps=100
            )

    def test_missing_team_values_are_excluded(self):
        test_df = self.df.copy()
        test_df.loc[0, "team"] = None

        result = calculate_team_ranking(
            test_df,
            min_laps=2
        )

        self.assertNotIn(
            None,
            result["team"].tolist()
        )

    # ========================================================
    # TEAM SECTOR TESTS
    # ========================================================

    def test_team_sector_ranking(self):
        result = calculate_team_sector_performance(
            self.df,
            "s1",
            min_laps=2
        )

        self.assertEqual(
            result.iloc[0]["team"],
            "Team Alpha"
        )

        self.assertEqual(
            result.iloc[1]["team"],
            "Team Beta"
        )

    def test_team_sector_balanced_average(self):
        result = calculate_team_sector_performance(
            self.df,
            "s1",
            min_laps=2
        )

        alpha = result[
            result["team"] == "Team Alpha"
        ].iloc[0]

        # (30 + 40) / 2 = 35
        self.assertAlmostEqual(
            alpha["average_sector_time"],
            35.0
        )

    def test_team_sector_lap_weighted_average(self):
        result = calculate_team_sector_performance(
            self.df,
            "s1",
            min_laps=2
        )

        alpha = result[
            result["team"] == "Team Alpha"
        ].iloc[0]

        # (30 + 30 + 30 + 40 + 40) / 5 = 34
        self.assertAlmostEqual(
            alpha["lap_weighted_sector_time"],
            34.0
        )

    def test_sector_uses_same_eligible_drivers(self):
        result = calculate_team_sector_performance(
            self.df,
            "s1",
            min_laps=2
        )

        self.assertNotIn(
            "Team Gamma",
            result["team"].tolist()
        )

        alpha = result[
            result["team"] == "Team Alpha"
        ].iloc[0]

        self.assertEqual(alpha["driver_count"], 2)
        self.assertEqual(alpha["observation_count"], 5)

    def test_invalid_sector_name(self):
        with self.assertRaises(ValueError):
            calculate_team_sector_performance(
                self.df,
                "s4"
            )

    def test_missing_sector_column(self):
        incomplete_df = self.df.drop(
            columns=["s2"]
        )

        with self.assertRaises(ValueError):
            calculate_team_sector_performance(
                incomplete_df,
                "s2"
            )

    def test_missing_team_column_for_sector(self):
        incomplete_df = self.df.drop(
            columns=["team"]
        )

        with self.assertRaises(ValueError):
            calculate_team_sector_performance(
                incomplete_df,
                "s1"
            )

    def test_invalid_sector_values_raise_error(self):
        invalid_df = self.df.copy()
        invalid_df["s1"] = invalid_df["s1"].astype(object)
        invalid_df.loc[0, "s1"] = "invalid"

        with self.assertRaises(ValueError):
            calculate_team_sector_performance(
                invalid_df,
                "s1"
            )

    def test_invalid_minimum_sector_observations(self):
        with self.assertRaises(ValueError):
            calculate_team_sector_performance(
                self.df,
                "s1",
                min_laps=0
            )

    def test_no_eligible_sector_drivers(self):
        with self.assertRaises(ValueError):
            calculate_team_sector_performance(
                self.df,
                "s1",
                min_laps=100
            )

    def test_original_dataframe_is_not_modified(self):
        original = self.df.copy(deep=True)

        calculate_team_ranking(
            self.df,
            min_laps=2
        )

        calculate_team_sector_performance(
            self.df,
            "s1",
            min_laps=2
        )

        pd.testing.assert_frame_equal(
            self.df,
            original
        )


if __name__ == "__main__":
    unittest.main()
