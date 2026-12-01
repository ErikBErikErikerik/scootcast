"""Tests for model/train.py. Run them with: python3 -m unittest discover tests

They need no network and no real data: only tiny hand-made tables.

AI citation: this file was generated with Claude Code (model Claude Sonnet 5.5,
Anthropic) on 2026-12-01 and reviewed by Moritz.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))

import train
from build_dataset import BASELINES, SPLIT_DATE, TARGETS, split_by_day


class LeakTests(unittest.TestCase):
    def test_no_forbidden_column_is_a_feature(self):
        # Baselines are learned from the training rows, targets are the answer
        # itself, and time/cell_id/vehicle are identifiers.
        forbidden = set(BASELINES) | set(TARGETS) | {"time", "cell_id", "vehicle"}
        self.assertEqual(set(train.FEATURES) & forbidden, set())

    def test_weather_columns_are_features(self):
        # Otherwise the ablation would remove nothing.
        self.assertTrue(set(train.WEATHER) <= set(train.FEATURES))


class SplitTests(unittest.TestCase):
    def test_split_is_by_day_at_split_date(self):
        times = pd.to_datetime(
            ["2026-11-20 23:50", "2026-11-21 00:00", "2026-11-22 12:00"]
        ).tz_localize("Europe/Zurich")
        df = pd.DataFrame({"time": times, "x": [1, 2, 3]})
        train_df, test_df = split_by_day(df)
        self.assertEqual(len(train_df), 1)
        self.assertEqual(len(test_df), 2)
        self.assertTrue((train_df["time"].dt.date < SPLIT_DATE).all())
        self.assertTrue((test_df["time"].dt.date >= SPLIT_DATE).all())


class ScoreTests(unittest.TestCase):
    def test_brier_and_false_alarm_for_a_small_example(self):
        y = np.array([1, 0])
        p = np.array([0.8, 0.2])
        result = train.score(y, p, constant=0.5, brier_evening=0.25)
        self.assertAlmostEqual(result["brier"], 0.04)
        self.assertEqual(result["false_alarm"], 0.0)
        # 1 - 0.04 / 0.25 (the constant 0.5 gives Brier 0.25 here)
        self.assertAlmostEqual(result["bss_constant"], 0.84)
        self.assertAlmostEqual(result["bss_evening"], 0.84)
        self.assertAlmostEqual(result["mean_pred"], 0.5)
        self.assertAlmostEqual(result["actual"], 0.5)

    def test_false_alarm_counts_confident_misses(self):
        y = np.array([0, 1])
        p = np.array([0.9, 0.9])
        result = train.score(y, p, constant=0.5, brier_evening=0.25)
        self.assertAlmostEqual(result["false_alarm"], 0.5)


class ComparisonTests(unittest.TestCase):
    def make_rows(self):
        """Four rows: workday commute, workday noon, weekend, workday with a gap."""
        return pd.DataFrame(
            {
                "is_weekend": [0, 0, 1, 0],
                "hour": [7, 12, 9, 8],
                "available": [1, 0, 1, 1],
                "baseline_week": [1.0, 0.0, 1.0, np.nan],
                "rate_cell": [0.5, 0.5, 0.5, 0.5],
                "baseline_evening": [0.6, 0.4, 0.6, 0.6],
            }
        )

    def test_comparison_rows_drops_rows_with_a_missing_baseline(self):
        rows = train.comparison_rows(self.make_rows())
        self.assertEqual(len(rows), 3)

    def test_evaluate_returns_the_three_segments(self):
        rows = train.comparison_rows(self.make_rows())
        train_df = pd.DataFrame({"is_weekend": [0, 0, 1, 1], "available": [1, 0, 1, 1]})
        result = train.evaluate("demo", np.full(len(rows), 0.5), rows, train_df)
        by_segment = {r["segment"]: r for r in result}
        self.assertEqual(set(by_segment), {"workday", "weekend", "commute"})
        self.assertEqual(by_segment["workday"]["n"], 2)
        self.assertEqual(by_segment["commute"]["n"], 1)
        self.assertEqual(by_segment["weekend"]["n"], 1)

    def test_make_models_has_the_two_models(self):
        self.assertEqual(
            set(train.make_models()), {"logistic_regression", "hist_gradient_boosting"}
        )


if __name__ == "__main__":
    unittest.main()
