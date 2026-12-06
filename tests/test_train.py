"""Tests for model/train.py. Run them with: python -m unittest discover tests

They need no network and no real data: only tiny hand-made tables.

AI citation: this file was generated with Claude Code (models Claude Sonnet 5.5
and Claude Opus 5.5, Anthropic) on 2026-12-01, 2026-12-02 and 2026-12-06 and
reviewed by Moritz.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "model"))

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



def make_small_data(n=200):
    """Return n random rows with every MODEL_FEATURES column, time and available.

    Random but fixed (seed 42). No column is completely empty, otherwise
    HistGradientBoosting would refuse to train.
    """
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        {column: rng.random(n) for column in train.MODEL_FEATURES}
    )
    data["is_weekend"] = rng.integers(0, 2, n)
    data["hour"] = rng.integers(0, 24, n)
    data[train.TARGET] = rng.integers(0, 2, n)
    data["time"] = pd.date_range(
        "2026-11-02", periods=n, freq="h", tz="Europe/Zurich"
    )
    # Five different cells, so n_cells in build_info() must be 5.
    data["cell_id"] = [f"cell_{i % 5}" for i in range(n)]
    return data


def make_per_day():
    """Return a hand-made per_day_table() result with two test workdays."""
    return pd.DataFrame(
        {
            "day": ["2026-11-23", "2026-11-24"],
            "n": [np.int64(100), np.int64(120)],
            "brier_model": [0.12, 0.13],
            "brier_evening": [0.14, 0.15],
            "model_better": [np.True_, np.True_],
        }
    )


def make_rows():
    """Return a hand-made row-count dict like the one main() builds."""
    return {"train": 150, "test": 50, "compared": np.int64(40), "final_model": 200}


def make_info(data):
    """Call build_info() with the small hand-made tables of this file."""
    return train.build_info(
        "hist_gradient_boosting",
        make_results(0.12, 0.14, 0.143),
        make_results(0.12, 0.14, 0.143),
        data,
        make_per_day(),
        make_rows(),
    )


def make_results(brier_hgb, brier_lr, brier_evening):
    """Return a hand-made result table with all score() columns for four names."""
    rows = []
    for name, brier in (
        ("hist_gradient_boosting", brier_hgb),
        ("logistic_regression", brier_lr),
        ("baseline_evening", brier_evening),
        ("rate_cell", 0.3),
    ):
        for segment in ("workday", "weekend", "commute"):
            rows.append(
                {
                    "model": name,
                    "segment": segment,
                    "n": np.int64(10),
                    "brier": brier,
                    "bss_constant": 0.2,
                    "bss_evening": np.nan if name == "baseline_evening" else 0.1,
                    "false_alarm": 0.05,
                    "mean_pred": 0.4,
                    "actual": 0.41,
                }
            )
    return pd.DataFrame(rows)


class SaveTests(unittest.TestCase):
    def test_model_features_have_no_weather(self):
        self.assertEqual(len(train.MODEL_FEATURES), 15)
        self.assertFalse(set(train.WEATHER) & set(train.MODEL_FEATURES))

    def test_save_and_load_round_trip(self):
        data = make_small_data()
        model = train.fit_model("hist_gradient_boosting", train.MODEL_FEATURES, data)
        info = make_info(data)
        with tempfile.TemporaryDirectory() as folder:
            train.save_model(model, info, artifacts_dir=folder)
            loaded, loaded_info = train.load_model(artifacts_dir=folder)
        p = loaded.predict_proba(data[train.MODEL_FEATURES])[:, 1]
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertEqual(list(loaded.feature_names_in_), loaded_info["features"])
        self.assertEqual(loaded_info["sklearn_version"], sklearn.__version__)
        self.assertFalse(loaded_info["weather_used"])

    def test_build_info_is_plain_json(self):
        # numpy int64 and NaN in the tables must not break json.dumps.
        data = make_small_data()
        info = make_info(data)
        text = json.dumps(info)
        self.assertNotIn("NaN", text)
        self.assertTrue(info["beats_baseline_evening"])
        self.assertEqual(info["train_from"], "2026-11-02")
        # Only the three report names, three segments each.
        self.assertEqual(len(info["metrics"]), 9)
        self.assertEqual(set(info["metrics"][0]), set(train.REPORT_COLUMNS))

    def test_build_info_has_the_report_keys(self):
        # model_report() reads these keys, so the model page needs no maths.
        data = make_small_data()
        info = make_info(data)
        for key in (
            "name",
            "description",
            "segments",
            "rows",
            "n_cells",
            "cells",
            "per_day",
        ):
            self.assertIn(key, info)
        self.assertEqual(info["name"], "ScootCast scooter availability model")
        self.assertTrue(
            info["description"].startswith("HistGradientBoosting classifier that")
        )
        self.assertEqual(
            info["segments"]["commute"], "Workday commute (7:00 to 9:00)"
        )
        self.assertEqual(
            info["rows"],
            {"train": 150, "test": 50, "compared": 40, "final_model": 200},
        )
        self.assertEqual(info["n_cells"], 5)
        self.assertEqual(
            info["cells"], ["cell_0", "cell_1", "cell_2", "cell_3", "cell_4"]
        )
        self.assertEqual(len(info["cells"]), info["n_cells"])
        self.assertEqual(len(info["per_day"]), 2)
        self.assertEqual(
            set(info["per_day"][0]),
            {"day", "n", "brier_model", "brier_evening", "model_better"},
        )
        self.assertIs(info["per_day"][0]["model_better"], True)
        for table in (info["metrics"], info["ablation_with_weather"]):
            for row in table:
                self.assertEqual(set(row), set(train.REPORT_COLUMNS))

    def test_n_days_counts_only_days_with_data(self):
        # Rows on 1, 2 and 5 December: the span is 5 days, but only 3 have data
        # (like days removed by the outage filter).
        data = make_small_data(n=6)
        data["time"] = pd.to_datetime(
            [
                "2026-12-01 08:00",
                "2026-12-01 09:00",
                "2026-12-02 08:00",
                "2026-12-05 08:00",
                "2026-12-05 09:00",
                "2026-12-05 10:00",
            ]
        ).tz_localize("Europe/Zurich")
        info = make_info(data)
        self.assertEqual(info["n_days"], 3)
        self.assertEqual(info["train_from"], "2026-12-01")
        self.assertEqual(info["train_to"], "2026-12-05")

    def test_description_names_the_chosen_model(self):
        info = train.build_info(
            "logistic_regression",
            make_results(0.15, 0.14, 0.143),
            make_results(0.15, 0.14, 0.143),
            make_small_data(),
            make_per_day(),
            make_rows(),
        )
        self.assertTrue(info["description"].startswith("Logistic regression that"))

    def test_choose_best_never_returns_a_baseline(self):
        # baseline_evening has the lowest Brier, but a model must be chosen.
        results = make_results(0.15, 0.14, 0.10)
        self.assertEqual(train.choose_best(results), "logistic_regression")

    def test_limit_to_eval_end_keeps_the_last_day_only(self):
        times = pd.to_datetime(["2026-12-05 23:50", "2026-12-06 00:00"]).tz_localize(
            "Europe/Zurich"
        )
        df = pd.DataFrame({"time": times})
        kept = train.limit_to_eval_end(df)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept["time"].dt.date.iloc[0], train.EVAL_END)

    def test_parse_args_does_not_save_by_default(self):
        self.assertFalse(train.parse_args([]).save)

    def test_parse_args_save_flag(self):
        self.assertTrue(train.parse_args(["--save"]).save)

    def test_scikit_learn_version_is_pinned(self):
        lines = (PROJECT_DIR / "requirements.txt").read_text().splitlines()
        self.assertTrue(any(line.startswith("scikit-learn==") for line in lines))


if __name__ == "__main__":
    unittest.main()
