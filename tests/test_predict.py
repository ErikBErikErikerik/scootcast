"""Tests for the prediction interface. Run them with: python3 -m unittest discover tests

The tests never touch the network or the real artifacts: setUp trains a tiny
HistGradientBoostingClassifier on random numbers, writes it together with a
small model_scooter.json and cell_state.csv into a temporary directory and
points model.predict at it. The live sharedmobility.ch feed is replaced with
unittest.mock.

AI citation: this file was generated with Claude Code (model Claude Opus 4.7,
Anthropic) on 2026-11-27 and reviewed by the project team. The model report
tests were adapted to model_scooter.json, and the tests for the trained model,
the live state and build_cell_state were added, with Claude Code (model
Claude Opus 5.5, Anthropic) on 2026-12-02.
"""

import json
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "collector"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))

from model import predict  # noqa: E402
from model.build_cell_state import build_cell_state  # noqa: E402
from model.build_dataset import add_rate_features  # noqa: E402
from model.train import MODEL_FEATURES  # noqa: E402
from collect import cell_center, cell_id  # noqa: E402

LOCAL = ZoneInfo("Europe/Zurich")
# Two cells inside the St. Gallen bounding box, picked by their coordinates.
BAHNHOF_LAT, BAHNHOF_LON = 47.4227, 9.3683
HSG_LAT, HSG_LON = 47.4317, 9.3763
BAHNHOF_CELL = cell_id(BAHNHOF_LAT, BAHNHOF_LON)
HSG_CELL = cell_id(HSG_LAT, HSG_LON)
CELLS = sorted([BAHNHOF_CELL, HSG_CELL])
MONDAY_8 = datetime(2026, 12, 7, 8, 0, tzinfo=LOCAL)


def fake_bike(lat, lon, vehicle_type="dott_st-gallen:dott_scooter"):
    """Return one vehicle in the feed's format, rentable and inside St. Gallen."""
    return {
        "lat": lat,
        "lon": lon,
        "is_disabled": False,
        "is_reserved": False,
        "provider_id": vehicle_type.split(":")[0],
        "vehicle_type_id": vehicle_type,
    }


# Live state for the mock: two scooters at the Bahnhof, one at the HSG and a
# bike that must not be counted.
FAKE_BIKES = [
    fake_bike(BAHNHOF_LAT, BAHNHOF_LON),
    fake_bike(BAHNHOF_LAT, BAHNHOF_LON),
    fake_bike(HSG_LAT, HSG_LON),
    fake_bike(BAHNHOF_LAT, BAHNHOF_LON, "dott_st-gallen:dott_bicycle"),
]


class PredictTests(unittest.TestCase):
    """predict_cell(), predict_grid() and model_report() on a tiny fake model."""

    def setUp(self):
        """Write a tiny model, its JSON and a cell state to a temporary folder."""
        self.tempdir = Path(tempfile.mkdtemp())
        artifacts = self.tempdir / "artifacts"
        artifacts.mkdir()

        # A real HistGradientBoosting model, fitted on random numbers with the
        # 15 feature names in the order of the saved model.
        rng = np.random.default_rng(0)
        x = pd.DataFrame(rng.random((200, len(MODEL_FEATURES))), columns=MODEL_FEATURES)
        y = rng.integers(0, 2, 200)
        model = HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(x, y)
        joblib.dump(model, artifacts / "model_scooter.joblib")

        # A minimal stand-in for the report that model/train.py --save writes.
        (artifacts / "model_scooter.json").write_text(json.dumps({
            "name": "Test model",
            "description": "unit test fixture",
            "features": MODEL_FEATURES,
            "n_cells": 2,
            "cells": CELLS,
        }))

        # History only for the Bahnhof on workdays at 8; everything else is NaN.
        pd.DataFrame([{
            "cell_id": BAHNHOF_CELL, "hour": 8, "is_weekend": 0,
            "rate_cell": 0.8, "rate_nearby": 0.9, "recent_cell": 0.7,
            "recent_nearby": 1.0, "history_days": 20,
        }]).to_csv(artifacts / "cell_state.csv", index=False)

        self._orig = (predict.ARTIFACTS_DIR, predict.REPORT_FILE, predict.CELL_STATE_FILE)
        predict.ARTIFACTS_DIR = artifacts
        predict.REPORT_FILE = artifacts / "model_scooter.json"
        predict.CELL_STATE_FILE = artifacts / "cell_state.csv"
        predict._reset_cache()

        # Every test runs against the fake feed; no test reaches the network.
        patcher = mock.patch.object(
            predict, "load_bikes", return_value=(FAKE_BIKES, 0, {})
        )
        self.load_bikes = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        """Point predict back at the real artifacts and delete the temp folder."""
        predict.ARTIFACTS_DIR, predict.REPORT_FILE, predict.CELL_STATE_FILE = self._orig
        predict._reset_cache()
        shutil.rmtree(self.tempdir)

    def test_predict_grid_returns_every_model_cell_with_probabilities(self):
        grid = predict.predict_grid(MONDAY_8, "scooter")
        self.assertEqual(list(grid.columns), ["cell_id", "lat", "lon", "probability"])
        self.assertEqual(sorted(grid["cell_id"]), CELLS)
        self.assertTrue(grid["probability"].between(0, 1).all())
        bahnhof = grid[grid["cell_id"] == BAHNHOF_CELL].iloc[0]
        expected_lat, expected_lon = cell_center(BAHNHOF_CELL)
        self.assertAlmostEqual(bahnhof["lat"], expected_lat)
        self.assertAlmostEqual(bahnhof["lon"], expected_lon)

    def test_predict_grid_uses_one_predict_proba_call(self):
        model, _ = predict._load_trained_model()
        with mock.patch.object(model, "predict_proba", wraps=model.predict_proba) as spy:
            predict.predict_grid(MONDAY_8)
        self.assertEqual(spy.call_count, 1)

    def test_feature_order_matches_info(self):
        model, info = predict._load_trained_model()
        with mock.patch.object(model, "predict_proba", wraps=model.predict_proba) as spy:
            predict.predict_cell(BAHNHOF_LAT, BAHNHOF_LON, MONDAY_8)
        features = spy.call_args.args[0]
        self.assertEqual(list(features.columns), info["features"])

    def test_features_come_from_time_state_and_live_feed(self):
        frame = predict._feature_frame(CELLS, datetime(2026, 12, 7, 8, 40, tzinfo=LOCAL))
        bahnhof = frame.iloc[CELLS.index(BAHNHOF_CELL)]
        hsg = frame.iloc[CELLS.index(HSG_CELL)]
        # The minute counts, not only the full hour.
        self.assertEqual(bahnhof["minute_of_day"], 8 * 60 + 40)
        self.assertEqual(bahnhof["weekday"], 0)
        self.assertAlmostEqual(bahnhof["rate_cell"], 0.8)
        self.assertTrue(np.isnan(hsg["rate_cell"]))
        # Two scooters at the Bahnhof; the bike is not counted.
        self.assertEqual(bahnhof["evening_count_cell"], 2)
        self.assertEqual(bahnhof["evening_fleet"], 3)

    def test_nearby_count_sums_the_3x3_area(self):
        row, col = (int(part) for part in BAHNHOF_CELL.split("_"))
        neighbour = f"{row + 1}_{col + 1}"
        far_away = f"{row + 5}_{col}"
        evening = predict._evening_features(
            [BAHNHOF_CELL], {BAHNHOF_CELL: 2, neighbour: 3, far_away: 4}
        )
        self.assertEqual(evening["evening_count_cell"].iloc[0], 2)
        self.assertEqual(evening["evening_count_nearby"].iloc[0], 5)
        self.assertEqual(evening["evening_fleet"].iloc[0], 9)

    def test_predict_cell_returns_zero_for_unknown_cell(self):
        # A coordinate far outside St. Gallen (Zurich main station).
        self.assertEqual(predict.predict_cell(47.3779, 8.5403, MONDAY_8, "scooter"), 0.0)

    def test_predict_cell_matches_grid(self):
        grid = predict.predict_grid(MONDAY_8)
        expected = grid.loc[grid["cell_id"] == BAHNHOF_CELL, "probability"].iloc[0]
        self.assertAlmostEqual(
            predict.predict_cell(BAHNHOF_LAT, BAHNHOF_LON, MONDAY_8), expected
        )

    def test_predict_cell_accepts_naive_local_datetime(self):
        naive = datetime(2026, 12, 7, 8, 0)
        # 07:00 UTC is 08:00 in Zurich in winter, so all three must agree.
        utc = datetime(2026, 12, 7, 7, 0, tzinfo=ZoneInfo("UTC"))
        expected = predict.predict_cell(BAHNHOF_LAT, BAHNHOF_LON, MONDAY_8)
        self.assertEqual(predict.predict_cell(BAHNHOF_LAT, BAHNHOF_LON, naive), expected)
        self.assertEqual(predict.predict_cell(BAHNHOF_LAT, BAHNHOF_LON, utc), expected)
        frame = predict._feature_frame(CELLS, predict._as_local(naive))
        self.assertTrue((frame["hour"] == 8).all())

    def test_prediction_without_live_api(self):
        self.load_bikes.side_effect = OSError("feed down")
        grid = predict.predict_grid(MONDAY_8)
        self.assertTrue(grid["probability"].between(0, 1).all())
        frame = predict._feature_frame(CELLS, MONDAY_8)
        self.assertTrue(frame[predict.EVENING_FEATURES].isna().all().all())
        # The failure is cached too, so the dead feed was asked only once.
        self.assertEqual(self.load_bikes.call_count, 1)

    def test_day_curve_triggers_only_one_live_request(self):
        start = datetime(2026, 12, 7, 0, 0, tzinfo=LOCAL)
        for step in range(48):
            when = start + timedelta(minutes=30 * step)
            predict.predict_cell(BAHNHOF_LAT, BAHNHOF_LON, when)
        self.assertEqual(self.load_bikes.call_count, 1)

    def test_live_state_is_fetched_again_after_ten_minutes(self):
        with mock.patch.object(predict.time, "monotonic", return_value=1000.0):
            predict.predict_grid(MONDAY_8)
        with mock.patch.object(predict.time, "monotonic", return_value=1000.0 + 601):
            predict.predict_grid(MONDAY_8)
        self.assertEqual(self.load_bikes.call_count, 2)

    def test_predict_rejects_bike_and_invalid_vehicle(self):
        for vehicle in ("bike", "car"):
            with self.assertRaises(ValueError):
                predict.predict_cell(BAHNHOF_LAT, BAHNHOF_LON, MONDAY_8, vehicle)
            with self.assertRaises(ValueError):
                predict.predict_grid(MONDAY_8, vehicle)

    def test_model_report_contains_name_and_description(self):
        report = predict.model_report()
        self.assertIn("name", report)
        self.assertIn("description", report)
        self.assertEqual(report["n_cells"], 2)

    def test_model_report_cell_count_matches_cell_list(self):
        report = predict.model_report()
        self.assertEqual(report["n_cells"], len(report["cells"]))

    def test_model_report_explains_missing_file(self):
        predict.REPORT_FILE = self.tempdir / "artifacts" / "missing.json"
        predict._reset_cache()
        with self.assertRaises(FileNotFoundError) as context:
            predict.model_report()
        self.assertIn("python3 model/train.py --save", str(context.exception))


def slot_table(rows):
    """Return a small training-table-like frame from (time string, cell, available, nearby)."""
    frame = pd.DataFrame(rows, columns=["time", "cell_id", "available", "available_nearby"])
    frame["time"] = pd.to_datetime(frame["time"]).dt.tz_localize(LOCAL)
    return frame


class BuildCellStateTests(unittest.TestCase):
    """build_cell_state() gives the values the training computes for the next day."""

    def setUp(self):
        """Four workdays at 08:00 and 08:10 for cell A, with known daily shares."""
        # Daily share for cell A at hour 8 (two slots each day):
        #   Mon 1.0, Tue 0.5, Wed 0.0, Thu 0.5 -> rate 0.5, recent (Tue-Thu) 1/3
        # available_nearby is 1 in every slot -> 1.0 everywhere.
        shares = {"2026-11-23": (1, 1), "2026-11-24": (1, 0),
                  "2026-11-25": (0, 0), "2026-11-26": (0, 1)}
        rows = []
        for day, (first, second) in shares.items():
            rows.append((f"{day} 08:00", "A_1", first, 1))
            rows.append((f"{day} 08:10", "A_1", second, 1))
            rows.append((f"{day} 08:00", "B_1", 0, 0))
        # One Saturday, which must not mix into the workday rates.
        rows.append(("2026-11-28 08:00", "A_1", 0, 0))
        self.table = slot_table(rows)

    def test_expected_values(self):
        state = build_cell_state(self.table, ["A_1"]).set_index(
            ["cell_id", "hour", "is_weekend"]
        )
        workday = state.loc[("A_1", 8, 0)]
        self.assertAlmostEqual(workday["rate_cell"], 0.5)
        self.assertAlmostEqual(workday["recent_cell"], 1 / 3)
        self.assertAlmostEqual(workday["rate_nearby"], 1.0)
        self.assertAlmostEqual(workday["recent_nearby"], 1.0)
        self.assertEqual(workday["history_days"], 4)
        weekend = state.loc[("A_1", 8, 1)]
        self.assertAlmostEqual(weekend["rate_cell"], 0.0)
        self.assertEqual(weekend["history_days"], 1)

    def test_only_model_cells_are_kept(self):
        state = build_cell_state(self.table, ["A_1"])
        self.assertEqual(set(state["cell_id"]), {"A_1"})

    def test_matches_training_for_the_next_day(self):
        # Append Friday and let the training code compute Friday's rates from
        # all earlier days; build_cell_state on Mon-Thu must give the same.
        friday = slot_table([("2026-11-27 08:00", "A_1", 1, 1)])
        both = pd.concat([self.table, friday], ignore_index=True)
        both["hour"] = both["time"].dt.hour
        training = add_rate_features(both)
        expected = training[
            (training["cell_id"] == "A_1") & (training["time"] == friday["time"].iloc[0])
        ].iloc[0]

        state = build_cell_state(self.table, ["A_1"]).set_index(
            ["cell_id", "hour", "is_weekend"]
        ).loc[("A_1", 8, 0)]
        for column in ("rate_cell", "rate_nearby", "recent_cell", "recent_nearby",
                       "history_days"):
            self.assertAlmostEqual(state[column], expected[column], msg=column)


if __name__ == "__main__":
    unittest.main()
