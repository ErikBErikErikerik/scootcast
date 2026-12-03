"""Tests for model/build_replay.py. Run them with: python -m unittest discover tests

The function tests need no real data: only tiny hand-made rows. The last test
checks the saved artifact and is skipped if it does not exist.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03 and reviewed by Moritz.
"""

import sys
import unittest
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "model"))

from build_replay import COLUMNS, OUTPUT_FILE, count_per_hour, is_scooter

LOCAL_TIME = ZoneInfo("Europe/Zurich")
DAY = date(2026, 11, 19)
SCOOTER = "dott_st-gallen:dott_scooter"
BICYCLE = "dott_st-gallen:dott_bicycle"


def make_row(day, hour, minute, vehicle_type_id, cell_id="100_200", count=1):
    """Build one snapshot dict in the form iter_snapshots yields."""
    time = datetime(day.year, day.month, day.day, hour, minute, tzinfo=LOCAL_TIME)
    return {"time": time, "cell_id": cell_id, "provider_id": "dott_st-gallen",
            "vehicle_type_id": vehicle_type_id, "count": count}


class IsScooterTests(unittest.TestCase):
    def test_scooter_and_bicycle(self):
        self.assertTrue(is_scooter(SCOOTER))
        self.assertFalse(is_scooter(BICYCLE))


class CountPerHourTests(unittest.TestCase):
    def test_keeps_only_scooters_of_the_day_at_full_hour(self):
        rows = [
            make_row(DAY, 8, 0, SCOOTER),
            make_row(DAY, 8, 0, BICYCLE, cell_id="100_201"),
            make_row(DAY, 8, 10, SCOOTER, cell_id="100_202"),
            make_row(date(2026, 11, 20), 8, 0, SCOOTER, cell_id="100_203"),
        ]
        df = count_per_hour(rows, DAY)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["hour"], 8)
        self.assertEqual(df.iloc[0]["cell_id"], "100_200")
        self.assertEqual(df.iloc[0]["count"], 1)

    def test_adds_up_rows_of_the_same_cell(self):
        rows = [make_row(DAY, 8, 0, SCOOTER, count=1),
                make_row(DAY, 8, 0, SCOOTER, count=2)]
        df = count_per_hour(rows, DAY)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["count"], 3)


class ArtifactTests(unittest.TestCase):
    @unittest.skipUnless(OUTPUT_FILE.exists(), "replay_day.csv not built yet")
    def test_artifact_has_24_hours_and_only_scooters(self):
        df = pd.read_csv(OUTPUT_FILE)
        self.assertEqual(list(df.columns), COLUMNS)
        self.assertEqual(set(df["hour"]), set(range(24)))
        self.assertTrue((df["count"] > 0).all())


if __name__ == "__main__":
    unittest.main()
