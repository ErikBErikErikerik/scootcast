"""Tests for model/build_replay.py and components/replay.py. Run them with: python -m unittest discover tests

The function tests need no real data: only tiny hand-made rows. The last test
checks the saved artifact and is skipped if it does not exist.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03 and reviewed by Moritz. The heatmap tests were
rewritten with Claude Code (model Claude Opus 5.5, Anthropic) on 2026-12-03.
"""

import sys
import unittest
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "model"))
# The project folder itself, because components/replay.py imports components.heatmap.
sys.path.insert(0, str(PROJECT_DIR))

from build_replay import COLUMNS, OUTPUT_FILE, count_per_hour, is_scooter
from components.replay import COLOR_RANGE, MAX_COUNT, count_to_weight, frame_title, make_deck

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


class ReplayComponentTests(unittest.TestCase):
    def test_weight_is_the_count_below_the_cap(self):
        self.assertEqual(count_to_weight(3), 3)

    def test_weight_is_capped_at_max_count(self):
        self.assertEqual(count_to_weight(24), MAX_COUNT)

    def test_color_range_goes_from_yellow_to_dark_red(self):
        self.assertEqual(len(COLOR_RANGE), 5)
        self.assertEqual(COLOR_RANGE[0], [255, 255, 178])
        self.assertEqual(COLOR_RANGE[-1], [189, 0, 38])

    def test_make_deck_uses_heatmap_layer(self):
        cells = pd.DataFrame({"lat": [47.42, 47.43], "lon": [9.37, 9.38], "count": [2, 15]})
        deck = make_deck(cells)
        self.assertEqual(deck.layers[0].type, "HeatmapLayer")

    def test_frame_title(self):
        self.assertEqual(frame_title(8, 410),
                         "Thursday 19 November 2026, 08:00: 410 e-scooters")


if __name__ == "__main__":
    unittest.main()
