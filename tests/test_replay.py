"""Tests for the replay: analysis/load_data.read_day and components/replay.py.

Run them with: python -m unittest discover tests

No test needs real data. read_day is tested with tiny CSV files in a
temporary folder (tempfile), the other functions with hand-made rows.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03 and reviewed by Moritz. The heatmap tests were
rewritten with Claude Code (model Claude Opus 5.5, Anthropic) on 2026-12-03.
The tests for read_day, the first snapshot per hour, hours_with_data,
hours_to_show and the frame title with a date were written with Claude Code
(model Claude Opus 5.5, Anthropic) on 2026-12-03.
"""

import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "analysis"))
# The project folder itself, because components/replay.py imports components.heatmap.
sys.path.insert(0, str(PROJECT_DIR))

from load_data import read_day
from components.replay import (COLOR_RANGE, MAX_COUNT, count_per_hour, count_to_weight,
                               frame_title, hours_to_show, hours_with_data, is_scooter,
                               make_deck)

LOCAL_TIME = ZoneInfo("Europe/Zurich")
DAY = date(2026, 11, 19)
SCOOTER = "dott_st-gallen:dott_scooter"
BICYCLE = "dott_st-gallen:dott_bicycle"
HEADER = "timestamp,cell_id,provider_id,vehicle_type_id,count\n"


def make_row(day, hour, minute, vehicle_type_id, cell_id="100_200", count=1):
    """Build one snapshot dict in the form read_day returns."""
    time = datetime(day.year, day.month, day.day, hour, minute, tzinfo=LOCAL_TIME)
    return {"time": time, "cell_id": cell_id, "provider_id": "dott_st-gallen",
            "vehicle_type_id": vehicle_type_id, "count": count}


def csv_line(timestamp, cell_id, count=1):
    """Build one line of a data/ CSV file with a scooter of Dott."""
    return f"{timestamp},{cell_id},dott_st-gallen,{SCOOTER},{count}\n"


class ReadDayTests(unittest.TestCase):
    def setUp(self):
        """Write two tiny day files and an outage list into a temporary folder."""
        # The folder and everything in it is deleted again in tearDown.
        self.tmp = tempfile.TemporaryDirectory()
        data_dir = Path(self.tmp.name) / "data"
        city_dir = data_dir / "st_gallen"
        city_dir.mkdir(parents=True)

        (city_dir / "2026-11-18.csv").write_text(
            HEADER
            + csv_line("2026-11-18T22:50:00Z", "1_1")        # local 18.11. 23:50 -> out
            + csv_line("2026-11-18T23:00:00Z", "1_2", 3))    # local 19.11. 00:00 -> in
        (city_dir / "2026-11-19.csv").write_text(
            HEADER
            + csv_line("2026-11-19T10:00:00Z", "1_3")        # local 19.11. 11:00 -> in
            + csv_line("2026-11-19T12:00:00Z", "1_4")        # inside the outage -> out
            + csv_line("2026-11-19T23:00:00Z", "1_5"))       # local 20.11. 00:00 -> out

        outages_path = Path(self.tmp.name) / "outages.csv"
        outages_path.write_text(
            "city,start,end,reason\n"
            "st_gallen,2026-11-19T11:50:00Z,2026-11-19T12:10:00Z,test outage\n")

        self.rows = read_day("st_gallen", DAY, data_dir=data_dir, outages_path=outages_path)

    def tearDown(self):
        """Delete the temporary folder."""
        self.tmp.cleanup()

    def test_keeps_only_the_local_day_without_outages(self):
        self.assertEqual([row["cell_id"] for row in self.rows], ["1_2", "1_3"])

    def test_time_is_local(self):
        self.assertEqual(self.rows[0]["time"], datetime(2026, 11, 19, 0, 0, tzinfo=LOCAL_TIME))
        self.assertEqual(self.rows[1]["time"].hour, 11)

    def test_count_is_int(self):
        self.assertEqual(self.rows[0]["count"], 3)
        self.assertIsInstance(self.rows[0]["count"], int)

    def test_missing_files_give_no_rows(self):
        empty = read_day("st_gallen", date(2026, 10, 1), data_dir=Path(self.tmp.name) / "data",
                         outages_path=Path(self.tmp.name) / "outages.csv")
        self.assertEqual(empty, [])


class IsScooterTests(unittest.TestCase):
    def test_scooter_and_bicycle(self):
        self.assertTrue(is_scooter(SCOOTER))
        self.assertFalse(is_scooter(BICYCLE))


class CountPerHourTests(unittest.TestCase):
    def test_keeps_only_scooters_of_the_day_in_the_first_snapshot(self):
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

    def test_uses_10_past_if_the_full_hour_is_missing(self):
        rows = [make_row(DAY, 16, 10, SCOOTER, cell_id="100_200", count=2),
                make_row(DAY, 16, 20, SCOOTER, cell_id="100_201", count=5)]
        df = count_per_hour(rows, DAY)
        self.assertEqual(list(df["cell_id"]), ["100_200"])
        self.assertEqual(df.iloc[0]["count"], 2)


class HoursTests(unittest.TestCase):
    def test_hours_with_data_skips_empty_hours(self):
        rows = [make_row(DAY, 21, 0, SCOOTER), make_row(DAY, 23, 10, BICYCLE),
                make_row(DAY, 21, 10, SCOOTER)]
        self.assertEqual(hours_with_data(rows), [21, 23])

    def test_other_day_shows_24_hours(self):
        now = datetime(2026, 12, 3, 21, 15, tzinfo=LOCAL_TIME)
        self.assertEqual(hours_to_show(DAY, now), list(range(24)))

    def test_today_shows_hours_until_now(self):
        now = datetime(2026, 12, 3, 21, 15, tzinfo=LOCAL_TIME)
        hours = hours_to_show(date(2026, 12, 3), now)
        self.assertEqual(hours, list(range(22)))
        self.assertEqual(len(hours), 22)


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
        self.assertEqual(frame_title(date(2026, 11, 19), 8, 410),
                         "Thursday 19 November 2026, 08:00: 410 e-scooters")


if __name__ == "__main__":
    unittest.main()
