"""Tests for the replay: analysis/load_data.read_day and components/replay.py.

Run them with: python -m unittest discover tests

No test needs real data. read_day is tested with tiny CSV files in a
temporary folder (tempfile), the other functions with hand-made rows.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03 and reviewed by Moritz. The heatmap tests were
rewritten with Claude Code (model Claude Opus 5.5, Anthropic) on 2026-12-03.
The tests for read_day, the first snapshot per hour, hours_with_data,
hours_to_show and the frame title with a date were written with Claude Code
(model Claude Opus 5.5, Anthropic) on 2026-12-03. The heatmap tests were
replaced by the BitmapLayer test with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-04. The tests for count_per_snapshot, snapshot_times,
layer_order, the frame title with minutes and make_deck with two layers
replaced the hourly tests; written with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-04.
"""

import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "analysis"))
# The project folder itself, because components/replay.py imports components.heatmap.
sys.path.insert(0, str(PROJECT_DIR))

from load_data import read_day
from components.replay import (count_per_snapshot, frame_title, is_scooter, layer_order,
                               make_deck, snapshot_times)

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


def local_time(hour, minute):
    """Return the local datetime of DAY at hour:minute, like read_day gives it."""
    return datetime(DAY.year, DAY.month, DAY.day, hour, minute, tzinfo=LOCAL_TIME)


class CountPerSnapshotTests(unittest.TestCase):
    def test_two_snapshots_in_one_hour_give_two_times(self):
        rows = [make_row(DAY, 8, 0, SCOOTER), make_row(DAY, 8, 10, SCOOTER)]
        df = count_per_snapshot(rows, DAY)
        self.assertEqual(list(df["time"]), [local_time(8, 0), local_time(8, 10)])

    def test_drops_bicycles(self):
        rows = [make_row(DAY, 8, 0, SCOOTER),
                make_row(DAY, 8, 0, BICYCLE, cell_id="100_201")]
        df = count_per_snapshot(rows, DAY)
        self.assertEqual(list(df["cell_id"]), ["100_200"])

    def test_adds_up_rows_of_the_same_cell_and_time(self):
        rows = [make_row(DAY, 8, 0, SCOOTER, count=1),
                make_row(DAY, 8, 0, SCOOTER, count=2)]
        df = count_per_snapshot(rows, DAY)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["count"], 3)

    def test_drops_rows_of_the_next_day(self):
        rows = [make_row(DAY, 23, 50, SCOOTER),
                make_row(date(2026, 11, 20), 0, 0, SCOOTER, cell_id="100_203")]
        df = count_per_snapshot(rows, DAY)
        self.assertEqual(list(df["cell_id"]), ["100_200"])


class SnapshotTimesTests(unittest.TestCase):
    def test_sorted_without_duplicates_and_with_bicycle_only_times(self):
        rows = [make_row(DAY, 21, 10, SCOOTER),
                make_row(DAY, 23, 10, BICYCLE),                  # only bicycles: still a snapshot
                make_row(DAY, 21, 0, SCOOTER),
                make_row(DAY, 21, 0, SCOOTER, cell_id="100_201")]  # same time twice
        self.assertEqual(snapshot_times(rows),
                         [local_time(21, 0), local_time(21, 10), local_time(23, 10)])


class ReplayComponentTests(unittest.TestCase):
    def test_layer_order_puts_the_new_layer_on_top(self):
        self.assertEqual(layer_order(0), ("odd", "even"))
        self.assertEqual(layer_order(1), ("even", "odd"))

    def test_make_deck_with_two_pictures(self):
        edges = [9.3, 47.4, 9.4, 47.5]
        deck = make_deck([("odd", "data:image/png;base64,AAAA", edges),
                          ("even", "data:image/png;base64,BBBB", edges)])
        self.assertEqual([layer.type for layer in deck.layers], ["BitmapLayer", "BitmapLayer"])
        self.assertEqual([layer.id for layer in deck.layers], ["odd", "even"])

    def test_frame_title(self):
        self.assertEqual(frame_title(date(2026, 11, 19), datetime(2026, 11, 19, 7, 40), 412),
                         "Thursday 19 November 2026, 07:40: 412 e-scooters")


if __name__ == "__main__":
    unittest.main()
