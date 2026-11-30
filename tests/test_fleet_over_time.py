"""Tests for analysis/fleet_over_time.py. Run them with: python3 -m unittest discover tests

The sample data is written to a temporary folder in the same layout as data/:
<folder>/st_gallen/<UTC day>.csv. Times in the files are UTC; in November
Swiss local time is UTC+1, so 21:00Z is 22:00 local. The days 10 to 12 November
lie outside the outages in analysis/outages.csv, so no row is filtered out.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-11-30 via /takeover for Moritz.
"""

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "analysis"))

from fleet_over_time import daily_fleet, slot_totals  # noqa: E402

CSV_HEADER = "timestamp,cell_id,provider_id,vehicle_type_id,count\n"

SCOOTER = "dott_st-gallen:dott_scooter"
BIKE = "dott_st-gallen:dott_bicycle"
CARGO_BIKE = "carvelo2go:E-CargoBike"

# One list of (timestamp, cell_id, provider_id, vehicle_type_id, count) per UTC day.
SAMPLE_DAYS = {
    "2026-11-10": [
        # 21:00 local: in the window, but not the last slot of the day.
        ("2026-11-10T20:00:00Z", "1_1", "dott_st-gallen", SCOOTER, 9),
        ("2026-11-10T20:00:00Z", "1_1", "dott_st-gallen", BIKE, 7),
        # 22:00 local: the last valid slot. Two providers in one cell and a
        # second cell are added up, there is no bike, and "all" does not count.
        ("2026-11-10T21:00:00Z", "1_1", "dott_st-gallen", SCOOTER, 3),
        ("2026-11-10T21:00:00Z", "1_1", "voi", "voi:scooter", 4),
        ("2026-11-10T21:00:00Z", "2_2", "dott_st-gallen", SCOOTER, 5),
        ("2026-11-10T21:00:00Z", "2_2", "all", "all", 50),
        # 22:10 local: after the window, must be ignored.
        ("2026-11-10T21:10:00Z", "1_1", "dott_st-gallen", SCOOTER, 99),
        ("2026-11-10T21:10:00Z", "1_1", "dott_st-gallen", BIKE, 99),
    ],
    "2026-11-11": [
        # 17:50 and 22:10 local: both outside the window, so the day is dropped.
        ("2026-11-11T16:50:00Z", "1_1", "dott_st-gallen", SCOOTER, 8),
        ("2026-11-11T21:10:00Z", "1_1", "dott_st-gallen", SCOOTER, 8),
    ],
    "2026-11-12": [
        # 18:30 local: valid, and a cargo bike counts as a bike.
        ("2026-11-12T17:30:00Z", "3_3", "carvelo2go", CARGO_BIKE, 2),
        ("2026-11-12T17:30:00Z", "3_3", "dott_st-gallen", SCOOTER, 1),
    ],
}


def write_sample_data(folder):
    """Write SAMPLE_DAYS as one CSV per UTC day into <folder>/st_gallen/."""
    city_dir = Path(folder) / "st_gallen"
    city_dir.mkdir()
    for day, rows in SAMPLE_DAYS.items():
        lines = [",".join(str(value) for value in row) + "\n" for row in rows]
        (city_dir / f"{day}.csv").write_text(CSV_HEADER + "".join(lines))


class FleetOverTimeTests(unittest.TestCase):
    """Check slot_totals() and daily_fleet() on the sample data."""

    def setUp(self):
        """Write the sample data and compute slots and days once per test."""
        self.folder = tempfile.TemporaryDirectory()
        write_sample_data(self.folder.name)
        self.slots = slot_totals("st_gallen", data_dir=Path(self.folder.name))
        self.daily = daily_fleet(self.slots)

    def tearDown(self):
        """Delete the temporary folder."""
        self.folder.cleanup()

    def day(self, year, month, day_of_month):
        """Return the row of daily_fleet() for one date as a Series."""
        rows = self.daily[self.daily["date"] == date(year, month, day_of_month)]
        self.assertEqual(len(rows), 1)
        return rows.iloc[0]

    def test_every_stored_slot_gets_a_row(self):
        """All 6 slots are kept, including the ones outside the evening."""
        self.assertEqual(len(self.slots), 6)
        self.assertTrue(self.slots["time"].is_monotonic_increasing)

    def test_22_00_is_taken_and_22_10_is_not(self):
        """The 22:00 slot is the last valid one; 21:00 and 22:10 are not used."""
        row = self.day(2026, 11, 10)
        self.assertEqual((row["slot_time"].hour, row["slot_time"].minute), (22, 0))

    def test_cells_and_providers_are_added_up(self):
        """3 + 4 + 5 scooters in the 22:00 slot; the "all" row is not counted."""
        self.assertEqual(self.day(2026, 11, 10)["scooter"], 12)

    def test_slot_without_bike_gives_zero(self):
        """The 22:00 slot has no bike row, so bike is 0 and not the 21:00 value."""
        self.assertEqual(self.day(2026, 11, 10)["bike"], 0)

    def test_day_without_evening_slot_is_dropped(self):
        """17:50 and 22:10 are outside the window, so 11 November is missing."""
        self.assertEqual(list(self.daily["date"]), [date(2026, 11, 10), date(2026, 11, 12)])

    def test_18_30_is_valid_and_cargo_bike_is_a_bike(self):
        """The 18:30 slot is used and the cargo bike counts as a bike."""
        row = self.day(2026, 11, 12)
        self.assertEqual((row["slot_time"].hour, row["slot_time"].minute), (18, 30))
        self.assertEqual((row["scooter"], row["bike"]), (1, 2))


if __name__ == "__main__":
    unittest.main()
