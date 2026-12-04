"""Tests for analysis/check_stale.py. Run them with: python3 -m unittest discover tests

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-04 and reviewed by the project team.
"""

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))

from check_stale import snapshot_counts, stale_runs, uncovered

A = {("c1", "scooter"): 2}
B = {("c1", "scooter"): 3}
C = {("c1", "scooter"): 3, ("c2", "scooter"): 1}


def make_snapshots(states):
    """Give each state a timestamp 10 minutes after the one before."""
    start = datetime(2026, 12, 4, 10, 0)
    return {f"{start + timedelta(minutes=10 * i):%Y-%m-%dT%H:%M:%SZ}": state
            for i, state in enumerate(states)}


class StaleRunsTests(unittest.TestCase):
    def test_run_starts_at_first_copy(self):
        # A, B, B, B, B, C: the first B is a real update, the next three are copies.
        snapshots = make_snapshots([A, B, B, B, B, C])
        self.assertEqual(stale_runs(snapshots),
                         [("2026-12-04T10:20:00Z", "2026-12-04T10:40:00Z", 3)])

    def test_two_copies_are_not_a_run(self):
        snapshots = make_snapshots([A, B, B, B, C])
        self.assertEqual(stale_runs(snapshots, min_run=3), [])

    def test_run_at_end_of_data_is_reported(self):
        snapshots = make_snapshots([A, B, B, B, B])
        self.assertEqual(stale_runs(snapshots),
                         [("2026-12-04T10:20:00Z", "2026-12-04T10:40:00Z", 3)])

    def test_one_different_cell_is_no_copy(self):
        # B and C only differ in cell c2, so B, C, B, C ... never repeats.
        snapshots = make_snapshots([B, C, B, C, B, C])
        self.assertEqual(stale_runs(snapshots, min_run=1), [])


class UncoveredTests(unittest.TestCase):
    def test_run_inside_outage_is_dropped_and_half_inside_is_kept(self):
        outages = [("2026-12-04T10:00:00Z", "2026-12-04T11:00:00Z")]
        inside = ("2026-12-04T10:00:00Z", "2026-12-04T11:00:00Z", 6)
        half = ("2026-12-04T10:50:00Z", "2026-12-04T11:20:00Z", 3)
        self.assertEqual(uncovered([inside, half], outages), [half])


class SnapshotCountsTests(unittest.TestCase):
    def test_other_providers_ignored_and_same_cell_summed(self):
        rows = [
            {"timestamp": "t1", "cell_id": "c1", "provider_id": "dott_st-gallen",
             "vehicle_type_id": "scooter", "count": "1"},
            {"timestamp": "t1", "cell_id": "c1", "provider_id": "dott_st-gallen",
             "vehicle_type_id": "scooter", "count": "2"},
            {"timestamp": "t1", "cell_id": "c1", "provider_id": "other",
             "vehicle_type_id": "scooter", "count": "5"},
        ]
        self.assertEqual(snapshot_counts(rows), {"t1": {("c1", "scooter"): 3}})


if __name__ == "__main__":
    unittest.main()
