"""Tests for services/forecast.py. Run them with: python3 -m unittest discover tests

The tests build a tiny grid by hand instead of calling the model, so they do
not depend on the current model or on data/.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02 and 2026-12-03 and reviewed by the project team.
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from components.heatmap import THRESHOLD_HIGH, THRESHOLD_MEDIUM  # noqa: E402
from services.forecast import (  # noqa: E402
    best_nearby_cell,
    cell_id,
    describe_chance,
    direction,
    distance_m,
    find_cell,
    in_area,
    worth_walking,
)

# positions in St. Gallen, one inside the area without any scooter cell, and one in Zurich
HSG = (47.4329, 9.3764)
BAHNHOF = (47.4222, 9.3694)
EMPTY_IN_AREA = (47.3850, 9.4300)   # south-east corner of our area, not in the small grid below
ZURICH = (47.3673, 8.5399)


def make_grid():
    """Return a small grid with two St. Gallen cells, like predict_grid() would."""
    return pd.DataFrame({
        'cell_id': [cell_id(*HSG), cell_id(*BAHNHOF)],
        'lat': [HSG[0], BAHNHOF[0]],
        'lon': [HSG[1], BAHNHOF[1]],
        'probability': [0.85, 0.0],
    })


class AreaTests(unittest.TestCase):
    def test_st_gallen_is_inside(self):
        self.assertTrue(in_area(*HSG))
        self.assertTrue(in_area(*BAHNHOF))

    def test_zurich_is_outside(self):
        self.assertFalse(in_area(*ZURICH))

    def test_inside_area_without_cell_is_not_outside(self):
        """An address in St. Gallen without scooter history is inside the area,
        even though the grid has no cell for it (the page then shows 0%)."""
        self.assertTrue(in_area(*EMPTY_IN_AREA))
        self.assertIsNone(find_cell(make_grid(), *EMPTY_IN_AREA))


class FindCellTests(unittest.TestCase):
    def test_address_in_grid_gives_its_probability(self):
        self.assertEqual(find_cell(make_grid(), *HSG), 0.85)

    def test_known_cell_with_zero_gives_zero(self):
        """A known cell with 0% gives 0.0, not None."""
        self.assertEqual(find_cell(make_grid(), *BAHNHOF), 0.0)


class NearbyTests(unittest.TestCase):
    def test_distance_hsg_to_bahnhof(self):
        """HSG to the train station is about 1.3 km in a straight line."""
        self.assertAlmostEqual(distance_m(*HSG, *BAHNHOF), 1300, delta=100)

    def test_best_cell_within_radius(self):
        """The best cell comes back with its distance, chance and centre."""
        distance, probability, cell_lat, cell_lon = best_nearby_cell(make_grid(), 47.4320, 9.3764,
                                                                     radius_m=300)
        self.assertEqual(probability, 0.85)
        self.assertLess(distance, 300)
        self.assertEqual((cell_lat, cell_lon), HSG)

    def test_nothing_within_radius_gives_none(self):
        self.assertIsNone(best_nearby_cell(make_grid(), *ZURICH, radius_m=300))


class DirectionTests(unittest.TestCase):
    def test_main_directions(self):
        """Moving only north, east, south or west gives that direction."""
        self.assertEqual(direction(47.43, 9.37, 47.44, 9.37), 'north')
        self.assertEqual(direction(47.43, 9.37, 47.43, 9.38), 'east')
        self.assertEqual(direction(47.43, 9.37, 47.42, 9.37), 'south')
        self.assertEqual(direction(47.43, 9.37, 47.43, 9.36), 'west')

    def test_bahnhof_is_south_west_of_hsg(self):
        """The train station lies below and to the left of the HSG on the map."""
        self.assertEqual(direction(*HSG, *BAHNHOF), 'south-west')


class WorthWalkingTests(unittest.TestCase):
    def test_low_chance_is_not_suggested(self):
        """8% is better than 0%, but still too low to walk there (the Wildpark case)."""
        self.assertFalse(worth_walking(0.0, 0.08))

    def test_small_improvement_is_not_suggested(self):
        """Medium chance, but only 5 percentage points better."""
        self.assertFalse(worth_walking(0.40, 0.45))

    def test_clear_improvement_is_suggested(self):
        self.assertTrue(worth_walking(0.20, 0.74))
        self.assertTrue(worth_walking(0.0, THRESHOLD_MEDIUM))


class DescribeTests(unittest.TestCase):
    def test_limits_come_from_heatmap(self):
        """The words change exactly at the limits defined in components/heatmap.py."""
        self.assertEqual(describe_chance(THRESHOLD_HIGH), 'Good chance')
        self.assertEqual(describe_chance(THRESHOLD_MEDIUM), 'Uncertain, have a plan B')
        self.assertEqual(describe_chance(THRESHOLD_MEDIUM - 0.01), 'Unlikely')


if __name__ == '__main__':
    unittest.main()