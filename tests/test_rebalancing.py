"""Tests for the rebalancing logic. Run them with: python3 -m unittest discover tests

The tests use small hand-built DataFrames, so they need neither the network,
Streamlit nor the model artifacts.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by Johannes. The distance tests were
added with Claude Code (model Claude Opus 5.5) on 2026-12-03.
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.rebalancing import distance_m, plan_moves, relevance  # noqa: E402


def make_grid(probabilities):
    """Return a predict_grid-like DataFrame from a {cell_id: probability} dict."""
    cells = list(probabilities)
    return pd.DataFrame({
        "cell_id": cells,
        "lat": [47.42 + i * 0.002 for i in range(len(cells))],
        "lon": [9.37 + i * 0.002 for i in range(len(cells))],
        "probability": [probabilities[cell] for cell in cells],
    })


def make_relevance(values):
    """Return a relevance DataFrame from a {cell_id: relevance} dict."""
    return pd.DataFrame({"cell_id": list(values), "relevance": list(values.values())})


class RelevanceTest(unittest.TestCase):
    """Tests for relevance()."""

    def test_mean_per_cell_over_grids(self):
        """relevance is the mean probability of each cell over all grids."""
        grids = [
            make_grid({"a": 0.2, "b": 1.0}),
            make_grid({"a": 0.4, "b": 0.5}),
            make_grid({"a": 0.6, "b": 0.0}),
        ]
        result = relevance(grids).set_index("cell_id")["relevance"]
        self.assertAlmostEqual(result["a"], 0.4)
        self.assertAlmostEqual(result["b"], 0.5)
        self.assertEqual(len(result), 2)


class PlanMovesTest(unittest.TestCase):
    """Tests for plan_moves()."""

    def test_lower_probability_first_at_equal_relevance(self):
        """With equal relevance, the cell that is more likely empty comes first."""
        grid = make_grid({"full": 0.7, "empty": 0.1, "middle": 0.4})
        rel = make_relevance({"full": 0.8, "empty": 0.8, "middle": 0.8})
        plan, _ = plan_moves(grid, rel, n_scooters=3, cost_per_move=1,
                             value_per_filled_cell=50)
        self.assertEqual(list(plan["cell_id"]), ["empty", "middle", "full"])

    def test_at_most_n_scooters_cells(self):
        """plan_moves never chooses more cells than scooters can be moved."""
        grid = make_grid({f"c{i}": 0.1 for i in range(10)})
        rel = make_relevance({f"c{i}": 0.9 for i in range(10)})
        plan, summary = plan_moves(grid, rel, n_scooters=4, cost_per_move=1,
                                   value_per_filled_cell=50)
        self.assertEqual(len(plan), 4)
        self.assertEqual(summary["n_moves"], 4)

    def test_empty_when_cost_exceeds_every_benefit(self):
        """If moving costs more than any cell is worth, nothing is chosen."""
        grid = make_grid({"a": 0.0, "b": 0.5})
        rel = make_relevance({"a": 1.0, "b": 1.0})
        # The best expected benefit is 1.0 * (1 - 0.0) * 10 = 10 < 11.
        plan, summary = plan_moves(grid, rel, n_scooters=5, cost_per_move=11,
                                   value_per_filled_cell=10)
        self.assertTrue(plan.empty)
        self.assertEqual(summary["n_moves"], 0)
        for key in ("total_cost", "expected_filled_cells",
                    "expected_benefit_total", "net_benefit"):
            self.assertEqual(summary[key], 0)

    def test_summary_for_two_cells(self):
        """The summary adds up cost, filled cells and benefit correctly."""
        grid = make_grid({"a": 0.2, "b": 0.5})
        rel = make_relevance({"a": 0.5, "b": 0.8})
        # need a = 0.5 * 0.8 = 0.4 -> benefit 0.4 * 20 = 8
        # need b = 0.8 * 0.5 = 0.4 -> benefit 0.4 * 20 = 8
        plan, summary = plan_moves(grid, rel, n_scooters=5, cost_per_move=3,
                                   value_per_filled_cell=20)
        self.assertEqual(len(plan), 2)
        self.assertEqual(summary["n_moves"], 2)
        self.assertAlmostEqual(summary["total_cost"], 6)
        self.assertAlmostEqual(summary["expected_filled_cells"], 0.8 + 0.5)
        self.assertAlmostEqual(summary["expected_benefit_total"], 16)
        self.assertAlmostEqual(summary["net_benefit"], 10)

    def test_min_distance_skips_close_cells(self):
        """With a minimum distance, a neighbour of a chosen cell is skipped."""
        grid = pd.DataFrame({
            "cell_id": ["best", "neighbour", "far"],
            # neighbour is about 200 m north of best, far about 600 m north.
            "lat": [47.4200, 47.4218, 47.4254],
            "lon": [9.3700, 9.3700, 9.3700],
            "probability": [0.0, 0.1, 0.2],
        })
        rel = make_relevance({"best": 1.0, "neighbour": 1.0, "far": 1.0})
        plan, summary = plan_moves(grid, rel, n_scooters=2, cost_per_move=1,
                                   value_per_filled_cell=50, min_distance_m=400)
        self.assertEqual(list(plan["cell_id"]), ["best", "far"])
        self.assertEqual(summary["n_moves"], 2)
        # Without the limit the two closest cells are chosen.
        plan, _ = plan_moves(grid, rel, n_scooters=2, cost_per_move=1,
                             value_per_filled_cell=50)
        self.assertEqual(list(plan["cell_id"]), ["best", "neighbour"])

    def test_distance_m(self):
        """distance_m returns about 111 km for one degree of latitude."""
        self.assertAlmostEqual(distance_m(47.0, 9.0, 48.0, 9.0) / 1000, 111.2, places=1)

    def test_plan_columns(self):
        """The plan has exactly the documented columns."""
        grid = make_grid({"a": 0.2})
        rel = make_relevance({"a": 0.9})
        plan, _ = plan_moves(grid, rel, n_scooters=1, cost_per_move=1,
                             value_per_filled_cell=20)
        self.assertEqual(list(plan.columns), [
            "cell_id", "lat", "lon", "probability", "relevance", "need",
            "expected_benefit",
        ])


if __name__ == "__main__":
    unittest.main()
