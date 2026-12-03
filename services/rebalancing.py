"""Cost and ranking logic for the operator page (overnight rebalancing).

The functions here take plain DataFrames and numbers and return DataFrames and
numbers. They use neither Streamlit nor the network, so they can be tested on
their own (see tests/test_rebalancing.py).

The calculation is a deliberately simple illustration for the course project,
not a real cost model of the operator (Dott):

1. relevance: how often a cell usually holds a scooter during the day.
2. need = relevance * (1 - probability): an important place that is likely
   empty at the chosen time tomorrow.
3. A cell gets one scooter only if its expected benefit
   (need * value_per_filled_cell) is larger than the cost of moving it.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by Johannes. The minimum distance
between chosen cells was added with Claude Code (model Claude Opus 5.5) on
2026-12-03.
"""

import math

import pandas as pd

# Mean earth radius in metres, used for distances between cell centres.
EARTH_RADIUS_M = 6_371_000

# Columns of the DataFrame returned by plan_moves, in this order.
PLAN_COLUMNS = [
    "cell_id", "lat", "lon", "probability", "relevance", "need", "expected_benefit",
]


def relevance(grids):
    """Return the usual scooter level of every cell as a DataFrame.

    grids: a list of predict_grid results for tomorrow, typically one per hour
           from 06:00 to 22:00. Each has the columns cell_id and probability.

    Returns a DataFrame with the columns cell_id and relevance, where relevance
    is the mean probability of the cell over all given grids.

    Idea: a cell in which scooters often stand during the day is a place where
    scooters are needed and used, so an empty morning there is costly.
    Limit: we only see where scooters are parked, not where they are rented.
    A cell can look important simply because the operator parks many scooters
    there, and a busy cell can look unimportant because every scooter is
    rented right away.
    """
    if not grids:
        return pd.DataFrame({"cell_id": [], "relevance": []})
    stacked = pd.concat([grid[["cell_id", "probability"]] for grid in grids])
    result = stacked.groupby("cell_id", as_index=False)["probability"].mean()
    return result.rename(columns={"probability": "relevance"})


def distance_m(lat1, lon1, lat2, lon2):
    """Return the distance in metres between two points (haversine formula)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = (math.sin(d_phi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2)
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def _spread_out(cells, n_max, min_distance_m):
    """Pick up to n_max cells in the given order, skipping cells too close to a pick.

    cells must already be sorted by priority. Greedy: a cell is taken if it
    is at least min_distance_m away from every cell taken before it.
    """
    picked = []
    for row in cells.itertuples():
        if len(picked) >= n_max:
            break
        # 1 m tolerance: grid centres two cells apart are 400 m up to rounding.
        if all(distance_m(row.lat, row.lon, other.lat, other.lon) >= min_distance_m - 1
               for other in picked):
            picked.append(row)
    return cells.loc[[row.Index for row in picked]]


def _empty_summary():
    """Return the summary dict for a plan without any moves."""
    return {
        "n_moves": 0,
        "total_cost": 0.0,
        "expected_filled_cells": 0.0,
        "expected_benefit_total": 0.0,
        "net_benefit": 0.0,
    }


def score_cells(grid_at_time, relevance_df, value_per_filled_cell):
    """Return every cell with its need and expected benefit, highest need first.

    grid_at_time:          predict_grid result for the chosen time tomorrow
                           (cell_id, lat, lon, probability).
    relevance_df:          output of relevance() (cell_id, relevance).
    value_per_filled_cell: value in CHF of a cell that is not empty.

    Cells missing from relevance_df get relevance 0 and therefore need 0.
    The page uses this frame to colour all cells on the map.
    """
    cells = grid_at_time[["cell_id", "lat", "lon", "probability"]].merge(
        relevance_df[["cell_id", "relevance"]], on="cell_id", how="left"
    )
    cells["relevance"] = cells["relevance"].fillna(0.0)
    cells["need"] = cells["relevance"] * (1 - cells["probability"])
    cells["expected_benefit"] = cells["need"] * value_per_filled_cell
    # Sort by need; cell_id breaks ties so the order is always the same.
    cells = cells.sort_values(["need", "cell_id"], ascending=[False, True])
    return cells[PLAN_COLUMNS].reset_index(drop=True)


def plan_moves(grid_at_time, relevance_df, n_scooters, cost_per_move, value_per_filled_cell,
               min_distance_m=0):
    """Choose the cells where moving one scooter overnight pays off most.

    grid_at_time:          predict_grid result for the chosen time tomorrow.
    relevance_df:          output of relevance().
    n_scooters:            how many scooters the operator can move overnight.
    cost_per_move:         cost in CHF of moving one scooter.
    value_per_filled_cell: value in CHF of a cell that is not empty.
    min_distance_m:        minimum distance in metres between two chosen cells
                           (0 = no limit). Spreads the scooters over the city.

    Rules: cells are ranked by need (high first), at most n_scooters cells are
    chosen with one scooter each, and only cells whose expected benefit is
    larger than cost_per_move qualify. With min_distance_m, a cell is skipped
    if it lies closer than that to a cell with higher need that was already
    chosen, and the next qualifying cell takes its place.

    Returns (plan, summary):
    plan    -- DataFrame of the chosen cells with the columns cell_id, lat,
               lon, probability, relevance, need, expected_benefit, sorted
               by need. Empty if no cell qualifies.
    summary -- dict with n_moves, total_cost, expected_filled_cells (sum of
               1 - probability of the chosen cells, i.e. how many of them
               would likely have been empty), expected_benefit_total and
               net_benefit (benefit minus cost).
    """
    cells = score_cells(grid_at_time, relevance_df, value_per_filled_cell)
    worth_it = cells[cells["expected_benefit"] > cost_per_move]
    n_max = max(int(n_scooters), 0)
    if min_distance_m > 0:
        plan = _spread_out(worth_it, n_max, min_distance_m).reset_index(drop=True)
    else:
        plan = worth_it.head(n_max).reset_index(drop=True)

    if plan.empty:
        return plan, _empty_summary()

    n_moves = len(plan)
    total_cost = n_moves * float(cost_per_move)
    benefit_total = float(plan["expected_benefit"].sum())
    summary = {
        "n_moves": n_moves,
        "total_cost": total_cost,
        "expected_filled_cells": float((1 - plan["probability"]).sum()),
        "expected_benefit_total": benefit_total,
        "net_benefit": benefit_total - total_cost,
    }
    return plan, summary
