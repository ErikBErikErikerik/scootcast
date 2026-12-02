"""Build model/artifacts/cell_state.csv, the history features the app needs.

The trained model uses five history features per cell: rate_cell,
rate_nearby, recent_cell, recent_nearby and history_days. In training,
model/build_dataset.py computes them in add_rate_features() for each day from
all earlier days. The app predicts the day after the last stored day, so it
needs exactly the values the training would have computed for that next
day. This script stores them as one small table, so that model/predict.py
never has to read data/ or the training table.

Steps:
  1. Read the training table with load_training_table("scooter").
  2. Per (cell_id, date, hour): the share of this hour's stored slots in
     which the cell (available) or its 3x3 area (available_nearby) had a
     scooter. This is the same daily rate as in add_rate_features().
  3. Per (cell_id, hour, is_weekend), over all days of that weekday type:
       rate_*        mean over all days
       recent_*      mean over the last 3 days
       history_days  number of days
     In add_rate_features() the same numbers come out of
     expanding().mean().shift(1) and rolling(3).mean().shift(1) for the day
     after the last one.
  4. Keep only the cells the model knows (info["cells"] in
     model_scooter.json). A (cell, hour, is_weekend) combination without any
     day is simply not written; predict.py then uses NaN, which the
     HistGradientBoosting model handles like in training.

Usage:
    python3 model/build_dataset.py --vehicle scooter   # refresh the table first
    python3 model/build_cell_state.py

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02 and reviewed by the project team.
"""

import json
import sys
from pathlib import Path

import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = MODEL_DIR / "artifacts"
CELL_STATE_FILE = ARTIFACTS_DIR / "cell_state.csv"
INFO_FILE = ARTIFACTS_DIR / "model_scooter.json"

sys.path.insert(0, str(MODEL_DIR))
from build_dataset import load_training_table  # noqa: E402

# Number of most recent days that make up recent_cell and recent_nearby.
# Must match rolling(3, ...) in build_dataset.add_rate_features().
RECENT_DAYS = 3

KEY_COLUMNS = ["cell_id", "hour", "is_weekend"]
STATE_COLUMNS = ["rate_cell", "rate_nearby", "recent_cell", "recent_nearby", "history_days"]


def daily_rates(table):
    """Return one row per (cell_id, date, hour) with the day's availability shares.

    table needs the columns time (tz-aware Europe/Zurich), cell_id, available
    and available_nearby. The aggregation is the same as the first step of
    build_dataset.add_rate_features(): the share of stored slots of this hour
    in which the cell (or its 3x3 area) held a scooter.
    """
    frame = table[["time", "cell_id", "available", "available_nearby"]].copy()
    frame["date"] = frame["time"].dt.normalize()
    frame["hour"] = frame["time"].dt.hour
    daily = frame.groupby(["cell_id", "date", "hour"], as_index=False).agg(
        avail_cell_day=("available", "mean"),
        avail_nearby_day=("available_nearby", "mean"),
    )
    # Same weekday-type rule as in add_rate_features(): Saturday and Sunday.
    daily["is_weekend"] = (daily["date"].dt.dayofweek >= 5).astype("int8")
    return daily


def build_cell_state(table, cells):
    """Return the cell_state table for the day after the last day in table.

    One row per (cell_id, hour, is_weekend) that has at least one day of
    history, only for the given cells. Columns: cell_id, hour, is_weekend,
    rate_cell, rate_nearby, recent_cell, recent_nearby, history_days.
    """
    daily = daily_rates(table[table["cell_id"].isin(cells)])
    # Sorting by date makes tail() pick the most recent days.
    daily = daily.sort_values(KEY_COLUMNS + ["date"])
    groups = daily.groupby(KEY_COLUMNS)

    state = groups.agg(
        rate_cell=("avail_cell_day", "mean"),
        rate_nearby=("avail_nearby_day", "mean"),
        history_days=("avail_cell_day", "count"),
    )
    recent = groups.tail(RECENT_DAYS).groupby(KEY_COLUMNS).agg(
        recent_cell=("avail_cell_day", "mean"),
        recent_nearby=("avail_nearby_day", "mean"),
    )
    state = state.join(recent).reset_index()
    # A whole number of days; every written row has at least one day.
    state["history_days"] = state["history_days"].astype(int)
    return state[KEY_COLUMNS + STATE_COLUMNS].reset_index(drop=True)


def load_model_cells(info_file=INFO_FILE):
    """Return the list of cells the saved model knows (info["cells"])."""
    with open(info_file, encoding="utf-8") as file:
        return json.load(file)["cells"]


def main():
    """Build cell_state.csv from the saved training table and print a summary."""
    cells = load_model_cells()
    table = load_training_table("scooter")
    state = build_cell_state(table, cells)

    CELL_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    state.to_csv(CELL_STATE_FILE, index=False, float_format="%.6f")

    covered = state["cell_id"].nunique()
    last_day = table["time"].dt.date.max()
    print(f"model cells:        {len(cells)}")
    print(f"cells with history: {covered} ({len(cells) - covered} without, NaN in the app)")
    print(f"history up to:      {last_day}")
    print(f"rows:               {len(state)}")
    print(f"written to:         {CELL_STATE_FILE}")


if __name__ == "__main__":
    main()
