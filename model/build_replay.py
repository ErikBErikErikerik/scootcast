"""Build the replay of one real day in St. Gallen for the Home page.

The Home page shows "A real day in St. Gallen": the 24 hours of Thursday,
2026-11-19 played in 24 seconds. The app must not read data/, so this script
computes the day once and saves it as a small artifact,
model/artifacts/replay_day.csv, with one row per (hour, cell) that had at least
one scooter at the full hour. The app only reads this file.

Why a real day and not a prediction: the predicted map at 06:00 and at 21:00
correlates with 0.94, so a predicted day would barely move. In the real data
the scooters per cell change by about 40 % over the day.

Why 2026-11-19: the day is complete (every 10-minute snapshot of all 24 hours
is saved), it lies before the fleet reduction at the end of November and it
is a normal weekday in the lecture period.

The day is fixed, so the script runs once. It is NOT run again on Sunday.

Usage:
    python3 model/build_replay.py

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03 and reviewed by Moritz.
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent

sys.path.insert(0, str(PROJECT_DIR / "analysis"))
sys.path.insert(0, str(PROJECT_DIR / "collector"))

from load_data import iter_snapshots  # noqa: E402
from collect import cell_center  # noqa: E402

CITY = "st_gallen"
REPLAY_DAY = date(2026, 11, 19)
OUTPUT_FILE = MODEL_DIR / "artifacts" / "replay_day.csv"
COLUMNS = ["hour", "cell_id", "lat", "lon", "count"]


def is_scooter(vehicle_type_id):
    """Return True if a vehicle type id like "dott_st-gallen:dott_scooter" is a scooter."""
    return "scooter" in vehicle_type_id


def count_per_hour(rows, day):
    """Count the scooters per (hour, cell) at each full hour of one local day.

    rows can be any sequence of snapshot dicts as iter_snapshots yields them
    (a list in the tests, the generator in the script). Only rows of the given
    day, of the snapshot at minute 0 and of a scooter type are kept. Several
    rows of one cell (two providers or types) are added up. Returns a
    DataFrame with the columns hour, cell_id and count, only count > 0,
    sorted by hour and cell_id.
    """
    kept = []
    for row in rows:
        time = row["time"]
        # The time is already Swiss local time, so date() is the local day.
        if time.date() != day or time.minute != 0:
            continue
        if not is_scooter(row["vehicle_type_id"]):
            continue
        kept.append({"hour": time.hour, "cell_id": row["cell_id"], "count": row["count"]})

    # columns=... keeps the three columns even if no row was kept.
    df = pd.DataFrame(kept, columns=["hour", "cell_id", "count"])
    # groupby makes hour and cell_id the index; reset_index turns them back into columns.
    df = df.groupby(["hour", "cell_id"])["count"].sum().reset_index()
    df = df[df["count"] > 0]
    return df.sort_values(["hour", "cell_id"]).reset_index(drop=True)


def add_coordinates(df):
    """Add the lat and lon of each cell's center and order the columns like COLUMNS."""
    df = df.copy()
    centers = [cell_center(cell_id) for cell_id in df["cell_id"]]
    df["lat"] = [lat for lat, lon in centers]
    df["lon"] = [lon for lat, lon in centers]
    return df[COLUMNS]


def main():
    """Compute the replay day, write it to OUTPUT_FILE and print control numbers."""
    df = add_coordinates(count_per_hour(iter_snapshots(CITY), REPLAY_DAY))
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    hours = df["hour"].nunique()
    at_eight = df.loc[df["hour"] == 8, "count"].sum()
    print(f"wrote {OUTPUT_FILE.name}: {len(df)} rows, {hours} hours, "
          f"{at_eight} scooters at 08:00")
    if hours < 24:
        print(f"warning: only {hours} of 24 hours have scooters")


if __name__ == "__main__":
    main()
