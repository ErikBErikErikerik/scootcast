"""Show how many e-scooters and bikes are available in St. Gallen each evening.

The plot is the evidence that the fleet is shrinking. It is used for the
problem page, the operator case and the video.

Rule per day: take the last stored slot between 18:00 and 22:00 Swiss local
time (22:00 is included, 22:10 is not) and sum the vehicles of each type over
all cells and providers. If a day has no stored slot in this window, the day
is dropped instead of being set to 0, because a data gap would otherwise look
like an empty fleet.

Why 22:00: the model makes its forecast at 22:00 on the evening before the
predicted day, so only data up to then may be used (see model/build_dataset.py).
The /trends skill uses 03:00 (parked night fleet) instead. Both are correct for
their purpose, but the numbers are not comparable.

Output (written to analysis/output/, created if missing):
    fleet_daily.csv: one row per day with the columns date, slot_time, scooter
        and bike (slot_time is the slot that was used for that day)
    fleet_over_time.png: line chart of scooters and bikes per day

Usage:
    python3 analysis/fleet_over_time.py

AI citation: the module docstring and the first imports were written by
Moritz with tutoring by Claude Code. The corrected imports, the sys.path setup
and the constants were written by Claude Code (model Claude Sonnet 5.5,
Anthropic) on 2026-11-30 and reviewed by Moritz. The functions slot_totals,
daily_fleet, plot_fleet and main were written by Claude Code (model Claude
Opus 5.5, Anthropic) on 2026-11-30 and reviewed by Moritz.
"""


import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt

ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ANALYSIS_DIR.parent
OUTPUT_DIR = ANALYSIS_DIR / "output"

# Python only finds our own modules in the folders listed in sys.path, so the
# two folders must be added before the imports below.
sys.path.insert(0, str(ANALYSIS_DIR))  # for load_data
sys.path.insert(0, str(PROJECT_DIR))   # for the package model

from load_data import DATA_DIR, iter_snapshots  # noqa: E402
from model.build_baseline import classify_vehicle  # noqa: E402

CITY = "st_gallen"
VEHICLES = ["scooter", "bike"]

# Evening window in Swiss local time. The model makes its forecast at 22:00 on
# the evening before the predicted day, so no later data may be used. The
# /trends skill uses 03:00 (parked night fleet) instead, a different purpose.
EVENING_START_HOUR = 18
EVENING_END_HOUR = 22

# Line labels and colors of the plot, one entry per vehicle type.
LABELS = {"scooter": "E-scooters", "bike": "Bikes (e-bikes and cargo bikes)"}
COLORS = {"scooter": "#257de0", "bike": "#f47230"}
MARKERS = {"scooter": "o", "bike": "s"}


def slot_totals(city=CITY, data_dir=DATA_DIR):
    """Return the number of scooters and bikes in each stored slot.

    The vehicles of each type are summed over all cells and providers. Every
    stored slot gets a row, even if a type has 0 vehicles in it, so that a slot
    without bikes cannot disappear and make an earlier slot look like the last.

    Returns a DataFrame with the columns time, scooter and bike, sorted by time.
    """
    totals = {}  # {time: {"scooter": n, "bike": n}}
    for row in iter_snapshots(city, data_dir=data_dir):
        # setdefault creates the slot with 0 of each type the first time it
        # appears, so every stored slot is kept.
        slot = totals.setdefault(row["time"], dict.fromkeys(VEHICLES, 0))
        vehicle = classify_vehicle(row["vehicle_type_id"])
        if vehicle is not None:  # None, e.g. "all" from Zurich, is ignored
            slot[vehicle] += row["count"]

    slots = pd.DataFrame.from_dict(totals, orient="index", columns=VEHICLES)
    slots.index.name = "time"
    return slots.reset_index().sort_values("time", ignore_index=True)


def daily_fleet(slots):
    """Return the fleet of each day: the last stored slot from 18:00 to 22:00.

    slots: the result of slot_totals(). 22:00 is included, 22:10 is not. Days
    without a slot in this window are left out instead of being set to 0.

    Returns a DataFrame with the columns date, slot_time, scooter and bike,
    one row per day.
    """
    hour = slots["time"].dt.hour
    minute = slots["time"].dt.minute
    # Brackets are needed: & and | bind more strongly than >=, < and ==.
    in_evening = (
        ((hour >= EVENING_START_HOUR) & (hour < EVENING_END_HOUR))
        | ((hour == EVENING_END_HOUR) & (minute == 0))
    )
    evening = slots[in_evening].copy()
    evening["date"] = evening["time"].dt.date  # day in Swiss local time

    # The slots are sorted by time, so last() is the latest slot of each day.
    daily = evening.groupby("date").last().reset_index()
    daily = daily.rename(columns={"time": "slot_time"})
    return daily[["date", "slot_time"] + VEHICLES]


def plot_fleet(daily, path):
    """Draw scooters and bikes per day as a line chart and save it as a PNG.

    daily: the result of daily_fleet(). path: where the PNG is written.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    for vehicle in VEHICLES:
        ax.plot(daily["date"], daily[vehicle], label=LABELS[vehicle],
                color=COLORS[vehicle], marker=MARKERS[vehicle], markersize=5,
                linewidth=2)

    ax.set_title("Evening fleet size in St. Gallen (last snapshot until 22:00)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Available vehicles")
    # Starting at 0 shows the decline at its true size; a cut axis would
    # make it look bigger.
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()  # tilt the dates so they do not overlap

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)  # free the memory of the figure


def main():
    """Compute the evening fleet per day, then write the CSV and the plot."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    daily = daily_fleet(slot_totals())
    daily.to_csv(OUTPUT_DIR / "fleet_daily.csv", index=False)
    plot_fleet(daily, OUTPUT_DIR / "fleet_over_time.png")
    print(daily.to_string(index=False))


if __name__ == "__main__":
    main()
