"""Find stretches where the Dott feed in St. Gallen did not refresh.

Run it with: python3 analysis/check_stale.py [--since 2026-11-27]

Why: since 2026-11-27 the feed often returns the same Dott positions for
hours. The collector still saves a snapshot every 10 minutes, so no slot is
missing and collector/check_gaps.py sees nothing wrong. The saved snapshots are
just copies of an old state and would teach the model wrong patterns.

Criterion: a snapshot is a "copy" when its Dott counts per cell and vehicle
type are exactly the same as in the snapshot before. A run of at least 3
copies in a row means 30 minutes without a single change anywhere in the city.
Before 2026-11-27 this never happened (only a few single copies), so it is a
safe sign of a hanging feed and not of a quiet night.

Why raw files instead of load_data.iter_snapshots: iter_snapshots leaves out
the outages already listed in analysis/outages.csv. Then the snapshot before a
run could be missing and runs would be cut apart. So this script reads
data/st_gallen/*.csv directly and only compares the result with outages.csv at
the end, to print the runs that are not listed yet.

The script writes nothing. It prints finished CSV rows, which are copied by
hand to the end of analysis/outages.csv.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-04 and reviewed by the project team.
"""

import argparse
import csv
from collections import defaultdict

from load_data import DATA_DIR, load_outages

CITY = "st_gallen"
PROVIDER = "dott_st-gallen"
DEFAULT_SINCE = "2026-11-27"
REASON = "Dott St. Gallen positions not refreshed ({n} identical snapshots in a row)"


def read_rows(data_dir=DATA_DIR):
    """Yield every raw row of St. Gallen as a dict, oldest file first.

    Known outages are NOT left out (see the module docstring).
    """
    for path in sorted((data_dir / CITY).glob("*.csv")):
        with open(path, newline="") as file:
            yield from csv.DictReader(file)


def snapshot_counts(rows):
    """Return {timestamp: {(cell_id, vehicle_type_id): count}} for the Dott rows.

    Rows of other providers are ignored. Rows with the same timestamp, cell and
    vehicle type are added up.
    """
    snapshots = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row["provider_id"] != PROVIDER:
            continue
        key = (row["cell_id"], row["vehicle_type_id"])
        snapshots[row["timestamp"]][key] += int(row["count"])
    # Plain dicts, so that == compares only the counts and nothing is added by reading.
    return {timestamp: dict(cells) for timestamp, cells in snapshots.items()}


def stale_runs(snapshots, min_run=3):
    """Return (first_copy, last_copy, n) for each run of at least min_run copies.

    The timestamps are gone through in sorted order. A snapshot is a copy when
    its dict is exactly equal to the one of the snapshot before. The snapshot
    before the first copy is still a real update, so the run starts at the
    first copy. A run that is still going on at the end of the data counts too.
    """
    runs = []
    first_copy, last_copy, n = None, None, 0
    previous = None
    for timestamp in sorted(snapshots):
        current = snapshots[timestamp]
        if previous is not None and current == previous:
            if n == 0:
                first_copy = timestamp
            last_copy = timestamp
            n += 1
        else:
            # A real update ends the current run.
            if n >= min_run:
                runs.append((first_copy, last_copy, n))
            n = 0
        previous = current
    if n >= min_run:
        runs.append((first_copy, last_copy, n))
    return runs


def uncovered(runs, outages):
    """Return only the runs that do not lie completely inside one known outage.

    Like load_data.in_outage, both ends of an outage are inclusive. A run that
    is only partly inside an outage is kept.
    """
    return [(first, last, n) for first, last, n in runs
            if not any(start <= first and last <= end for start, end in outages)]


def main():
    """Print identical/all snapshots per day and the uncovered runs as CSV rows.

    Only days and runs from --since on are printed. Only prints and returns None.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", default=DEFAULT_SINCE,
                        help="first UTC day to report, e.g. 2026-11-27")
    args = parser.parse_args()

    snapshots = snapshot_counts(read_rows())
    timestamps = sorted(snapshots)

    # Per UTC day: how many snapshots are copies of the one before.
    total = defaultdict(int)
    identical = defaultdict(int)
    for previous, current in zip(timestamps, timestamps[1:]):
        day = current[:10]
        total[day] += 1
        if snapshots[current] == snapshots[previous]:
            identical[day] += 1
    print("identical snapshots / all (UTC day):")
    for day in sorted(total):
        if day >= args.since:
            print(f"  {day}: {identical[day]}/{total[day]}")

    runs = uncovered(stale_runs(snapshots), load_outages(CITY))
    runs = [run for run in runs if run[1][:10] >= args.since]
    if not runs:
        print("no new stale runs")
        return
    print("\nnew rows for analysis/outages.csv:")
    for first, last, n in runs:
        print(f"{CITY},{first},{last},{REASON.format(n=n)}")


if __name__ == "__main__":
    main()
