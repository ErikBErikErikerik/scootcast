"""Serve the current prediction model to the app.

This is the stable interface the app team builds against: the same three
functions keep working when the real ML model replaces the baseline inside.
Only the artifact in model/artifacts/ is read, never the raw snapshots in
data/, so the Streamlit Cloud deployment and the handed-in archive work
without the collected data.

The baseline artifact is produced by model/build_baseline.py. It stores, for
every cell that ever held a vehicle, the share of past snapshots in which it
held at least one rentable vehicle, grouped by vehicle type, workday/weekend
and hour of day.

model_report() instead reads the report of the trained scooter model,
model/artifacts/model_scooter.json, which model/train.py --save writes.

AI citation: this file was generated with Claude Code (model Claude Opus 4.7,
Anthropic) on 2026-11-27 and reviewed by the project team. model_report() was
switched to the trained model's report with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02.
"""

import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent
ARTIFACTS_DIR = MODEL_DIR / "artifacts"
BASELINE_FILE = ARTIFACTS_DIR / "baseline.csv"
REPORT_FILE = ARTIFACTS_DIR / "model_scooter.json"
LOCAL_TIME = ZoneInfo("Europe/Zurich")
VEHICLE_TYPES = ("scooter", "bike")

sys.path.insert(0, str(PROJECT_DIR / "collector"))
from collect import cell_center, cell_id  # noqa: E402

_cache = {}


def _load_baseline():
    """Return the baseline DataFrame, loading it from disk on first use."""
    if "baseline" not in _cache:
        _cache["baseline"] = pd.read_csv(BASELINE_FILE)
    return _cache["baseline"]


def _load_report():
    """Return the trained model's report dict, loading it from disk on first use.

    Raises FileNotFoundError with a hint on how to create the file if
    model_scooter.json does not exist yet.
    """
    if "report" not in _cache:
        if not REPORT_FILE.exists():
            raise FileNotFoundError(
                f"Model report not found: {REPORT_FILE}. "
                "Train and save the model first with: python3 model/train.py --save"
            )
        with open(REPORT_FILE) as file:
            _cache["report"] = json.load(file)
    return _cache["report"]


def _reset_cache():
    """Drop the cached artifact so the next call reloads it. Used by tests."""
    _cache.clear()


def _as_local(when):
    """Return the datetime in Europe/Zurich; a naive input is assumed local."""
    if when.tzinfo is None:
        return when.replace(tzinfo=LOCAL_TIME)
    return when.astimezone(LOCAL_TIME)


def _check_vehicle(vehicle):
    """Raise ValueError if vehicle is not one of the supported types."""
    if vehicle not in VEHICLE_TYPES:
        raise ValueError(f"vehicle must be one of {VEHICLE_TYPES}, got {vehicle!r}")


def predict_cell(lat, lon, when, vehicle="scooter"):
    """Return the probability (0..1) that at least one vehicle stands in the cell.

    lat, lon: a position in St. Gallen; the containing 200-m grid cell is used.
    when:     a datetime in Europe/Zurich (naive is treated as local).
    vehicle:  "scooter" or "bike".

    Unknown cells and segments without any history return 0.0.
    """
    _check_vehicle(vehicle)
    when_local = _as_local(when)
    cell = cell_id(lat, lon)
    is_weekend = int(when_local.weekday() >= 5)
    hour = when_local.hour

    baseline = _load_baseline()
    match = baseline[
        (baseline["cell_id"] == cell)
        & (baseline["vehicle"] == vehicle)
        & (baseline["is_weekend"] == is_weekend)
        & (baseline["hour"] == hour)
    ]
    if match.empty:
        return 0.0
    return float(match["probability"].iloc[0])


def predict_grid(when, vehicle="scooter"):
    """Return one probability per known cell as a DataFrame.

    Columns: cell_id, lat, lon, probability.
    The frame covers every cell that has ever held a vehicle in the data;
    cells without history for this segment get probability 0.
    """
    _check_vehicle(vehicle)
    when_local = _as_local(when)
    is_weekend = int(when_local.weekday() >= 5)
    hour = when_local.hour

    baseline = _load_baseline()
    known_cells = pd.DataFrame({"cell_id": baseline["cell_id"].unique()})
    segment = baseline[
        (baseline["vehicle"] == vehicle)
        & (baseline["is_weekend"] == is_weekend)
        & (baseline["hour"] == hour)
    ][["cell_id", "probability"]]

    grid = known_cells.merge(segment, on="cell_id", how="left")
    grid["probability"] = grid["probability"].fillna(0.0)
    centers = [cell_center(cell) for cell in grid["cell_id"]]
    grid["lat"] = [lat for lat, _ in centers]
    grid["lon"] = [lon for _, lon in centers]
    return grid[["cell_id", "lat", "lon", "probability"]].reset_index(drop=True)


def model_report():
    """Return the report of the trained scooter model as a dict.

    The content is read from model/artifacts/model_scooter.json, so all
    numbers come from the last run of python3 model/train.py --save, not from
    the placeholder baseline that predict_cell() and predict_grid() still use.
    Keys include, among others:

    name, description       title and one-paragraph summary of the model
    n_cells, cells          number of 200-m cells the model covers, and their ids
    segments                how the evaluation is split into segments
    rows                    row counts of the training and evaluation sets
    metrics                 scores of the model and the baselines per segment
    per_day                 scores per evaluation day
    ablation_with_weather   the same scores for the variant with weather features

    Used by the Streamlit model page; train.py may add new keys freely.
    Raises FileNotFoundError if the model has not been saved yet.
    """
    return dict(_load_report())
