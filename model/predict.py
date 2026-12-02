"""Serve the trained scooter availability model to the app.

This is the stable interface the app team builds against: predict_cell(),
predict_grid() and model_report() keep their arguments and return values.
Inside, the trained model from model/train.py answers, a
HistGradientBoosting classifier that gives the probability (0..1) that at
least one rentable e-scooter stands in a 200-m cell in St. Gallen at a
given time. Only bikes were dropped, so vehicle="bike" raises ValueError.

predict.py never reads the raw snapshots in data/. Everything comes from
model/artifacts/ and, for three features, from the live sharedmobility.ch
feed, so the Streamlit Cloud deployment and the handed-in archive work
without the collected data.

Where each feature group comes from in the app (columns in the order of
info["features"], 15 columns, no weather):
  - hour, minute_of_day, weekday, is_weekend, lecture_period: from the
    requested time, with add_time_features() from model/build_dataset.py,
    so the minute counts too, not only the full hour.
  - lat, lon: the cell center, with add_coordinates() from build_dataset.py.
  - rate_cell, rate_nearby, recent_cell, recent_nearby, history_days: from
    model/artifacts/cell_state.csv (one row per cell, hour and workday or
    weekend), written by model/build_cell_state.py. These are the values
    the training would have computed for the day after the last stored day.
    A missing combination is NaN.
  - evening_count_cell, evening_count_nearby, evening_fleet: in training
    they come from the last snapshot between 18:00 and 22:00 the evening
    before. The app has no such snapshot, so it uses the CURRENT live state
    as a stand-in: scooters in the cell, in its 3x3 area and in the whole
    St. Gallen box, counted exactly like the collector counts them. Someone
    asking during the day about tomorrow therefore gets the state of now,
    not the state at 22:00 (see "Features in the app" in
    model/model_decisions.md).

The live state is fetched at most once per LIVE_CACHE_SECONDS and kept in
this module, so the up to 48 predict_cell() calls of a day curve trigger
only one request. If the live feed fails, the three evening features are
NaN and the model still gives a prediction, because HistGradientBoosting
handles NaN. That prediction is less reliable: in training the evening
features were only missing on the first collection day (0.24 % of rows).
The failure is cached as well, so a dead API does not slow down every
single call.

model_report() reads model/artifacts/model_scooter.json, the report that
python3 model/train.py --save writes.

AI citation: this file was generated with Claude Code (model Claude Opus 4.7,
Anthropic) on 2026-11-27 and reviewed by the project team. model_report() was
switched to the trained model's report with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02. The trained model, the feature computation and the
live state were built in with Claude Code (model Claude Opus 5.5, Anthropic)
on 2026-12-02.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent
ARTIFACTS_DIR = MODEL_DIR / "artifacts"
REPORT_FILE = ARTIFACTS_DIR / "model_scooter.json"
CELL_STATE_FILE = ARTIFACTS_DIR / "cell_state.csv"
LOCAL_TIME = ZoneInfo("Europe/Zurich")
VEHICLE_TYPES = ("scooter",)
CITY = "st_gallen"

# How long one live state is reused before the feed is asked again.
LIVE_CACHE_SECONDS = 10 * 60

STATE_FEATURES = ["rate_cell", "rate_nearby", "recent_cell", "recent_nearby", "history_days"]
EVENING_FEATURES = ["evening_count_cell", "evening_count_nearby", "evening_fleet"]

sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(PROJECT_DIR / "collector"))
from collect import CITIES, cell_id, count_vehicles, load_bikes  # noqa: E402
from build_baseline import classify_vehicle  # noqa: E402
from build_dataset import (  # noqa: E402
    _expand_to_neighbours,
    add_coordinates,
    add_time_features,
)
from train import load_model  # noqa: E402

# Module cache: the model, its info dict, the cell state and the report are
# read from disk once; "live" holds (fetched_at, counts or None).
_cache = {}


def _reset_cache():
    """Drop every cached artifact and the live state. Used by tests."""
    _cache.clear()


def _load_trained_model():
    """Return (model, info) from load_model(), loading them on first use."""
    if "model" not in _cache:
        _cache["model"] = load_model(ARTIFACTS_DIR)
    return _cache["model"]


def _load_cell_state():
    """Return the cell_state table, indexed by (cell_id, hour, is_weekend).

    Raises FileNotFoundError with a hint if build_cell_state.py has not run.
    """
    if "cell_state" not in _cache:
        if not CELL_STATE_FILE.exists():
            raise FileNotFoundError(
                f"Cell state not found: {CELL_STATE_FILE}. "
                "Build it first with: python3 model/build_cell_state.py"
            )
        state = pd.read_csv(CELL_STATE_FILE, dtype={"cell_id": str})
        _cache["cell_state"] = state.set_index(["cell_id", "hour", "is_weekend"])
    return _cache["cell_state"]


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


def _as_local(when):
    """Return the datetime in Europe/Zurich; a naive input is assumed local."""
    if when.tzinfo is None:
        return when.replace(tzinfo=LOCAL_TIME)
    return when.astimezone(LOCAL_TIME)


def _check_vehicle(vehicle):
    """Raise ValueError if vehicle is not one of the supported types."""
    if vehicle not in VEHICLE_TYPES:
        raise ValueError(f"vehicle must be one of {VEHICLE_TYPES}, got {vehicle!r}")


def _fetch_live_counts():
    """Return {cell_id: rentable scooters} for St. Gallen right now, or None.

    Counts like the collector: count_vehicles() over the St. Gallen box with
    provider and vehicle type, then only the types that classify_vehicle()
    calls "scooter". Any error of the feed or its fallback gives None, so
    the caller can fall back to NaN instead of crashing.
    """
    try:
        bikes, _, _ = load_bikes()
    except Exception as error:  # the feed and its fallback can fail in many ways
        print(f"Live state unavailable ({error}); evening features set to NaN")
        return None
    counts = count_vehicles(bikes, CITIES[CITY]["box"], detailed=True)
    per_cell = Counter()
    for (cell, _provider, vehicle_type), count in counts.items():
        if classify_vehicle(vehicle_type) == "scooter":
            per_cell[cell] += count
    return dict(per_cell)


def _live_counts():
    """Return the cached live counts (or None), fetching at most every 10 minutes."""
    fetched_at, counts = _cache.get("live", (None, None))
    if fetched_at is None or time.monotonic() - fetched_at > LIVE_CACHE_SECONDS:
        counts = _fetch_live_counts()
        # A failure (None) is cached too, so a dead API is asked only once.
        _cache["live"] = (time.monotonic(), counts)
    return counts


def _evening_features(cells, live):
    """Return a DataFrame with the three evening features for each of cells.

    live is {cell_id: scooters} or None. With None all three columns are NaN.
    Otherwise a cell without scooters counts 0, like in training, and the
    nearby count sums the 3x3 area with _expand_to_neighbours(), the same
    helper that build_dataset.py uses for evening_count_nearby.
    """
    frame = pd.DataFrame({"cell_id": cells})
    if live is None:
        for column in EVENING_FEATURES:
            frame[column] = np.nan
        return frame

    frame["evening_count_cell"] = frame["cell_id"].map(live).fillna(0).astype(float)
    if live:
        raw = pd.DataFrame({"cell_id": list(live), "count": list(live.values())})
        raw["time"] = 0  # one snapshot only; the helper expects a time column
        raw[["row", "col"]] = raw["cell_id"].str.split("_", expand=True).astype(int)
        nearby = _expand_to_neighbours(raw, keep_counts=True).groupby("cell_id")["count"].sum()
    else:
        nearby = pd.Series(dtype=float)
    frame["evening_count_nearby"] = frame["cell_id"].map(nearby).fillna(0).astype(float)
    frame["evening_fleet"] = float(sum(live.values()))
    return frame


def _feature_frame(cells, when_local):
    """Return the model input for the given cells at when_local.

    The columns are exactly info["features"], in that order, because the
    model was fitted on a DataFrame with this column order.
    """
    _, info = _load_trained_model()
    frame = pd.DataFrame({"cell_id": cells})
    # One tz-aware time for every row, so the .dt accessors below work.
    frame["time"] = pd.Timestamp(when_local)

    # Time and position: the same functions as in the training table.
    frame = add_time_features(frame)
    frame = add_coordinates(frame)

    # History rates for this hour and weekday type; missing -> NaN.
    state = _load_cell_state()
    keys = pd.MultiIndex.from_arrays(
        [frame["cell_id"], frame["hour"].astype(int), frame["is_weekend"].astype(int)]
    )
    for column in STATE_FEATURES:
        frame[column] = state[column].reindex(keys).to_numpy()

    # Live state as a stand-in for the evening before.
    evening = _evening_features(cells, _live_counts())
    for column in EVENING_FEATURES:
        frame[column] = evening[column].to_numpy()

    return frame[info["features"]]


def _predict(cells, when):
    """Return an array with one probability per cell, from one predict_proba call."""
    model, _ = _load_trained_model()
    features = _feature_frame(cells, _as_local(when))
    # Column 1 is the probability of class 1 (at least one scooter).
    return model.predict_proba(features)[:, 1]


def predict_cell(lat, lon, when, vehicle="scooter"):
    """Return the probability (0..1) that at least one scooter stands in the cell.

    lat, lon: a position in St. Gallen; the containing 200-m grid cell is used.
    when:     a datetime in Europe/Zurich (naive is treated as local).
    vehicle:  only "scooter"; anything else raises ValueError.

    Cells the model does not know (not in info["cells"]) return 0.0.
    """
    _check_vehicle(vehicle)
    _, info = _load_trained_model()
    cell = cell_id(lat, lon)
    if cell not in set(info["cells"]):
        return 0.0
    return float(_predict([cell], when)[0])


def predict_grid(when, vehicle="scooter"):
    """Return one probability per known cell as a DataFrame.

    Columns: cell_id, lat, lon, probability.
    The frame covers exactly the cells in info["cells"], the cells the model
    was trained on, and is computed in a single predict_proba call.
    """
    _check_vehicle(vehicle)
    _, info = _load_trained_model()
    cells = list(info["cells"])
    grid = add_coordinates(pd.DataFrame({"cell_id": cells}))
    grid["probability"] = _predict(cells, when)
    return grid[["cell_id", "lat", "lon", "probability"]].reset_index(drop=True)


def model_report():
    """Return the report of the trained scooter model as a dict.

    The content is read from model/artifacts/model_scooter.json, so all
    numbers come from the last run of python3 model/train.py --save.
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
