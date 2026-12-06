"""Train and evaluate the availability models against the baselines.

Goal: predict `available` (is at least one scooter in this 200-m cell at this
time?) for tomorrow, as a probability between 0 and 1. Part 1 of this file
trains two models, compares them honestly with the baselines from
model/build_dataset.py and checks whether the weather features help
(ablation: the same training once more without them).

Data and split: the training table comes from load_training_table("scooter").
split_by_day() puts every day before 2026-11-21 into train and every day from
2026-11-21 onward into test. The split is by day, never random, because all
cells of one day share the same fleet size, weather and nightly Dott
redistribution; a random row split would leak the day into the test set.

Features: FEATURES_A + FEATURES_B from build_dataset.py (time, cell position,
historical rates, weather, evening fleet). Every one of them is known at the
forecast moment, which is 22:00 on the evening before the predicted day.

Never used as a feature:
  - everything in BASELINES: baseline_evening is learned from exactly the
    training rows, so using it would flatter the model;
  - everything in TARGETS: that is the answer itself;
  - time, cell_id, vehicle: identifiers, not predictors.

Evaluation: only test rows where baseline_week, rate_cell, baseline_evening
and available are all present, so the numbers match model/build_dataset.py.
Metrics per segment (workday, weekend, commute): Brier score, Brier Skill
Score against the constant and against baseline_evening, false-alarm rate,
mean prediction and actual share.

Final model (part 2): the data is cut at EVAL_END (2026-12-05) so that the
numbers stay frozen for README, model page and video. The model with the
lowest workday Brier score on the split (features without weather,
MODEL_FEATURES) is chosen. Only with --save it is trained once more on all
days up to EVAL_END and saved to model/artifacts/ as model_scooter.joblib,
together with model_scooter.json (name, description, feature order, data
range, row counts, cell list, sklearn version, the metrics from the split and the
per-day table). Without --save nothing is written, so a test run cannot
overwrite the saved model. The metrics always come from the split: a model
cannot be measured honestly on days it has seen. load_model() reads both
files back; model_report() in model/predict.py reads the JSON.

Usage:
    python model/train.py          # evaluate and print only
    python model/train.py --save   # evaluate, print and save the model

AI citation: this file was generated with Claude Code (models Claude Sonnet
5.5 and Claude Opus 5.5, Anthropic) on 2026-12-01, 2026-12-02 and
2026-12-06 and reviewed by Moritz.
"""

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR))
from build_dataset import (  # noqa: E402
    FEATURES_A,
    FEATURES_B,
    SPLIT_DATE,
    _brier,
    _false_alarm_rate,
    load_training_table,
    split_by_day,
)

# The one target we train: is at least one scooter in the cell?
# (available_nearby is only a side target, see model/model_decisions.md.)
TARGET = "available"

# Every column the model may look at. BASELINES, TARGETS, time, cell_id and
# vehicle are deliberately not in here (see the module docstring).
FEATURES = FEATURES_A + FEATURES_B

# The two weather columns that the ablation takes away.
WEATHER = ["temperature_c", "precipitation_mm"]

# Fixed seed so that every run gives the same numbers.
RANDOM_STATE = 42

# Commuter window: 07:00 to 08:59 local time on workdays.
COMMUTE_HOURS = (7, 8)

# A row is only used for the comparison if all of these columns are present,
# so models and baselines are scored on exactly the same rows.
COMPARISON_COLUMNS = ["baseline_week", "rate_cell", "baseline_evening", TARGET]

# Model-free references that are scored with the same function as the models.
BASELINE_COLUMNS = ["baseline_evening", "rate_cell"]

# Features of the final model: without weather (Erik's decision of 2026-12-01,
# based on the ablation, see model/model_decisions.md). 15 columns, and this
# order is the order the saved model expects.
MODEL_FEATURES = [f for f in FEATURES if f not in WEATHER]

# Last day that is used at all. Freezes the numbers: test runs from the split
# date up to and including this day, and the final model sees no later day.
# Erik's decision of 2026-12-02: the last run is on Sunday 2026-12-06, when
# 2026-12-05 is complete in the data.
EVAL_END = date(2026, 12, 5)

# Where the final model and its description are written.
ARTIFACTS_DIR = MODEL_DIR / "artifacts"
MODEL_FILE = "model_scooter.joblib"
INFO_FILE = "model_scooter.json"

# Rows and columns of the result tables that go into the JSON file.
# mean_pred and actual let the model page show that the forecasts are right
# on average (mean_pred close to actual).
REPORT_MODELS = ["hist_gradient_boosting", "logistic_regression", "baseline_evening"]
REPORT_COLUMNS = [
    "model",
    "segment",
    "n",
    "brier",
    "bss_constant",
    "bss_evening",
    "false_alarm",
    "mean_pred",
    "actual",
]

# Texts for the model page, so that nobody has to write them by hand.
REPORT_NAME = "ScootCast scooter availability model"
MODEL_LABELS = {
    "hist_gradient_boosting": "HistGradientBoosting classifier",
    "logistic_regression": "Logistic regression",
}
# The rest of the description sentence (Erik's wording); the model label from
# MODEL_LABELS goes in front, so the sentence stays right if the other model wins.
DESCRIPTION_TAIL = (
    " that predicts at 22:00 the evening before whether at least one e-scooter"
    " will be in a 200 m cell in St. Gallen at a given time tomorrow. Weather"
    " was tested and improved the forecast only slightly (about 1 %) in our"
    " November data, so the simpler model without weather is used."
)
# Display names of the segments in evaluate(). "commute" means the hours 7
# and 8 (COMMUTE_HOURS), so 7:00 to 8:59.
SEGMENT_LABELS = {
    "workday": "Workdays",
    "weekend": "Weekends",
    "commute": "Workday commute (7:00 to 9:00)",
}


def make_models():
    """Return a dict {name: unfitted model} with the two models of part 1.

    logistic_regression: a Pipeline. The imputer fills missing values with the
    column mean and adds a 0/1 "was missing" column for every column that has
    gaps; the scaler puts all columns on a similar scale (logistic regression
    needs that); then the regression itself.
    hist_gradient_boosting: a boosted decision-tree ensemble. It handles
    missing values on its own, so it needs no imputer.
    Both use default settings (no tuning in part 1) and a fixed random_state.
    """
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(add_indicator=True)),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }


def comparison_rows(test):
    """Return the test rows on which models and baselines are compared.

    Keeps only rows where baseline_week, rate_cell, baseline_evening and the
    target are all present, exactly like _evaluate_block() in build_dataset.py.
    Otherwise one baseline would be scored on more rows than another and the
    Brier scores would not be comparable.
    """
    return test.dropna(subset=COMPARISON_COLUMNS).reset_index(drop=True)


def _skill(brier, brier_reference):
    """Return 1 - brier / brier_reference, or nan if the reference is perfect (0)."""
    if brier_reference <= 0:
        return float("nan")
    return 1.0 - brier / brier_reference


def score(y, p, constant, brier_evening):
    """Return the metrics for one prediction p against the true values y.

    y: 0/1 array of what really happened; p: predicted probabilities.
    constant: training mean of the target, used as the "know-nothing" forecast.
    brier_evening: Brier score of baseline_evening on the same rows.
    Brier Skill Score = 1 - brier_model / brier_reference; positive means
    better than the reference (nan if the reference has Brier 0, like in
    build_dataset.py). false_alarm is the share of rows where the
    forecast is >= 0.7 but no vehicle was there.
    """
    brier = _brier(y, p)
    brier_constant = _brier(y, np.full(len(y), constant))
    return {
        "brier": brier,
        "bss_constant": _skill(brier, brier_constant),
        "bss_evening": _skill(brier, brier_evening),
        "false_alarm": _false_alarm_rate(y, p),
        "mean_pred": float(np.mean(p)),
        "actual": float(np.mean(y)),
    }


def evaluate(name, p, rows, train):
    """Score predictions p for the comparison rows, one dict per segment.

    Segments: workday (is_weekend 0), weekend (is_weekend 1) and commute
    (workday with hour in COMMUTE_HOURS). p must have one value per row of
    `rows`, in the same order. The constant is the training mean of the target
    per is_weekend, like in build_dataset.py.
    """
    p = np.asarray(p)
    is_weekend = rows["is_weekend"].to_numpy()
    segments = {
        "workday": is_weekend == 0,
        "weekend": is_weekend == 1,
        "commute": (is_weekend == 0) & rows["hour"].isin(COMMUTE_HOURS).to_numpy(),
    }
    result = []
    for segment, mask in segments.items():
        if not mask.any():
            continue
        y = rows.loc[mask, TARGET].to_numpy()
        # The commute window is a part of the workday, so it shares its constant.
        weekend_flag = 1 if segment == "weekend" else 0
        constant = float(train.loc[train["is_weekend"] == weekend_flag, TARGET].mean())
        brier_evening = _brier(y, rows.loc[mask, "baseline_evening"].to_numpy())
        row = {"model": name, "segment": segment, "n": int(mask.sum())}
        row.update(score(y, p[mask], constant, brier_evening))
        result.append(row)
    return result


def run_experiment(features, train, test):
    """Train both models on `features` and score them and the baselines.

    Returns one DataFrame with a row per (model or baseline, segment). The
    models are fitted on train only and predict the comparison rows of test;
    predict_proba(...)[:, 1] is the probability of available = 1.
    """
    rows = comparison_rows(test)
    results = []
    for name, model in make_models().items():
        model.fit(train[features], train[TARGET])
        p = model.predict_proba(rows[features])[:, 1]
        results += evaluate(name, p, rows, train)
    for column in BASELINE_COLUMNS:
        results += evaluate(column, rows[column].to_numpy(), rows, train)
    return pd.DataFrame(results)


def limit_to_eval_end(df):
    """Return only the rows up to and including EVAL_END (local date).

    Called right after loading, so later days never reach the split, the
    metrics or the final model. Before EVAL_END this changes nothing.
    """
    return df[df["time"].dt.date <= EVAL_END].reset_index(drop=True)


def choose_best(results):
    """Return the name of the model with the lowest workday Brier score.

    Only names from make_models() count, never a baseline: we have to ship a
    trained model, even if a baseline happened to score better.
    """
    is_model = results["model"].isin(list(make_models()))
    workday = results["segment"] == "workday"
    best = results[is_model & workday].sort_values("brier").iloc[0]
    return str(best["model"])


def fit_model(name, features, data):
    """Return a fresh model `name` from make_models(), trained on `data`.

    A new, unfitted model is used on purpose (and not one from
    run_experiment), so it is clear which data the saved model has seen.
    """
    model = make_models()[name]
    model.fit(data[features], data[TARGET])
    return model


def _report(results):
    """Return the REPORT_MODELS rows and REPORT_COLUMNS as plain JSON values.

    to_json turns numpy numbers into normal numbers and NaN into null, which
    json.dump cannot do on its own.
    """
    table = results[results["model"].isin(REPORT_MODELS)][REPORT_COLUMNS]
    return json.loads(table.to_json(orient="records"))


def _workday_brier(results, name):
    """Return the workday Brier score of model or baseline `name`."""
    row = results[(results["model"] == name) & (results["segment"] == "workday")]
    return float(row["brier"].iloc[0])


def build_info(name, results_main, results_ablation, data, per_day, rows):
    """Return the dict that is written to model_scooter.json.

    results_main: result table with MODEL_FEATURES (the chosen setup);
    results_ablation: the same with weather; data: all rows the final model
    is trained on, which gives train_from, train_to and n_cells;
    per_day: the table from per_day_table(); rows: dict with the row counts
    {"train", "test", "compared", "final_model"}.
    "cells" lists the cells of the training table, i.e. the cells the model
    knows (cells above the 10 % threshold, see model/model_decisions.md), and
    n_cells is their number. model/predict.py builds on this list, so that
    model and app use the same cells.
    n_days counts the days that really have data after the outage filter;
    train_from..train_to is only the span.
    """
    days = data["time"].dt.date
    train_from = days.min().isoformat()
    train_to = days.max().isoformat()
    beats = _workday_brier(results_main, name) < _workday_brier(
        results_main, "baseline_evening"
    )
    return {
        "name": REPORT_NAME,
        "description": MODEL_LABELS[name] + DESCRIPTION_TAIL,
        "segments": dict(SEGMENT_LABELS),
        "model": name,
        "target": TARGET,
        "features": list(MODEL_FEATURES),
        "weather_used": any(f in WEATHER for f in MODEL_FEATURES),
        "sklearn_version": sklearn.__version__,
        "trained_on": f"all days {train_from} to {train_to}",
        "train_from": train_from,
        "train_to": train_to,
        "eval_split_date": SPLIT_DATE.isoformat(),
        "eval_end": EVAL_END.isoformat(),
        "trained_at": datetime.now(ZoneInfo("Europe/Zurich")).isoformat(
            timespec="seconds"
        ),
        "random_state": RANDOM_STATE,
        "rows": {key: int(value) for key, value in rows.items()},
        "n_cells": int(data["cell_id"].nunique()),
        # Days with at least one snapshot. Outage days are already missing in
        # data (build_dataset reads via iter_snapshots), so they do not count.
        "n_days": int(days.nunique()),
        # Sorted, so that every run writes the same order (stable git diff).
        "cells": sorted(str(cell) for cell in data["cell_id"].unique()),
        "beats_baseline_evening": bool(beats),
        "metrics": _report(results_main),
        "ablation_with_weather": _report(results_ablation),
        # Same trick as in _report(): to_json makes plain numbers and booleans.
        "per_day": json.loads(per_day.to_json(orient="records")),
    }


def save_model(model, info, artifacts_dir=ARTIFACTS_DIR):
    """Write the model (joblib) and its description (JSON) to artifacts_dir.

    Returns (model_path, info_path). The folder is created if it is missing.
    """
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / MODEL_FILE
    info_path = artifacts_dir / INFO_FILE
    joblib.dump(model, model_path)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    return model_path, info_path


def load_model(artifacts_dir=ARTIFACTS_DIR):
    """Read the saved model and its description back. Returns (model, info).

    The model only loads safely with the scikit-learn version in
    info["sklearn_version"], which is why requirements.txt pins it.
    """
    artifacts_dir = Path(artifacts_dir)
    model = joblib.load(artifacts_dir / MODEL_FILE)
    with open(artifacts_dir / INFO_FILE, encoding="utf-8") as f:
        info = json.load(f)
    return model, info


def per_day_table(name, features, train, test):
    """Return one row per test workday: Brier of model `name` vs. baseline_evening.

    Optional check for the Q&A: if the model is better on every single day,
    its lead is not luck on a few days. The model is trained on train only,
    like in run_experiment. Always printed; with --save it also goes into
    the JSON as "per_day".
    """
    model = fit_model(name, features, train)
    rows = comparison_rows(test)
    rows = rows[rows["is_weekend"] == 0].reset_index(drop=True)
    rows["p"] = model.predict_proba(rows[features])[:, 1]
    rows["day"] = rows["time"].dt.date
    table = []
    for day, block in rows.groupby("day"):
        y = block[TARGET].to_numpy()
        brier_model = _brier(y, block["p"].to_numpy())
        brier_evening = _brier(y, block["baseline_evening"].to_numpy())
        table.append(
            {
                "day": day.isoformat(),
                "n": len(block),
                "brier_model": brier_model,
                "brier_evening": brier_evening,
                "model_better": brier_model < brier_evening,
            }
        )
    return pd.DataFrame(table)


def parse_args(argv=None):
    """Read the command-line options and return them as `args`.

    argv=None means the real command line (sys.argv); tests pass a list such
    as ["--save"] instead. --save uses action="store_true": False without the
    option, True with it.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--save",
        action="store_true",
        help="train the final model on all days up to EVAL_END and write it "
        "to model/artifacts/ (without it, the script only evaluates)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Evaluate on the split; with --save also train the final model and save it."""
    args = parse_args(argv)

    data = load_training_table("scooter")
    # Print the data range before cutting, so an outdated table shows at once.
    last_day = data["time"].dt.date.max()
    print(f"data up to {last_day}")
    if last_day > EVAL_END:
        print(f"cut at EVAL_END {EVAL_END}")
    data = limit_to_eval_end(data)

    train, test = split_by_day(data)
    print(f"train rows: {len(train):_}, test rows: {len(test):_} (up to {EVAL_END})")

    print(f"\n=== without weather (chosen setup): {len(MODEL_FEATURES)} features ===")
    results_main = run_experiment(MODEL_FEATURES, train, test)
    print(results_main.round(4).to_string(index=False))

    print(f"\n=== with weather (ablation): {len(FEATURES)} features ===")
    results_ablation = run_experiment(FEATURES, train, test)
    print(results_ablation.round(4).to_string(index=False))

    name = choose_best(results_main)
    print(f"\nchosen model: {name} (lowest workday Brier without weather)")

    print(f"\n=== {name} vs. baseline_evening per test workday ===")
    days = per_day_table(name, MODEL_FEATURES, train, test)
    print(days.round(4).to_string(index=False))
    print(f"{name} better on {int(days['model_better'].sum())} of {len(days)} days")

    if not args.save:
        print("\nnot saved (run with --save to write model/artifacts/)")
        return

    # Final model: same setup, but trained on all days up to EVAL_END.
    final = fit_model(name, MODEL_FEATURES, data)
    rows = {
        "train": len(train),
        "test": len(test),
        "compared": len(comparison_rows(test)),
        "final_model": len(data),
    }
    info = build_info(name, results_main, results_ablation, data, days, rows)
    model_path, info_path = save_model(final, info)
    size_mb = model_path.stat().st_size / 1_000_000
    print(f"\nsaved {model_path.name} ({size_mb:.2f} MB) and {info_path.name}")
    print(f"trained on {info['trained_on']}, beats baseline_evening: "
          f"{info['beats_baseline_evening']}")
    if size_mb > 5:
        print("warning: model file is larger than 5 MB")


if __name__ == "__main__":
    main()
