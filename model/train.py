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

Usage:
    python3 model/train.py

AI citation: this file was generated with Claude Code (model Claude Sonnet
5.5, Anthropic) on 2026-12-01 and reviewed by Moritz.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


def main():
    """Load the data, split by day and print the results with and without weather."""
    df = load_training_table("scooter")
    train, test = split_by_day(df)
    print(f"train rows: {len(train):_}, test rows: {len(test):_}")

    without_weather = [f for f in FEATURES if f not in WEATHER]
    for label, features in (
        ("with weather", FEATURES),
        ("without weather (ablation)", without_weather),
    ):
        print(f"\n=== {label}: {len(features)} features ===")
        print(run_experiment(features, train, test).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
