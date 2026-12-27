#!/usr/bin/env python3
"""Train and evaluate an Eagles pre-snap run/pass model with a chronological holdout."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "eagles_offense_plays.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

# All predictors are available before the snap. No yards gained, EPA,
# success, pass outcome, or other post-play fields are used.
FEATURES = [
    "down",
    "ydstogo",
    "yardline_100",
    "qtr",
    "game_seconds_remaining",
    "score_differential",
    "shotgun",
    "no_huddle",
    "goal_to_go",
]
TARGET = "is_pass"
TRAIN_THROUGH_SEASON = 2024
TEST_SEASON = 2025


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Run prepare_data.py first: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, low_memory=False)
    required = ["season", "play_type"] + FEATURES
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Keep ordinary offensive run/pass plays. Kickoffs, punts, kneels,
    # spikes, and other special play types are outside this first model.
    data = data[data["play_type"].isin(["pass", "run"])].copy()
    data[TARGET] = (data["play_type"] == "pass").astype(int)

    for column in FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Boolean-like indicators become numeric, and invalid rows are removed
    # only if the target or season is missing. Feature gaps are imputed.
    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data = data.dropna(subset=["season", TARGET])
    data["season"] = data["season"].astype(int)
    data = data.sort_values(["season", "game_id", "play_id"]).reset_index(drop=True)

    train = data[data["season"] <= TRAIN_THROUGH_SEASON].copy()
    test = data[data["season"] == TEST_SEASON].copy()
    if train.empty or test.empty:
        available = sorted(data["season"].unique().tolist())
        raise ValueError(
            f"Need training seasons through {TRAIN_THROUGH_SEASON} and "
            f"a {TEST_SEASON} holdout. Available seasons: {available}"
        )
    if train[TARGET].nunique() < 2 or test[TARGET].nunique() < 2:
        raise ValueError("Training and test sets must each contain runs and passes.")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    model.fit(train[FEATURES], train[TARGET])

    probabilities = model.predict_proba(test[FEATURES])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    majority_class = int(train[TARGET].mode().iloc[0])
    baseline_predictions = [majority_class] * len(test)

    metrics = {
        "model": "LogisticRegression",
        "target": "pass (1) vs run (0)",
        "train_seasons": f"2016-{TRAIN_THROUGH_SEASON}",
        "test_season": TEST_SEASON,
        "train_plays": int(len(train)),
        "test_plays": int(len(test)),
        "features": FEATURES,
        "train_pass_rate": round(float(train[TARGET].mean()), 4),
        "test_pass_rate": round(float(test[TARGET].mean()), 4),
        "majority_baseline_class": "pass" if majority_class else "run",
        "majority_baseline_accuracy": round(
            float(accuracy_score(test[TARGET], baseline_predictions)), 4
        ),
        "accuracy": round(float(accuracy_score(test[TARGET], predictions)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(test[TARGET], predictions)), 4
        ),
        "precision_pass": round(
            float(precision_score(test[TARGET], predictions, zero_division=0)), 4
        ),
        "recall_pass": round(
            float(recall_score(test[TARGET], predictions, zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(test[TARGET], probabilities)), 4),
        "brier_score": round(float(brier_score_loss(test[TARGET], probabilities)), 4),
        "confusion_matrix_labels": ["actual_run", "actual_pass"],
        "confusion_matrix": confusion_matrix(test[TARGET], predictions).tolist(),
        "note": (
            "Chronological holdout: trained on seasons through 2024 and tested on 2025. "
            "2026 is excluded because it may be incomplete. This is an independent "
            "research baseline, not a validated NFL play-calling system."
        ),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "run_pass_model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    display_columns = ["season", "game_id", "play_id", "play_type", "down", "ydstogo", "posteam_score", "defteam_score"]
    prediction_output = test[[column for column in display_columns if column in test.columns]].copy()
    prediction_output["predicted_play"] = [
        "pass" if value else "run" for value in predictions
    ]
    prediction_output["predicted_pass_probability"] = probabilities.round(4)
    prediction_output.to_csv(REPORTS / "run_pass_model_predictions.csv", index=False)

    coefficients = model.named_steps["classifier"].coef_[0]
    pd.DataFrame({
        "feature": FEATURES,
        "coefficient": coefficients,
        "absolute_coefficient": abs(coefficients),
    }).sort_values("absolute_coefficient", ascending=False).to_csv(
        REPORTS / "run_pass_model_coefficients.csv", index=False
    )
    joblib.dump(model, MODELS / "eagles_run_pass_logistic.joblib")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
