#!/usr/bin/env python3
"""Train a pre-snap model of opponents' run/pass choices against Dallas."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "cowboys_defense_plays.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

NUMERIC_FEATURES = [
    "down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
    "score_differential", "shotgun", "no_huddle", "goal_to_go",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "week", "temp", "wind",
]
CATEGORICAL_FEATURES = [
    "posteam", "posteam_type", "roof", "surface", "game_half", "season_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "is_pass"
VALIDATION_SEASON = 2024
TEST_SEASON = 2025


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore", min_frequency=15, sparse_output=False
        )),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("preprocess", make_preprocessor(True)),
            ("classifier", LogisticRegression(max_iter=2500, C=0.5, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("preprocess", make_preprocessor(False)),
            ("classifier", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=10, max_features="sqrt",
                class_weight="balanced_subsample", random_state=42, n_jobs=-1,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("preprocess", make_preprocessor(False)),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=250, max_leaf_nodes=15,
                min_samples_leaf=35, l2_regularization=3.0, random_state=42,
            )),
        ]),
    }


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    best_threshold, best_accuracy = 0.5, -1.0
    for threshold in np.arange(0.35, 0.651, 0.01):
        predicted = (probabilities >= threshold).astype(int)
        score = accuracy_score(y_true, predicted)
        if score > best_accuracy:
            best_threshold, best_accuracy = float(threshold), float(score)
    return best_threshold, best_accuracy


def metrics_for(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = (probabilities >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, predicted)), 4),
        "precision_pass": round(float(precision_score(y_true, predicted, zero_division=0)), 4),
        "recall_pass": round(float(recall_score(y_true, predicted, zero_division=0)), 4),
        "f1_pass": round(float(f1_score(y_true, predicted, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probabilities)), 4),
        "confusion_matrix_labels": ["actual_run", "actual_pass"],
        "confusion_matrix": confusion_matrix(y_true, predicted).tolist(),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Run prepare_data.py first: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, low_memory=False)
    required = ["season", "game_id", "play_id", "play_type"] + FEATURES
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # This file is intended to contain plays faced by Dallas. Verify that
    # assumption rather than accidentally training on other defenses.
    if "defteam" in data.columns:
        data = data[data["defteam"].astype(str).str.upper() == "DAL"].copy()

    data = data[data["play_type"].isin(["pass", "run"])].copy()
    data[TARGET] = (data["play_type"] == "pass").astype(int)
    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data = data.dropna(subset=["season"])
    data["season"] = data["season"].astype(int)

    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].replace("", np.nan).astype("object")

    data = data.sort_values(["season", "game_id", "play_id"]).reset_index(drop=True)
    train = data[data["season"] < VALIDATION_SEASON].copy()
    validation = data[data["season"] == VALIDATION_SEASON].copy()
    development = data[data["season"] <= VALIDATION_SEASON].copy()
    test = data[data["season"] == TEST_SEASON].copy()

    if any(part.empty for part in [train, validation, development, test]):
        available = sorted(data["season"].unique().tolist())
        raise ValueError(
            "Need seasons before 2024, 2024 validation, and 2025 test. "
            f"Available seasons: {available}"
        )
    if any(part[TARGET].nunique() < 2 for part in [train, validation, development, test]):
        raise ValueError("Every chronological split must contain both runs and passes.")

    # Choose algorithm and threshold using 2024 validation data only.
    validation_results: dict[str, dict] = {}
    candidates: dict[str, tuple[float, float]] = {}
    for name, model in build_models().items():
        model.fit(train[FEATURES], train[TARGET])
        probabilities = model.predict_proba(validation[FEATURES])[:, 1]
        threshold, tuned_accuracy = choose_threshold(validation[TARGET], probabilities)
        validation_results[name] = {
            "accuracy_at_0_50": round(float(accuracy_score(
                validation[TARGET], (probabilities >= 0.5).astype(int)
            )), 4),
            "selected_threshold": round(threshold, 2),
            "accuracy_at_selected_threshold": round(tuned_accuracy, 4),
            "roc_auc": round(float(roc_auc_score(validation[TARGET], probabilities)), 4),
        }
        candidates[name] = (tuned_accuracy, threshold)

    selected_name = max(candidates, key=lambda name: candidates[name][0])
    selected_threshold = candidates[selected_name][1]

    final_model = build_models()[selected_name]
    final_model.fit(development[FEATURES], development[TARGET])
    test_probabilities = final_model.predict_proba(test[FEATURES])[:, 1]
    test_metrics = metrics_for(test[TARGET], test_probabilities, selected_threshold)

    majority_class = int(development[TARGET].mode().iloc[0])
    majority_accuracy = float(accuracy_score(
        test[TARGET], np.full(len(test), majority_class)
    ))

    # Simple nine-feature logistic reference, evaluated on the same 2025 games.
    base_features = [
        "down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
        "score_differential", "shotgun", "no_huddle", "goal_to_go",
    ]
    baseline_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    baseline_model.fit(development[base_features], development[TARGET])
    baseline_probabilities = baseline_model.predict_proba(test[base_features])[:, 1]
    baseline_accuracy = float(accuracy_score(
        test[TARGET], (baseline_probabilities >= 0.5).astype(int)
    ))

    report = {
        "task": "Predict whether an offense runs or passes on a scrimmage play against Dallas.",
        "defense_team": "DAL",
        "selected_model": selected_name,
        "selected_threshold": round(float(selected_threshold), 2),
        "training_seasons": "2016-2023",
        "validation_season": VALIDATION_SEASON,
        "final_test_season": TEST_SEASON,
        "training_plays": int(len(train)),
        "validation_plays": int(len(validation)),
        "final_fit_plays": int(len(development)),
        "test_plays": int(len(test)),
        "test_games": int(test["game_id"].nunique()),
        "features": FEATURES,
        "validation_model_comparison": validation_results,
        "test_metrics": test_metrics,
        "simple_logistic_baseline_accuracy": round(baseline_accuracy, 4),
        "majority_baseline_accuracy": round(majority_accuracy, 4),
        "accuracy_difference_vs_simple_logistic_points": round(
            (test_metrics["accuracy"] - baseline_accuracy) * 100, 2
        ),
        "guardrails": [
            "Inputs are intended to be available before the snap.",
            "Post-play fields such as yards gained, EPA, success, and play outcomes are excluded.",
            "Models are selected on 2024 and evaluated once on the untouched 2025 season.",
            "Accuracy describes this historical test season and does not guarantee future performance.",
            "This predicts opponents' run/pass choices against Dallas; it does not directly predict defensive success or prove why an offense chose a play.",
        ],
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "cowboys_defense_model_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    display_columns = ["season", "game_id", "play_id", "posteam", "play_type", "down", "ydstogo", "posteam_score", "defteam_score"]
    predictions = test[[column for column in display_columns if column in test.columns]].copy()
    predictions["predicted_play"] = np.where(
        test_probabilities >= selected_threshold, "pass", "run"
    )
    predictions["predicted_pass_probability"] = test_probabilities.round(4)
    predictions.to_csv(REPORTS / "cowboys_defense_predictions.csv", index=False)

    pd.DataFrame([
        {"model": "majority_baseline", "test_accuracy": majority_accuracy},
        {"model": "simple_logistic_baseline", "test_accuracy": baseline_accuracy},
        {"model": selected_name, "test_accuracy": test_metrics["accuracy"]},
    ]).to_csv(REPORTS / "cowboys_defense_model_comparison.csv", index=False)

    joblib.dump(final_model, MODELS / "cowboys_defense_run_pass.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
