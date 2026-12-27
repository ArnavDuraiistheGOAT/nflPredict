#!/usr/bin/env python3
"""Compare stronger pre-snap Eagles run/pass models using chronological validation."""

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
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "eagles_offense_plays.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

NUMERIC_FEATURES = [
    "down", "ydstogo", "yardline_100", "qtr",
    "game_seconds_remaining", "score_differential",
    "shotgun", "no_huddle", "goal_to_go",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "week", "temp", "wind",
]
CATEGORICAL_FEATURES = [
    "defteam", "posteam_type", "roof", "surface", "game_half", "season_type",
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
            handle_unknown="ignore",
            min_frequency=15,
            sparse_output=False,
        )),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def build_models() -> dict:
    return {
        "logistic_regression": Pipeline([
            ("preprocess", make_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(
                max_iter=2500, C=0.5, class_weight=None, random_state=42
            )),
        ]),
        "random_forest": Pipeline([
            ("preprocess", make_preprocessor(scale_numeric=False)),
            ("classifier", RandomForestClassifier(
                n_estimators=350,
                min_samples_leaf=8,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("preprocess", make_preprocessor(scale_numeric=False)),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=0.06,
                max_iter=250,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=2.0,
                random_state=42,
            )),
        ]),
    }


def best_accuracy_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.50
    best_accuracy = -1.0
    for threshold in np.arange(0.30, 0.701, 0.01):
        predicted = (probabilities >= threshold).astype(int)
        score = accuracy_score(y_true, predicted)
        if score > best_accuracy:
            best_accuracy = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_accuracy


def score_model(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, predictions)), 4),
        "precision_pass": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall_pass": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1_pass": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probabilities)), 4),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Run prepare_data.py first: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, low_memory=False)
    required = ["season", "play_type", "game_id", "play_id"] + FEATURES
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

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
        raise ValueError(
            "Missing chronological split data. Need seasons before 2024, "
            "2024 validation, and 2025 final test."
        )
    if any(part[TARGET].nunique() < 2 for part in [train, validation, development, test]):
        raise ValueError("Every split must contain both runs and passes.")

    # Select the algorithm and decision threshold using 2024 only.
    # The 2025 test season is not used for model selection or tuning.
    validation_results = {}
    candidates = {}
    for name, model in build_models().items():
        model.fit(train[FEATURES], train[TARGET])
        probabilities = model.predict_proba(validation[FEATURES])[:, 1]
        threshold, tuned_accuracy = best_accuracy_threshold(
            validation[TARGET], probabilities
        )
        validation_results[name] = {
            "validation_accuracy_at_0_50": round(
                float(accuracy_score(
                    validation[TARGET], (probabilities >= 0.5).astype(int)
                )), 4
            ),
            "selected_threshold": round(threshold, 2),
            "validation_accuracy_at_selected_threshold": round(tuned_accuracy, 4),
            "validation_roc_auc": round(
                float(roc_auc_score(validation[TARGET], probabilities)), 4
            ),
        }
        candidates[name] = (tuned_accuracy, threshold)

    best_name = max(candidates, key=lambda name: candidates[name][0])
    best_threshold = candidates[best_name][1]

    # Refit the selected algorithm on all data through 2024, then evaluate once
    # on the untouched 2025 season.
    final_model = build_models()[best_name]
    final_model.fit(development[FEATURES], development[TARGET])
    test_probabilities = final_model.predict_proba(test[FEATURES])[:, 1]
    final_metrics = score_model(test[TARGET], test_probabilities, best_threshold)

    majority_class = int(development[TARGET].mode().iloc[0])
    majority_predictions = np.full(len(test), majority_class)
    majority_accuracy = float(accuracy_score(test[TARGET], majority_predictions))

    # Original nine-feature logistic benchmark, reproduced on the same split
    # so comparisons are like-for-like.
    original_features = [
        "down", "ydstogo", "yardline_100", "qtr",
        "game_seconds_remaining", "score_differential",
        "shotgun", "no_huddle", "goal_to_go",
    ]
    original = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    original.fit(development[original_features], development[TARGET])
    original_probabilities = original.predict_proba(test[original_features])[:, 1]
    original_accuracy = float(accuracy_score(
        test[TARGET], (original_probabilities >= 0.5).astype(int)
    ))

    metrics = {
        "selected_model": best_name,
        "selected_threshold": round(float(best_threshold), 2),
        "validation_season_for_model_selection": VALIDATION_SEASON,
        "final_test_season": TEST_SEASON,
        "training_seasons": "2016-2024",
        "training_plays": int(len(development)),
        "validation_plays": int(len(validation)),
        "test_plays": int(len(test)),
        "features": FEATURES,
        "validation_model_comparison": validation_results,
        "test_metrics": final_metrics,
        "majority_baseline_accuracy": round(majority_accuracy, 4),
        "original_logistic_accuracy_same_test": round(original_accuracy, 4),
        "accuracy_improvement_vs_original_percentage_points": round(
            (final_metrics["accuracy"] - original_accuracy) * 100, 2
        ),
        "note": (
            "All predictors are intended to be available before the snap. "
            "Models are selected and threshold-tuned using 2024 only, then "
            "evaluated on untouched 2025 data. 2026 is excluded. Accuracy is "
            "specific to this historical test season and is not a guarantee "
            "of future performance."
        ),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "improved_run_pass_model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    output = test[["season", "game_id", "play_id", "play_type"]].copy()
    output["predicted_play"] = np.where(
        test_probabilities >= best_threshold, "pass", "run"
    )
    output["predicted_pass_probability"] = test_probabilities.round(4)
    output.to_csv(REPORTS / "improved_run_pass_predictions.csv", index=False)

    joblib.dump(final_model, MODELS / "eagles_run_pass_improved.joblib")

    comparison = pd.DataFrame([
        {"model": "majority_baseline", "test_accuracy": majority_accuracy},
        {"model": "original_logistic", "test_accuracy": original_accuracy},
        {"model": best_name, "test_accuracy": final_metrics["accuracy"]},
    ])
    comparison.to_csv(REPORTS / "improved_model_comparison.csv", index=False)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
