#!/usr/bin/env python3
"""Generate play-calling summaries and clearly scoped coverage-data reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
KEYS = ["game_id", "play_id"]
PLAY_TYPES = ["pass", "run"]
COVERAGE_FIELDS = [
    "defense_man_zone_type", "defense_coverage_type", "defenders_in_box",
    "number_of_pass_rushers", "defense_personnel", "offense_formation",
    "offense_personnel", "was_pressure", "route",
]


def read_csv(name: str) -> pd.DataFrame:
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"Required dataset not found: {path}")
    return pd.read_csv(path, low_memory=False)


def summarize_plays(frame: pd.DataFrame, group_columns: list[str],
                    min_plays: int) -> pd.DataFrame:
    """Summarize a mixed run/pass sample; rates use BOTH play types."""
    groups = [column for column in group_columns if column in frame.columns]
    if not groups:
        raise ValueError("No requested grouping columns exist in the dataset.")

    working = frame.copy()
    working["is_pass"] = working["play_type"].eq("pass").astype(int)
    working["is_run"] = working["play_type"].eq("run").astype(int)
    aggregations = {
        "plays": ("play_id", "count"),
        "pass_plays": ("is_pass", "sum"),
        "run_plays": ("is_run", "sum"),
        "pass_rate": ("is_pass", "mean"),
        "run_rate": ("is_run", "mean"),
    }
    for column, output_name in [
        ("yards_gained", "mean_yards"),
        ("epa", "mean_epa"),
        ("success", "success_rate"),
    ]:
        if column in working.columns:
            aggregations[output_name] = (column, "mean")

    result = working.groupby(groups, dropna=False).agg(**aggregations).reset_index()
    result = result[result["plays"] >= min_plays]
    return result.sort_values("plays", ascending=False).reset_index(drop=True)


def attach_participation(plays: pd.DataFrame,
                         participation: pd.DataFrame) -> pd.DataFrame:
    """Join participation/charting rows to matching historical plays."""
    part = participation.copy()
    if "nflverse_game_id" in part.columns:
        part = part.rename(columns={"nflverse_game_id": "game_id"})
    if not set(KEYS).issubset(part.columns):
        raise ValueError(f"Participation data must contain {KEYS}")
    if part.duplicated(KEYS).any():
        duplicates = int(part.duplicated(KEYS).sum())
        raise ValueError(
            f"Participation has {duplicates} duplicate game/play keys; "
            "resolve duplicates rather than silently selecting a row."
        )

    fields = [column for column in COVERAGE_FIELDS if column in part.columns]
    if not fields:
        raise ValueError("Participation file has no expected charting fields.")
    return plays.merge(
        part[KEYS + fields], on=KEYS, how="inner", validate="one_to_one"
    )


def coverage_availability(frame: pd.DataFrame, label: str,
                           games: int) -> dict[str, object]:
    labels = [
        column for column in ["defense_man_zone_type", "defense_coverage_type"]
        if column in frame.columns
    ]
    has_label = (
        frame[labels].notna().any(axis=1)
        if labels else pd.Series(False, index=frame.index)
    )
    return {
        "dataset": label,
        "games_in_sample": games,
        "matched_scrimmage_plays": int(len(frame)),
        "plays_with_any_coverage_label": int(has_label.sum()),
        "coverage_label_share": round(float(has_label.mean()), 4) if len(frame) else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-group-plays", type=int, default=30)
    args = parser.parse_args()

    REPORTS.mkdir(parents=True, exist_ok=True)
    eagles_all = read_csv("eagles_offense_plays.csv")
    cowboys_all = read_csv("cowboys_defense_plays.csv")
    participation = read_csv("eagles_cowboys_participation.csv")

    for frame in [eagles_all, cowboys_all]:
        if not set(KEYS + ["play_type"]).issubset(frame.columns):
            raise ValueError(f"Play-by-play data must contain {KEYS} and play_type.")

    # Full historical samples for overall and situational analysis.
    eagles = eagles_all[eagles_all["play_type"].isin(PLAY_TYPES)].copy()
    cowboys = cowboys_all[cowboys_all["play_type"].isin(PLAY_TYPES)].copy()

    # The play-by-play extracts already define the team perspective:
    # eagles contains PHI offensive plays, while cowboys contains plays where
    # DAL is defending. Participation rows are joined by exact game/play keys.
    # Do not expect possession_team in the participation file; it is not needed.
    eagles_coverage = attach_participation(eagles, participation)
    cowboys_coverage = attach_participation(cowboys, participation)

    # Some seasons/sources may omit one of these labels. Use whichever fields
    # are actually present rather than indexing columns that may not exist.
    coverage_labels = [
        column for column in ["defense_man_zone_type", "defense_coverage_type"]
        if column in eagles_coverage.columns and column in cowboys_coverage.columns
    ]
    if coverage_labels:
        eagles_coverage_labeled = eagles_coverage[
            eagles_coverage[coverage_labels].notna().any(axis=1)
        ].copy()
        cowboys_coverage_labeled = cowboys_coverage[
            cowboys_coverage[coverage_labels].notna().any(axis=1)
        ].copy()
    else:
        eagles_coverage_labeled = eagles_coverage.iloc[0:0].copy()
        cowboys_coverage_labeled = cowboys_coverage.iloc[0:0].copy()

    outputs = {
        "eagles_play_mix_by_season.csv": summarize_plays(
            eagles, ["season"], args.min_group_plays
        ),
        "eagles_situation_tendencies.csv": summarize_plays(
            eagles, ["down", "ydstogo"], args.min_group_plays
        ),
        "eagles_tendencies_by_opponent.csv": summarize_plays(
            eagles, ["season", "defteam"], args.min_group_plays
        ),
        "eagles_tendencies_by_defensive_coverage.csv": summarize_plays(
            eagles_coverage_labeled,
            ["defense_man_zone_type", "defense_coverage_type"],
            args.min_group_plays,
        ),
        "cowboys_defense_by_opponent.csv": summarize_plays(
            cowboys, ["season", "posteam"], args.min_group_plays
        ),
        "cowboys_defense_coverage_splits.csv": summarize_plays(
            cowboys_coverage_labeled,
            ["defense_man_zone_type", "defense_coverage_type"],
            args.min_group_plays,
        ),
    }
    for filename, frame in outputs.items():
        frame.to_csv(REPORTS / filename, index=False)

    availability = pd.DataFrame([
        coverage_availability(
            eagles_coverage, "Eagles offense (all matched charting games)",
            int(eagles_coverage["game_id"].nunique()),
        ),
        coverage_availability(
            cowboys_coverage, "Cowboys defense (all matched charting games)",
            int(cowboys_coverage["game_id"].nunique()),
        ),
    ])
    availability.to_csv(REPORTS / "coverage_label_availability.csv", index=False)

    lines = [
        "# Exploratory analysis",
        "",
        "Generated from the processed nflverse play-by-play and participation files.",
        "Play-selection rates are calculated across BOTH runs and passes in each group.",
        "Results are descriptive associations, not proof of coaching intent or causation.",
        "",
        "## Dataset sizes",
        "",
        f"- Eagles historical run/pass plays: {len(eagles):,}",
        f"- Cowboys defense historical run/pass plays faced: {len(cowboys):,}",
        f"- Participation rows available: {len(participation):,}",
        f"- Eagles plays matched to participation: {len(eagles_coverage):,}",
        f"- Cowboys defensive plays matched to participation: {len(cowboys_coverage):,}",
        "",
        "## Coverage-label availability",
        "",
        "| Sample | Games | Matched plays | Plays with coverage labels | Label share |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in availability.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.games_in_sample:,} | "
            f"{row.matched_scrimmage_plays:,} | "
            f"{row.plays_with_any_coverage_label:,} | {row.coverage_label_share:.1%} |"
        )
    lines.extend([
        "",
        "**Important:** coverage analysis uses only historical plays matched to an actual "
        "participation/charting row. The matched sample may cover only some seasons, games, "
        "and opponents; consult the availability table before interpreting it.",
        "Unlabeled plays are excluded from coverage summaries, not assigned a guessed coverage.",
        "",
        "## Output files",
        "",
    ])
    lines.extend(f"- {name} ({len(frame):,} grouped rows)" for name, frame in outputs.items())
    lines.extend([
        "- coverage_label_availability.csv",
        "",
        "## Interpretation and modeling guardrails",
        "",
        "- Pass/run rates in every group use both run and pass plays as the denominator.",
        "- Coverage summaries use only matched plays with charted coverage labels; they are not assumed to cover every historical play.",
        "- Compare situations with similar down, distance, field position, score, and quarter.",
        "- Use chronological game/season holdouts for prediction; never random-split adjacent plays.",
        "- Do not use yards gained, EPA, success, or other post-play outcomes as inputs to a pre-snap play-choice model.",
        "- A difference in play selection is an association, not proof that a defense caused a play call.",
        "",
    ])
    (REPORTS / "exploratory_analysis.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Analysis complete. Reports saved to {REPORTS.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
