#!/usr/bin/env python3
"""Create first-pass, reproducible Eagles/Cowboys tendency and data-quality reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
KEYS = ["game_id", "play_id"]


def read_csv(name: str) -> pd.DataFrame:
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"Required dataset not found: {path}")
    return pd.read_csv(path, low_memory=False)


def safe_rate(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns or frame.empty:
        return float("nan")
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(values.mean()) if len(values) else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-group-plays", type=int, default=30)
    args = parser.parse_args()

    REPORTS.mkdir(parents=True, exist_ok=True)
    eagles = read_csv("eagles_offense_plays.csv")
    cowboys = read_csv("cowboys_defense_plays.csv")
    participation = read_csv("eagles_cowboys_participation.csv")

    for frame in [eagles, cowboys]:
        if not set(KEYS).issubset(frame.columns):
            raise ValueError(f"Play-by-play data must contain {KEYS}")

    # Remove non-scrimmage plays from play-calling summaries.
    eagles_scrimmage = eagles[eagles["play_type"].isin(["pass", "run"])].copy()
    cowboys_scrimmage = cowboys[cowboys["play_type"].isin(["pass", "run"])].copy()

    # A single participation row per game/play is needed for a clean join.
    part_keys = ["nflverse_game_id", "play_id"]
    if not set(part_keys).issubset(participation.columns):
        raise ValueError(f"Participation data must contain {part_keys}")
    participation = participation.drop_duplicates(part_keys, keep="first").copy()
    participation = participation.rename(columns={"nflverse_game_id": "game_id"})

    coverage_columns = [
        "defense_man_zone_type",
        "defense_coverage_type",
        "number_of_pass_rushers",
        "defenders_in_box",
        "defense_personnel",
        "offense_formation",
        "offense_personnel",
        "was_pressure",
        "route",
    ]
    available_coverage = [c for c in coverage_columns if c in participation.columns]
    join_columns = ["game_id", "play_id"] + available_coverage
    eagles_context = eagles_scrimmage.merge(
        participation[join_columns], on=KEYS, how="left", validate="one_to_one"
    )
    cowboys_context = cowboys_scrimmage.merge(
        participation[join_columns], on=KEYS, how="left", validate="one_to_one"
    )

    # Participation describes the offense on the field. For the Eagles analysis,
    # keep only snaps where Philadelphia possessed the ball.
    if "possession_team" in participation.columns:
        phi_keys = participation.loc[
            participation["possession_team"].astype(str).str.upper().eq("PHI"),
            KEYS,
        ].drop_duplicates()
        eagles_context = eagles_context.merge(phi_keys, on=KEYS, how="inner")

    def play_mix(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
        usable = [c for c in group_columns if c in frame.columns]
        if not usable:
            return pd.DataFrame()
        grouped = frame.groupby(usable, dropna=False)
        result = grouped.agg(
            plays=("play_id", "count"),
            pass_rate=("pass_attempt", "mean"),
            rush_rate=("rush_attempt", "mean"),
            mean_yards=("yards_gained", "mean"),
            mean_epa=("epa", "mean"),
            success_rate=("success", "mean"),
        ).reset_index()
        return result[result["plays"] >= args.min_group_plays].sort_values(
            ["plays"], ascending=False
        )

    # Overall tendencies, situational splits, and coverage splits.
    eagles_overall = play_mix(eagles_scrimmage, ["season", "play_type"])
    eagles_situation = play_mix(eagles_scrimmage, ["down", "ydstogo", "play_type"])
    eagles_by_opponent = play_mix(eagles_scrimmage, ["season", "defteam", "play_type"])
    eagles_by_coverage = play_mix(
        eagles_context,
        ["defense_man_zone_type", "defense_coverage_type", "play_type"],
    )
    cowboys_faced = play_mix(cowboys_scrimmage, ["season", "posteam", "play_type"])
    cowboys_by_coverage = play_mix(
        cowboys_context,
        ["defense_man_zone_type", "defense_coverage_type", "play_type"],
    )

    outputs = {
        "eagles_play_mix_by_season.csv": eagles_overall,
        "eagles_situation_tendencies.csv": eagles_situation,
        "eagles_tendencies_by_opponent.csv": eagles_by_opponent,
        "eagles_tendencies_by_defensive_coverage.csv": eagles_by_coverage,
        "cowboys_defense_by_opponent.csv": cowboys_faced,
        "cowboys_defense_coverage_splits.csv": cowboys_by_coverage,
    }
    for filename, frame in outputs.items():
        frame.to_csv(REPORTS / filename, index=False)

    def coverage_availability(frame: pd.DataFrame, label: str) -> dict[str, object]:
        available = [c for c in ["defense_man_zone_type", "defense_coverage_type"] if c in frame]
        non_null = int(frame[available].notna().any(axis=1).sum()) if available else 0
        return {
            "dataset": label,
            "scrimmage_plays": int(len(frame)),
            "plays_with_any_coverage_label": non_null,
            "coverage_label_share": round(non_null / len(frame), 4) if len(frame) else 0,
        }

    availability = pd.DataFrame([
        coverage_availability(eagles_context, "Eagles offense"),
        coverage_availability(cowboys_context, "Cowboys defense"),
    ])
    availability.to_csv(REPORTS / "coverage_label_availability.csv", index=False)

    lines = [
        "# First exploratory analysis",
        "",
        "This report is generated from the repository's processed CSV files.",
        "It is descriptive, not causal: differences may reflect opponent quality,",
        "personnel, injuries, score, game situation, coaching, or season effects.",
        "",
        "## Dataset sizes",
        "",
        f"- Eagles offensive play-by-play rows: {len(eagles):,}",
        f"- Eagles scrimmage plays (run/pass): {len(eagles_scrimmage):,}",
        f"- Cowboys defensive play-by-play rows: {len(cowboys):,}",
        f"- Cowboys scrimmage plays faced (run/pass): {len(cowboys_scrimmage):,}",
        f"- Participation rows: {len(participation):,}",
        "",
        "## Coverage-label availability",
        "",
        "| Dataset | Scrimmage plays | Plays with coverage labels | Coverage-label share |",
        "|---|---:|---:|---:|",
        *[
            f"| {row.dataset} | {row.scrimmage_plays:,} | "
            f"{row.plays_with_any_coverage_label:,} | {row.coverage_label_share:.1%} |"
            for row in availability.itertuples(index=False)
        ],
        "",
        "Coverage-based findings should only be reported for the rows with actual",
        "coverage labels. Missing labels are not evidence of a particular coverage.",
        "",
        "## Output files",
        "",
    ]
    lines.extend(f"- `{name}` ({len(frame):,} grouped rows)" for name, frame in outputs.items())
    lines.extend([
        "- `coverage_label_availability.csv`",
        "",
        "## Interpretation guardrails",
        "",
        "- A pass/run difference is an association, not proof of a deliberate adjustment.",
        "- Compare like situations: down, distance, field position, score, quarter, and season.",
        "- Use chronological season/game holdouts for any future prediction model.",
        "- Do not treat the direct Eagles-Cowboys games as the only training sample.",
        "- Do not infer coverage from outcomes when charted coverage is missing.",
        "",
    ])
    (REPORTS / "exploratory_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Analysis complete. Reports saved to {REPORTS.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
