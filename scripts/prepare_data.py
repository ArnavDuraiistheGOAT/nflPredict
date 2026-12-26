#!/usr/bin/env python3
"""Download public nflverse datasets and prepare PHI offense / DAL defense extracts.

The script intentionally keeps large source datasets out of Git. It writes derived
CSV files to data/processed/ and a manifest describing what was successfully loaded.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import nflreadpy as nfl
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'nflreadpy'. Run: pip install -r requirements.txt"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "processed"
OFFENSE_TEAM = "PHI"
DEFENSE_TEAM = "DAL"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("gridiron-data")


def to_pandas(data: Any) -> pd.DataFrame:
    """Convert nflreadpy's Polars result (or pandas result) to pandas."""
    if isinstance(data, pd.DataFrame):
        return data
    if hasattr(data, "to_pandas"):
        return data.to_pandas()
    return pd.DataFrame(data)


def load_source(name: str, seasons: list[int], **kwargs: Any) -> pd.DataFrame | None:
    """Call an nflreadpy loader; report unavailable optional datasets cleanly."""
    loader = getattr(nfl, name, None)
    if loader is None:
        LOGGER.warning("Loader %s is not present in this nflreadpy version.", name)
        return None

    attempts = [
        {"seasons": seasons, **kwargs},
        kwargs,
        {},
    ]
    last_error: Exception | None = None

    for parameters in attempts:
        try:
            LOGGER.info("Loading %s ...", name)
            frame = to_pandas(loader(**parameters))
            if "season" in frame.columns:
                frame = frame[frame["season"].isin(seasons)].copy()
            LOGGER.info("Loaded %s rows from %s.", len(frame), name)
            return frame
        except Exception as exc:  # optional sources can have different signatures
            last_error = exc

    LOGGER.warning("Could not load %s: %s", name, last_error)
    return None


def save_csv(frame: pd.DataFrame | None, filename: str, manifest: dict) -> None:
    if frame is None:
        return
    path = OUTPUT_DIR / filename
    frame.to_csv(path, index=False)
    manifest[filename] = {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "path": str(path.relative_to(ROOT)),
    }
    LOGGER.info("Wrote %s (%s rows).", path.relative_to(ROOT), len(frame))


def team_column(frame: pd.DataFrame) -> str | None:
    """Find a commonly used team abbreviation column."""
    candidates = [
        "team", "recent_team", "posteam", "defteam", "club",
        "team_abbr", "team_abbreviation", "team_name",
    ]
    for column in candidates:
        if column in frame.columns:
            return column
    return None


def filter_team(frame: pd.DataFrame | None, team: str) -> pd.DataFrame | None:
    if frame is None:
        return None
    column = team_column(frame)
    if column is None:
        LOGGER.warning("No recognizable team column; cannot filter this dataset.")
        return None
    return frame[frame[column].astype(str).str.upper() == team].copy()


def filter_pbp(pbp: pd.DataFrame, offense: str, defense: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = {"posteam", "defteam"}
    if not required.issubset(pbp.columns):
        raise ValueError(
            "Play-by-play data did not contain posteam and defteam. "
            "Check the nflreadpy version and data dictionary."
        )

    offense_plays = pbp[pbp["posteam"].astype(str).str.upper() == offense].copy()
    defense_plays = pbp[pbp["defteam"].astype(str).str.upper() == defense].copy()
    head_to_head = pbp[
        (pbp["posteam"].astype(str).str.upper() == offense)
        & (pbp["defteam"].astype(str).str.upper() == defense)
    ].copy()
    return offense_plays, defense_plays, head_to_head


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-season", type=int, default=2016)
    parser.add_argument("--end-season", type=int, default=datetime.now().year)
    args = parser.parse_args()

    if args.start_season > args.end_season:
        parser.error("--start-season must be less than or equal to --end-season")

    seasons = list(range(args.start_season, args.end_season + 1))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "project": "GridironIQ",
        "offense_team": OFFENSE_TEAM,
        "defense_team": DEFENSE_TEAM,
        "seasons_requested": seasons,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "provider": "nflverse",
            "documentation": "https://nflverse.com/data.html",
            "python_package": "nflreadpy",
        },
        "files": {},
        "notes": [
            "The current season may be incomplete.",
            "Play-by-play team filters include all opponents, not only head-to-head games.",
            "Weekly Next Gen Stats are aggregate player statistics, not raw tracking frames.",
            "Optional sources may be unavailable or incomplete for some seasons.",
        ],
    }

    # Core play-level dataset: the most important source for the first model.
    pbp = load_source("load_pbp", seasons)
    if pbp is None or pbp.empty:
        raise SystemExit(
            "Could not retrieve play-by-play data. Check your internet connection "
            "and the nflreadpy data-source status."
        )

    eagles_plays, cowboys_defense_plays, head_to_head = filter_pbp(
        pbp, OFFENSE_TEAM, DEFENSE_TEAM
    )
    save_csv(eagles_plays, "eagles_offense_plays.csv", manifest["files"])
    save_csv(cowboys_defense_plays, "cowboys_defense_plays.csv", manifest["files"])
    save_csv(head_to_head, "eagles_cowboys_plays.csv", manifest["files"])

    # Schedule / game history. Keep the direct matchup rows.
    schedules = load_source("load_schedules", seasons)
    if schedules is not None and not schedules.empty:
        home_col = "home_team" if "home_team" in schedules.columns else "home_team_abbr"
        away_col = "away_team" if "away_team" in schedules.columns else "away_team_abbr"
        if home_col in schedules.columns and away_col in schedules.columns:
            matchup = schedules[
                (
                    schedules[home_col].astype(str).str.upper().isin([OFFENSE_TEAM, DEFENSE_TEAM])
                )
                & (
                    schedules[away_col].astype(str).str.upper().isin([OFFENSE_TEAM, DEFENSE_TEAM])
                )
            ].copy()
            save_csv(matchup, "eagles_cowboys_schedule.csv", manifest["files"])

    # Team and player weekly statistics.
    team_stats = load_source("load_team_stats", seasons, summary_level="week")
    if team_stats is not None:
        team_col = team_column(team_stats)
        if team_col:
            selected = team_stats[
                team_stats[team_col].astype(str).str.upper().isin([OFFENSE_TEAM, DEFENSE_TEAM])
            ].copy()
            save_csv(selected, "eagles_cowboys_team_stats.csv", manifest["files"])

    player_stats = load_source("load_player_stats", seasons, summary_level="week")
    if player_stats is not None:
        team_col = team_column(player_stats)
        if team_col:
            selected = player_stats[
                player_stats[team_col].astype(str).str.upper().isin([OFFENSE_TEAM, DEFENSE_TEAM])
            ].copy()
            save_csv(selected, "eagles_cowboys_player_stats.csv", manifest["files"])

    # Weekly NGS passing, receiving, and rushing metrics. These are aggregates,
    # not raw frame-by-frame player tracking.
    for stat_type in ["passing", "receiving", "rushing"]:
        ngs = load_source("load_nextgen_stats", seasons, stat_type=stat_type)
        if ngs is not None:
            team_col = team_column(ngs)
            if team_col:
                selected = ngs[
                    ngs[team_col].astype(str).str.upper().isin([OFFENSE_TEAM, DEFENSE_TEAM])
                ].copy()
                save_csv(selected, f"eagles_cowboys_nextgen_{stat_type}.csv", manifest["files"])

    # Pro Football Reference advanced statistics, separated by stat category.
    for stat_type in ["pass", "rush", "rec", "def"]:
        pfr = load_source(
            "load_pfr_advstats", seasons, stat_type=stat_type, summary_level="week"
        )
        if pfr is not None:
            team_col = team_column(pfr)
            if team_col:
                selected = pfr[
                    pfr[team_col].astype(str).str.upper().isin([OFFENSE_TEAM, DEFENSE_TEAM])
                ].copy()
                save_csv(selected, f"eagles_cowboys_pfr_{stat_type}.csv", manifest["files"])

    # Snap counts add context about personnel and player availability/roles.
    snap_counts = load_source("load_snap_counts", seasons)
    if snap_counts is not None:
        selected = filter_team(snap_counts, OFFENSE_TEAM)
        selected_dal = filter_team(snap_counts, DEFENSE_TEAM)
        pieces = [part for part in [selected, selected_dal] if part is not None]
        if pieces:
            save_csv(pd.concat(pieces, ignore_index=True), "eagles_cowboys_snap_counts.csv", manifest["files"])

    # Keep charting/participation focused on plays involving PHI offense or DAL
    # defense so the derived files stay manageable and match the research question.
    relevant_keys = set()
    for frame in [eagles_plays, cowboys_defense_plays]:
        if {"game_id", "play_id"}.issubset(frame.columns):
            relevant_keys.update(
                zip(frame["game_id"].astype(str), frame["play_id"].astype(str))
            )

    def keep_relevant_plays(frame: pd.DataFrame | None) -> pd.DataFrame | None:
        if frame is None:
            return None
        game_col = "nflverse_game_id" if "nflverse_game_id" in frame.columns else "game_id"
        play_col = "nflverse_play_id" if "nflverse_play_id" in frame.columns else "play_id"
        if game_col not in frame.columns or play_col not in frame.columns:
            LOGGER.warning("Cannot match charting rows to relevant plays; skipping this extract.")
            return None
        keys = list(zip(frame[game_col].astype(str), frame[play_col].astype(str)))
        return frame[[key in relevant_keys for key in keys]].copy()

    ftn = load_source("load_ftn_charting", seasons)
    save_csv(keep_relevant_plays(ftn), "eagles_cowboys_ftn_charting.csv", manifest["files"])

    participation = load_source("load_participation", seasons, include_pbp=False)
    save_csv(
        keep_relevant_plays(participation),
        "eagles_cowboys_participation.csv",
        manifest["files"],
    )

    # Roster and injury files help account for changing personnel.
    rosters = load_source("load_rosters", seasons)
    if rosters is not None:
        team_col = team_column(rosters)
        if team_col:
            selected = rosters[
                rosters[team_col].astype(str).str.upper().isin([OFFENSE_TEAM, DEFENSE_TEAM])
            ].copy()
            save_csv(selected, "eagles_cowboys_rosters.csv", manifest["files"])

    injuries = load_source("load_injuries", seasons)
    if injuries is not None:
        team_col = team_column(injuries)
        if team_col:
            selected = injuries[
                injuries[team_col].astype(str).str.upper().isin([OFFENSE_TEAM, DEFENSE_TEAM])
            ].copy()
            save_csv(selected, "eagles_cowboys_injuries.csv", manifest["files"])

    manifest["files_created"] = len(manifest["files"])
    manifest_path = OUTPUT_DIR / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Finished. %s output files recorded in %s.", len(manifest["files"]), manifest_path)


if __name__ == "__main__":
    main()
