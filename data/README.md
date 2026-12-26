# Data sources and collection notes

This project uses publicly accessible datasets maintained by nflverse and official NFL Big Data Bowl competition releases. The repository stores scripts and derived team extracts; it does not mirror large third-party datasets.

## Main sources

| Dataset | Seasons | What it contributes | Project use |
|---|---:|---|---|
| [nflverse play-by-play](https://nflverse.com/data.html) | 1999+ (current supported history) | Play-level game situation, play type, results, teams, down, distance, score, yards, EPA/WPA and other fields | Main source for Eagles offensive plays and Cowboys defensive plays |
| [nflverse schedules](https://nflverse.com/data.html) | 1999+ | Game IDs, teams, dates, scores, season/week and game context | Direct matchup history and joining datasets |
| [nflverse team/player weekly stats](https://nflverse.com/data.html) | 1999+ | Weekly team and player production | Supporting context, not a substitute for play-level data |
| [NFL Next Gen Stats via nflverse](https://nflverse.com/data.html) | 2016+ | Weekly passing, receiving and rushing metrics | Player-level context; not raw tracking frames |
| [FTN charting via nflverse](https://nflverse.com/data.html) | 2022+ | Manually charted play concepts and tendencies, where available | Potential coverage/personnel/play-concept features |
| [Participation via nflverse](https://nflverse.com/data.html) | 2016+ | Players on field and formation/participation context, with source coverage limitations | Personnel and formation context |
| [NFL Big Data Bowl 2025](https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/data) | Competition seasons | NFL Next Gen Stats tracking, game/play/player/player-play files; tracking files are keyed by game and play | Optional tracking-data extension; obtain under the competition's terms |
| [NFL Big Data Bowl 2021](https://www.kaggle.com/c/nfl-big-data-bowl-2021/data) | Competition seasons | Tracking data for passing plays | Optional historical defensive/tracking research; competition terms apply |

The nflverse project provides Python loaders through [nflreadpy](https://nflreadpy.nflverse.com/) and describes dataset availability on its [data page](https://nflverse.com/data.html). Dataset update timing and availability can vary.

## Team filters

- Eagles offense: play-by-play rows where `posteam == "PHI"`.
- Cowboys defense: play-by-play rows where `defteam == "DAL"`.
- Head-to-head: rows where `posteam == "PHI"` and `defteam == "DAL"`.
- The script also exports game schedules and team/player datasets where team columns are available.

These definitions mean all opponents are included in the first two extracts. That is intentional: the model needs many defensive looks faced by Philadelphia and many offensive looks faced by Dallas.

## Files created by the preparation script

- `eagles_offense_plays.csv`
- `cowboys_defense_plays.csv`
- `eagles_cowboys_plays.csv`
- `eagles_cowboys_schedule.csv`
- `eagles_cowboys_team_stats.csv`
- `eagles_cowboys_player_stats.csv`
- `eagles_cowboys_nextgen_stats.csv`
- `eagles_cowboys_snap_counts.csv`
- `ftn_charting_all_teams.csv` (if available; all-team context)
- `participation_all_teams.csv` (if available; all-team context)
- `data_manifest.json` with retrieval metadata and row counts

Some optional files may be absent if the source loader is unavailable or the dataset has not been published for the selected seasons.

## Licensing and responsible use

Read the license/terms attached to each source before redistributing its raw data. In particular, Big Data Bowl files are governed by competition terms. This repository links to those sources rather than copying their full contents.

## Modeling note

A useful first analysis is not a black-box prediction. First establish whether offensive tendencies shift across time and defensive contexts. Control for down, distance, score differential, field position, opponent, season, personnel, and injuries where possible. Use season-based holdouts and compare against simple baselines.
