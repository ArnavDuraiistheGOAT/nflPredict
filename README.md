# GridironIQ — NFL Opponent Adaptation Research

Research prototype studying how NFL offenses change their play tendencies in response to defensive strategies.

**Initial matchup:** Philadelphia Eagles offense (PHI) vs. Dallas Cowboys defense (DAL).

## Research question

Can we detect changes in an offense's play selection after it repeatedly faces particular defensive tendencies, while accounting for game situation and other confounding factors?

This is a research hypothesis, not a claim that a defense caused a change. The project must test that carefully.

## Data plan

We need three complementary views:

1. **Eagles offense across all opponents** — not only Eagles–Cowboys games.
2. **Cowboys defense across all opponents** — how Dallas defends different offenses.
3. **Direct PHI–DAL games** — useful matchup context, but too few games to train a reliable model alone.

The data-preparation script uses the open [nflverse data ecosystem](https://nflverse.com/data.html). It can retrieve play-by-play, schedules, team/player statistics, Next Gen Stats, FTN charting, participation, rosters, injuries, and snap counts when available.

## Quick start

Python 3.10+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\\Scripts\\activate    # Windows

pip install -r requirements.txt
python scripts/prepare_data.py
```

By default, the script requests seasons 2016 through the current calendar year. The current season may be incomplete. Change the range with:

```bash
python scripts/prepare_data.py --start-season 2018 --end-season 2025
```

The script writes team-filtered CSVs to `data/processed/`. Downloaded source datasets are not copied into Git because some are large and have their own terms. See [data/README.md](data/README.md).

## Important research cautions

- Play-by-play data is not the same as player tracking data.
- Weekly Next Gen Stats are aggregated player statistics, not full frame-by-frame tracking.
- FTN charting and participation coverage varies by season.
- Coverage labels and route labels are not available for every play or every season.
- A change occurring after a defense is faced does not prove that defense caused it.
- Compare similar down-and-distance, score, field position, personnel, opponent quality, and season context.
- Split training and testing by time/season. Never randomly mix future plays into training data.
- Report sample sizes and uncertainty; don't present a model estimate as a coaching fact.

## Current repository status

The repository initially contains the data acquisition and preparation pipeline. Run it locally to populate `data/processed/` with the actual downloaded rows. No fabricated sample rows are included.
