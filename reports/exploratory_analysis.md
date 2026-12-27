# Exploratory analysis

Generated from the processed nflverse play-by-play and participation files.
Play-selection rates are calculated across BOTH runs and passes in each group.
Results are descriptive associations, not proof of coaching intent or causation.

## Dataset sizes

- Eagles historical run/pass plays: 12,573
- Cowboys defense historical run/pass plays faced: 11,566
- Participation rows available: 2,634
- Eagles plays matched to participation: 1,067
- Cowboys defensive plays matched to participation: 1,027

## Coverage-label availability

| Sample | Games | Matched plays | Plays with coverage labels | Label share |
|---|---:|---:|---:|---:|
| Eagles offense (all matched charting games) | 18 | 1,067 | 612 | 57.4% |
| Cowboys defense (all matched charting games) | 17 | 1,027 | 636 | 61.9% |

**Important:** coverage analysis uses only historical plays matched to an actual participation/charting row. The matched sample may cover only some seasons, games, and opponents; consult the availability table before interpreting it.
Unlabeled plays are excluded from coverage summaries, not assigned a guessed coverage.

## Output files

- eagles_play_mix_by_season.csv (11 grouped rows)
- eagles_situation_tendencies.csv (49 grouped rows)
- eagles_tendencies_by_opponent.csv (156 grouped rows)
- eagles_tendencies_by_defensive_coverage.csv (6 grouped rows)
- cowboys_defense_by_opponent.csv (152 grouped rows)
- cowboys_defense_coverage_splits.csv (5 grouped rows)
- coverage_label_availability.csv

## Interpretation and modeling guardrails

- Pass/run rates in every group use both run and pass plays as the denominator.
- Coverage summaries use only matched plays with charted coverage labels; they are not assumed to cover every historical play.
- Compare situations with similar down, distance, field position, score, and quarter.
- Use chronological game/season holdouts for prediction; never random-split adjacent plays.
- Do not use yards gained, EPA, success, or other post-play outcomes as inputs to a pre-snap play-choice model.
- A difference in play selection is an association, not proof that a defense caused a play call.
