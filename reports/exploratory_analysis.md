# First exploratory analysis

This report is generated from the repository's processed CSV files.
It is descriptive, not causal: differences may reflect opponent quality,
personnel, injuries, score, game situation, coaching, or season effects.

## Dataset sizes

- Eagles offensive play-by-play rows: 16,568
- Eagles scrimmage plays (run/pass): 12,573
- Cowboys defensive play-by-play rows: 15,552
- Cowboys scrimmage plays faced (run/pass): 11,566
- Participation rows: 2,634

## Coverage-label availability

| Dataset | Scrimmage plays | Plays with coverage labels | Coverage-label share |
|---|---:|---:|---:|
| Eagles offense | 1,067 | 612 | 57.4% |
| Cowboys defense | 11,566 | 636 | 5.5% |

Coverage-based findings should only be reported for the rows with actual
coverage labels. Missing labels are not evidence of a particular coverage.

## Output files

- `eagles_play_mix_by_season.csv` (22 grouped rows)
- `eagles_situation_tendencies.csv` (62 grouped rows)
- `eagles_tendencies_by_opponent.csv` (215 grouped rows)
- `eagles_tendencies_by_defensive_coverage.csv` (6 grouped rows)
- `cowboys_defense_by_opponent.csv` (197 grouped rows)
- `cowboys_defense_coverage_splits.csv` (7 grouped rows)
- `coverage_label_availability.csv`

## Interpretation guardrails

- A pass/run difference is an association, not proof of a deliberate adjustment.
- Compare like situations: down, distance, field position, score, quarter, and season.
- Use chronological season/game holdouts for any future prediction model.
- Do not treat the direct Eagles-Cowboys games as the only training sample.
- Do not infer coverage from outcomes when charted coverage is missing.
