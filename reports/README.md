# Generated analysis reports

Run `python scripts/exploratory_analysis.py` after the data collection workflow.

The analysis script:
- Calculates pass/run rates using both play types as the denominator for each group.
- Uses the full historical play-by-play files for overall, situational, and opponent summaries.
- Joins the participation file to the relevant historical plays and checks possession-team alignment before using charting fields.
- Restricts coverage summaries to matched plays that actually have a man/zone or coverage-type label.
- Reports matched sample sizes and coverage-label availability so limited charting is not mistaken for full-season coverage.

The participation extract is filtered upstream to plays involving Philadelphia's offense or Dallas's defense. Its matched rows may cover only a subset of historical seasons, games, and opponents. Reports are descriptive, not causal.
