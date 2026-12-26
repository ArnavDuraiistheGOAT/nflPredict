# Generated analysis reports

Run `python scripts/exploratory_analysis.py` after the data collection workflow.

The analysis script:
- Calculates pass/run rates using both play types as the denominator for each group.
- Uses the full historical play-by-play files for overall, situational, and opponent summaries.
- Restricts coverage summaries to the directly matched PHI-vs-DAL plays present in the participation file.
- Excludes plays without charted coverage labels from coverage-specific summaries.
- Reports the coverage sample size and label availability so limited charting is not mistaken for full-season coverage.

Reports are descriptive, not causal. The participation/charting dataset may cover only a small subset of the historical play-by-play sample.
