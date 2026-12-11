# Challenge leaderboard data (Main Figure 1a, b)

- `mf1_challenge_leaderboard.csv` holds the four rows drawn in Main Figure 1a. They are the
  top four entries by `hr` in the public Synapse table `syn61832897` ("Mortality Prediction
  Methylation", project `biomarkers-of-aging-challenge-2024`, 282 items), queried from the
  live table on 2026-11-09. The values are copied verbatim. Main Figure 1a redraws the
  Synapse table view as vector graphics and is not a screenshot.
- `mf1_challenge_author_entries.csv` holds all 112 submissions of the two authors in the
  same public Synapse table `syn61832897`, queried on 2026-11-30. `J.R.` made 51 entries, 21
  of them scored, and `L.P.D.L.C.` made 61 entries, 35 of them scored. We matched owner
  identifiers to the two authors through the top four rows above. Pipeline stage 06 projects
  this frozen public snapshot into `results/figure_data/main_figure_1/mf1_hr_context.csv`
  for Main Figure 1b.
