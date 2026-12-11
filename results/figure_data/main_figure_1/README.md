# Main Figure 1 figure data

Mapping version: `5.4.0`. One CSV is owned by each quantitative atomic asset.

- Variables and units: MF1 analytic_log_HR is natural log HR; analytic_HR is unavailable with log_only_overflow status beyond float64; analytic_p is the invariant original Wald P. Direct numerical columns are retained. Score and score quantiles retain raw units; standardized scores and age-orthogonal residuals use population SD (ddof=0); normalized_density is unitless (peak 1); age is years, rank and Harrell's C are unitless, and n/n_events are counts. Context rows include the 44 original clock HRs, public Synapse syn61832897 author entries, NHANES III PhenoAge intervals and the binary-exposure smoking reference HR (Thun et al., 2013).
- Row grain: One context record, score-state quantile, residual KDE grid coordinate, or declared dose row per atomic asset.
- Population and exclusions: The declared complete-case NHANES III PhenoAge mortality frame, the 44 declared settings for context, and the frozen public Synapse syn61832897 author snapshot; no extra figure-stage exclusion.
- Producer stage: 06.calculate_figure_source_data.
- Source ownership: every CSV has the same stem as its rendered asset; role-tagged rows retain multiple plotted grains without unrelated frames.
- Scientific limitations: Retrospective mechanistic comparisons do not establish general validity; age blending is not rank invariant, dose grids have no selected winner, and the smoking reference is a binary-exposure HR shown beside per-SD clock HRs.
- atomic inventory: 5 owned CSV payloads for 10 registered assets.

<!-- BEGIN MAPPING-DERIVED SOURCE DATA CONTRACT -->
```json
{"assets":["mf1_challenge_leaderboard","mf1_hr_context","mf1_monotone_schematic","mf1_monotone_before_after_schematic","mf1_nhanes_monotone_spacing","mf1_nhanes_monotone_hr_dose","mf1_age_blend_schematic","mf1_age_blend_before_after_schematic","mf1_nhanes_age_blend_residual","mf1_nhanes_age_blend_hr_dose"],"group":"main_figure_1","mapping_version":"5.4.0","owned_payloads":["main_figure_1/mf1_hr_context.csv","main_figure_1/mf1_nhanes_monotone_spacing.csv","main_figure_1/mf1_nhanes_monotone_hr_dose.csv","main_figure_1/mf1_nhanes_age_blend_residual.csv","main_figure_1/mf1_nhanes_age_blend_hr_dose.csv"],"producers":{"main_figure_1/mf1_hr_context.csv":"06.calculate_figure_source_data","main_figure_1/mf1_nhanes_age_blend_hr_dose.csv":"06.calculate_figure_source_data","main_figure_1/mf1_nhanes_age_blend_residual.csv":"06.calculate_figure_source_data","main_figure_1/mf1_nhanes_monotone_hr_dose.csv":"06.calculate_figure_source_data","main_figure_1/mf1_nhanes_monotone_spacing.csv":"06.calculate_figure_source_data"},"selection_status":"atomic_inventory_not_final","shared_references":[]}
```
<!-- END MAPPING-DERIVED SOURCE DATA CONTRACT -->
