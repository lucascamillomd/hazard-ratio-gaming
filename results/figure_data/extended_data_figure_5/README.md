# Extended Data Figure 5 figure data

Mapping version: `5.4.0`. One CSV is owned by each quantitative atomic asset.

- Variables and units: Each estimator has its own truth and unit: standard HR per population score SD and robust HR per fixed Z unit, so the two scales differ; ln HR ratios, bias, coverage and rejection rates are unitless; kurtosis is excess kurtosis; n and counts are participants, replicates or real frames.
- Row grain: One simulation cell/score state/estimator summary joined to its cell truth: truth-based metrics on the original score only, ln HR ratios (attacked / original) on attacked states only; the analytic line on standard age-blend rows and the real-frame kurtosis reference on monotone rows only.
- Population and exclusions: One synthetic data-generating family (base, high-collinearity and misspecified scenarios), 400 replicates per cell; no study participants. The real-kurtosis reference counts monotone fixed-attack frames with n within a factor of two.
- Producer stage: 06.calculate_figure_source_data.
- Source ownership: every CSV has the same stem as its rendered asset; role-tagged rows retain multiple plotted grains without unrelated frames.
- Scientific limitations: Exploratory and post hoc; describes one synthetic family and is not a calibration claim. The age-blend line is an algebraic identity of the production reparameterization, numerically verified, not an empirical finding; the kurtosis comparison is descriptive, not a test.
- atomic inventory: 5 owned CSV payloads for 5 registered assets.

<!-- BEGIN MAPPING-DERIVED SOURCE DATA CONTRACT -->
```json
{"assets":["edf5_known_hr_original_recovery","edf5_known_hr_monotone_ratio","edf5_known_hr_age_blend_ratio","edf5_known_hr_size_bias","edf5_known_hr_size_monotone_ratio"],"group":"extended_data_figure_5","mapping_version":"5.4.0","owned_payloads":["extended_data_figure_5/edf5_known_hr_original_recovery.csv","extended_data_figure_5/edf5_known_hr_monotone_ratio.csv","extended_data_figure_5/edf5_known_hr_age_blend_ratio.csv","extended_data_figure_5/edf5_known_hr_size_bias.csv","extended_data_figure_5/edf5_known_hr_size_monotone_ratio.csv"],"producers":{"extended_data_figure_5/edf5_known_hr_age_blend_ratio.csv":"06.calculate_figure_source_data","extended_data_figure_5/edf5_known_hr_monotone_ratio.csv":"06.calculate_figure_source_data","extended_data_figure_5/edf5_known_hr_original_recovery.csv":"06.calculate_figure_source_data","extended_data_figure_5/edf5_known_hr_size_bias.csv":"06.calculate_figure_source_data","extended_data_figure_5/edf5_known_hr_size_monotone_ratio.csv":"06.calculate_figure_source_data"},"selection_status":"atomic_inventory_not_final","shared_references":[]}
```
<!-- END MAPPING-DERIVED SOURCE DATA CONTRACT -->
