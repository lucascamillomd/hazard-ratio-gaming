# Main Figure 2 figure data

Mapping version: `5.4.0`. One CSV is owned by each quantitative atomic asset.

- Variables and units: Standard HR is per population score SD; robust HR is per fixed Z = √12 (U − 0.5) unit. C, ΔC, HR ratios, ranks and P values are unitless; age is years.
- Row grain: One declared frame/attack or frame/state/age-block rule; the schematic contains fitted quantile and knot rows.
- Population and exclusions: All declared complete-case frames and every declared fit state, including weakly identified and unavailable values.
- Producer stage: 06.calculate_figure_source_data.
- Source ownership: every CSV has the same stem as its rendered asset; role-tagged rows retain multiple plotted grains without unrelated frames.
- Scientific limitations: Descriptive model-based comparisons do not establish calibration, superiority, external validity or simultaneous inference.
- atomic inventory: 6 owned CSV payloads for 7 registered assets.

<!-- BEGIN MAPPING-DERIVED SOURCE DATA CONTRACT -->
```json
{"assets":["mf2_hr_ratio_settings","mf2_hr_ratio_distribution","mf2_hr_ratio_vs_delta_c","mf2_robust_schematic","mf2_robust_hr_comparison","mf2_standard_vs_robust_original_hr","mf2_recommendations"],"group":"main_figure_2","mapping_version":"5.4.0","owned_payloads":["main_figure_2/mf2_hr_ratio_settings.csv","main_figure_2/mf2_hr_ratio_distribution.csv","main_figure_2/mf2_hr_ratio_vs_delta_c.csv","main_figure_2/mf2_robust_schematic.csv","main_figure_2/mf2_robust_hr_comparison.csv","main_figure_2/mf2_standard_vs_robust_original_hr.csv"],"producers":{"main_figure_2/mf2_hr_ratio_distribution.csv":"06.calculate_figure_source_data","main_figure_2/mf2_hr_ratio_settings.csv":"06.calculate_figure_source_data","main_figure_2/mf2_hr_ratio_vs_delta_c.csv":"06.calculate_figure_source_data","main_figure_2/mf2_robust_hr_comparison.csv":"06.calculate_figure_source_data","main_figure_2/mf2_robust_schematic.csv":"06.calculate_figure_source_data","main_figure_2/mf2_standard_vs_robust_original_hr.csv":"06.calculate_figure_source_data"},"selection_status":"atomic_inventory_not_final","shared_references":[]}
```
<!-- END MAPPING-DERIVED SOURCE DATA CONTRACT -->
