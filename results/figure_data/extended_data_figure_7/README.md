# Extended Data Figure 7 figure data

Mapping version: `5.4.0`. One CSV is owned by each quantitative atomic asset.

- Variables and units: HR and 95% model intervals are per population score SD; P is unitless; sample and event fields are counts (events are incident treated type 2 diabetes or atrial fibrillation in the MESA cohorts, deaths elsewhere).
- Row grain: One plotted dataset-clock score state per asset.
- Population and exclusions: All declared frames (the MESA frames from the co-author's aggregate tables); weakly identified and failed states remain labelled.
- Producer stage: 06.calculate_figure_source_data.
- Source ownership: every CSV has the same stem as its rendered asset; role-tagged rows retain multiple plotted grains without unrelated frames.
- Scientific limitations: Cohort arms can be dependent; model-based intervals are descriptive and P values are not importance rankings.
- atomic inventory: 10 owned CSV payloads for 10 registered assets.

<!-- BEGIN MAPPING-DERIVED SOURCE DATA CONTRACT -->
```json
{"assets":["edf7_gse224218_clock_intervals","edf7_nhanes_dnam_clock_intervals","edf7_tcga_skcm_clock_intervals","edf7_tcga_normal_clock_intervals","edf7_mesa_rna_t2d_clock_intervals","edf7_mgh_covid19_clock_intervals","edf7_mesa_proteome_t2d_clock_intervals","edf7_mesa_proteome_af_clock_intervals","edf7_nhanes_iii_clock_intervals","edf7_nhanes_iv_clock_intervals"],"group":"extended_data_figure_7","mapping_version":"5.4.0","owned_payloads":["extended_data_figure_7/edf7_gse224218_clock_intervals.csv","extended_data_figure_7/edf7_nhanes_dnam_clock_intervals.csv","extended_data_figure_7/edf7_tcga_skcm_clock_intervals.csv","extended_data_figure_7/edf7_tcga_normal_clock_intervals.csv","extended_data_figure_7/edf7_mesa_rna_t2d_clock_intervals.csv","extended_data_figure_7/edf7_mgh_covid19_clock_intervals.csv","extended_data_figure_7/edf7_mesa_proteome_t2d_clock_intervals.csv","extended_data_figure_7/edf7_mesa_proteome_af_clock_intervals.csv","extended_data_figure_7/edf7_nhanes_iii_clock_intervals.csv","extended_data_figure_7/edf7_nhanes_iv_clock_intervals.csv"],"producers":{"extended_data_figure_7/edf7_gse224218_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_mesa_proteome_af_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_mesa_proteome_t2d_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_mesa_rna_t2d_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_mgh_covid19_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_nhanes_dnam_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_nhanes_iii_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_nhanes_iv_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_tcga_normal_clock_intervals.csv":"06.calculate_figure_source_data","extended_data_figure_7/edf7_tcga_skcm_clock_intervals.csv":"06.calculate_figure_source_data"},"selection_status":"atomic_inventory_not_final","shared_references":[]}
```
<!-- END MAPPING-DERIVED SOURCE DATA CONTRACT -->
