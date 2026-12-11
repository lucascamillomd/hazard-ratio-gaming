# MESA contribution (dbGaP phs000209 / phs001416), aggregate per-clock results

Exploratory external-cohort runs of this repository's fixed attacks, produced with the
vendored snapshot f58f692 (`hrgaming.analysis.gaming._fixed_attack_rows`, unchanged; fixed
orientation +1). Every row and every plotted mark is one clock in one frame; no
participant-level value is included. Frames with fewer than 11 events are not reported.

## Frames
| Frame | Clocks | Scorer | Endpoint | At risk / events |
|---|---|---|---|---|
| Proteome (pyaging, fold 1): treated T2D | 47 | pyaging | diabetes_treated | all 2976/305, female 1576/170, male 1400/135 |
| Proteome (pyaging, fold 1): AF | 47 | pyaging | afib | all 3286/61, female 1718/27, male 1568/34 |
| PBMC RNA-seq (selected sample): treated T2D | 4 | pyaging | diabetes_treated | all 1010/98 |

- **Proteome:** MESA exam 1 Olink Explore 3072 plasma (n = 3,290 scored). PAC and the 46
  OrganAge models (gen1 years, gen2 log-hazard; Olink-3072 coefficients, fold 1 = pyaging
  `organage*olink3000*`) scored with pyaging 0.6.2 through this repository's pinned loader;
  duplicate assays averaged, per-assay median imputation. Female/Male models are fitted in
  their own sex frame; all others in the pooled frame.
- **PBMC RNA-seq:** TOPMed MESA exam 1 PBMC, RNA-SeQC integer gene read counts (closest to
  the STAR counts used upstream), one sample per participant (n = 1,124). Clocks tAge,
  tAge mortality, Pasta, REG via `hrgaming.scoring.pyaging.score_cohort`. **Selected
  sample:** 0 MI and 0 hard CHD (cohort: 3.1% and 4.2%), 17 deaths (cohort 10.8%), 65%
  also sampled at exam 5; T2D rates match the cohort. Original HRs are therefore not
  association estimates; the frame illustrates the attack mechanics only.
- **Endpoints:** incident treated T2D (MESA TimeToDiabetes `dmittt`; prevalent diabetes
  excluded) and incident AF (MesaAfibEvents; prevalent AF excluded). Follow-up truncated at
  the last time both events and censorings are observed. Age-adjusted Cox, HR per SD.

## Attacks
`log1p_x50` (upstream monotone: log1p of the shifted-positive score applied 50 times) and
the age blend at w = 0.99 (upstream fixed attacks), plus the weaker **`log1p_x1`** (log1p
applied once) and **w = 0.5 and 0.8** (additions, not part of the prespecified analysis).
The age blend keeps the age-adjusted z, so p is identical across w; the monotone warps
change z.

## Files
- `mesa_gaming_results.csv`: `results/tables/all_gaming_results.csv` columns plus exact
  `neg_log10_original_p` / `neg_log10_attacked_p` (from z; no underflow).
- `mesa_per_clock_tables.md`: per-clock tables per frame (`*` = fit not ok).
- `figures/<asset>/{svg,pdf,tiff,png}` + `source_data/<asset>.csv`: MESA versions of
  Main Fig. 2 a/b (`mesa_mf2_*`: log1p, w=0.99) and the weak attacks on their own scale
  (`mesa_weak_attacks_*`: log1p once, w=0.5, 0.8). Fold change = attacked / original HR
  (< 1 where the original HR is < 1: amplified inverse association).

## Upstream stage 04-06 tables (`stage04_06/`)
Robust HR validation, R²_D, full dose sweeps, PH tests, forest CIs and ED Fig. 9 martingale
source data for 12 frames: proteome Conventional/Organismal gen1/gen2 (Olink-3072 fold 1) x
treated T2D and AF, and the 4 PBMC RNA clocks x treated T2D. Produced by this repository's
per-frame functions, unchanged, in the exact `results/tables/` column schemas
(`hrGaming/04m_run_upstream_producers.py`). Differences from an in-repository run:
- **Dataset labels** carry the endpoint (`MESA_e1_proteome_T2D`, `MESA_e1_proteome_AF`,
  `MESA_e1_rnaPBMC_selected_T2D`), because R²_D and sweeps are keyed on dataset + clock.
  `frames.tsv` maps each label to its endpoint, n and events.
- **PH q-values** are Benjamini–Hochberg within the MESA family (12 frames x 3 states = 36),
  not the repository's family; recompute after merging if one family is wanted.
- **Martingale bins** have n_bin >= 11; `z_min` / `z_max` are blank (single participants'
  values are not exported). Bootstrap bands use seed 42 + the frame's position among these
  12 (so they are equivalent to, not bit-identical with, an in-repository run); no
  effective-config JSON (it binds to the repository's own config and registry).
- `extended_data_figure_8_ph.csv` is built from the PH table as the repository does, without
  its family validator (which expects the repository's own frames). The other stage-06
  figure-source producers can be rerun after merging, from these tables.

- `frame_diagnostics.csv`: the repository's `frame_row` per frame, `results/tables/` schema.
  MESA has no pyaging fill report, so all fill columns are empty; `min_subject_attacked_z`
  (one participant) is blank; the bottom-1% variance share would be blanked if its tail
  covered < 11 people (it covers 11-33 here); `n_time_from_interview` = 0.
- `score_age_correlation.csv` (not a repository table, requested by its author): Pearson
  and Spearman correlation with age of each score state (original, monotone log1p_x50,
  age blend w = 0.99, built with `selected_states.score_states`) per frame.

- `age_residualization.csv`: the repository's `build_age_residualization_source`
  (Extended Data Fig. 7 source), unchanged except that its final row ordering by the
  repository's registered frames is skipped (rows are already in frame x state order);
  `AGE_RESIDUALIZATION_COLUMNS` schema.


## Caveats
Clocks within a frame share participants; no test across clocks. Proteome and RNA frames
are both MESA exam 1 with partly overlapping participants, so they are not independent
replicates. AF in RNA is not reported (26 events, low power). Generated by `hrGaming/03d_export_upstream.py` at
source commit 59c73b1.
