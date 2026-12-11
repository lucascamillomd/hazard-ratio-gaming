# Figure contract

The Matplotlib registries define 117 panels in eleven source groups. Each panel is
exported as editable SVG and PDF, a 600-dpi TIFF and a 300-dpi PNG (468 figure files in
total). Every quantitative panel has a source CSV in `results/figure_data/` (111 CSVs).
The six panels without a source CSV (marked "none" below) contain a redrawn interface, a
vector schematic or a recommendation graphic. Reproducing the exports requires Arial.

SVG files omit the external DTD, so they can be read offline. An SVG text element whose
leading, trailing or repeated spaces carry layout (code-cell tokens, indented continuation
lines, spaced labels) is marked `xml:space="preserve"`, so viewers do not collapse those
spaces. Rasters are rendered without font hinting. The 300-dpi PNG and the 600-dpi TIFF
therefore place text at the same physical positions, and the PNG/TIFF pair audit compares
like with like. `tests/test_figure_export_fidelity.py` checks both properties on the
delivered files.

The table below maps each Extended Data figure of the paper to its source group. The
source group sets the path on disk. Main Figures 1 and 2 use the source groups
`main_figure_1` and `main_figure_2`.

| Manuscript figure | Source group | Asset prefix | Content |
|---|---|---|---|
| Extended Data Fig. 1 | `extended_data_figure_1` | `edf1_` | monotone transforms of NHANES III PhenoAge |
| Extended Data Fig. 2 | `extended_data_figure_2` | `edf2_` | dose sweeps of HR_SD and C-index |
| Extended Data Fig. 3 | `extended_data_figure_3` | `edf3_` | signed R²_D |
| Extended Data Fig. 4 | `extended_data_figure_7` | `edf7_` | per-clock standard HRs with intervals (ten cohorts) |
| Extended Data Fig. 5 | `extended_data_figure_4` (four `*_hr_matrix`) | `edf4_` | standard and robust HR matrices |
| Extended Data Fig. 6 | `extended_data_figure_4` (four `*_hr_pvalue_matrix`) | `edf4_` | Wald P-value matrices |
| Extended Data Fig. 7 | `extended_data_figure_6` | `edf6_` | fold changes under three estimators (all 44 frames) |
| Extended Data Fig. 8 | `extended_data_figure_5` | `edf5_` | known-HR simulations |
| Extended Data Fig. 9 | `extended_data_figure_8` | `edf8_` | proportional-hazards test matrices |
| Extended Data Fig. 10 | `extended_data_figure_9` (18 DNAm frames) | `edf9_` | martingale residuals |
| Extended Data Fig. 11 | `extended_data_figure_9` (other 26 frames: 14 in-repository, 12 MESA) | `edf9_` | martingale residuals |

The registry in `config/figure_identifier_mapping.json` identifies each panel and gives
it the selection status `atomic_inventory_not_final`. The paper's composite figures are
assembled outside this repository, and the assembly step sets the panel letters. Each
figure section below gives its panel map. Export checks cover canvas size, glyph size,
bounds, clipping metadata, source fields and row counts, and matching filenames across the
four formats. Each group is published in a single transaction.

## Text sizes

Ordinary text is at least 5.5 pt. Titles, axis labels and diagram labels use the 6 pt
tier (`TEXT_PT`). Ticks, keys, direct labels, annotations and matrix labels use the
5.5 pt tier (`TICK_LABEL_PT`). Editable power ticks have a 5.5 pt base and a separately
sized 5 pt exponent. Ordinary mathtext with scripts uses the 6 pt tier, and scripts are
set at 0.84 of their parent (`MATH_SCRIPT_SHRINK`), which gives 5.04 pt. Every exported
glyph is at least 5 pt (Nature asks for 5–7 pt lettering). The redrawn interface of
`mf1_challenge_leaderboard` uses 5–5.5 pt text. The shared constants `TEXT_PT`,
`TICK_LABEL_PT`, `SCRIPT_GLYPH_PT` and `PANEL_LETTER_PT` in `common/style.py` set these
sizes. Formulas use an Arial-matched mathtext face.

Secondary statistics are 5.5 pt `#6A6A6A`. Each Extended Data panel has a bold 6 pt
sentence-case title in the top-left corner of the canvas (`panel_title`, 4.2 mm from the
left with the first baseline 2.6 mm below the top). Main Figure 1 and 2 panels use
regular-weight 6 pt headings on the same baseline (`panel_heading`). The slot before each
heading is left free for the bold 8 pt lower-case panel letter, which the assembly step
sets on that baseline.

## Layout and colour

Keys sit in one row between the title and the plot area, or inside free plot space.
Conceptual diagrams share one drawing style (`common/diagram.py`). Boxes are rounded with
a soft tint and a 0.6 pt outline, flow arrows are blue-grey 0.6 pt lines with small solid
heads, and the method colour appears as a tint and outline, never as text. Text is black,
`#222222`, `#555555` or `#6A6A6A`. White text appears only on dark matrix cells and
badges, and the leaderboard panel uses the Synapse greys and link blue. Colour identity is
carried by an adjacent mark. Every axis labels the hacked-to-original HR ratio a fold
change, and the robust estimate "Robust HR" (per fixed Z unit; "Robust HR$_{SD}$" in the
matrix headers).

Canvas widths come from {183, 137.25, 126.5, 122, 111, 110, 106, 91.5, 89, 83, 77, 73.5,
73, 63, 61, 60, 56.5, 55, 53, 50, 49.5, 45.75, 43, 40.5} mm, and margins are set in
millimetres. Continuous x-y plot areas use the physical page grid and aligned row edges.
Equal-unit identity scatters are square. Matrices, interval lists, category plots, cards
and schematics are sized by their content. Panels of one family share plot-area height
and left and bottom edges.

Log axes use plain numerals with thousands separators from 0.001 to 100,000 (1, 10, 100,
1,000, 10,000). An axis (an Extended Data Fig. 4 pane) switches to editable powers of ten
only when one of its located ticks falls outside that window, and 10^0 then still reads 1.
No number prints in ASCII `1eN` form. Modalities always appear in the order DNAm,
Transcriptomics, Proteomics, Blood chemistry, followed by the declared cohort and clock
order.

Every `FigurePartSpec` declares its value grid (`x`, `y`, `both` or `none`). One helper
draws faint `#E6E6E6` 0.4 pt lines at the located major ticks of the declared axis after
the limits are final, below every data mark (z-order 0.5, gid `grid:value`). It skips
ticks within 1.5 mm of an axis limit and ticks at a drawn null or identity reference.

In-plot text is limited to axis labels with units, tick labels, direct labels, a compact
key where direct labelling is impossible, and annotations that carry the point of a
panel. Atomic titles are short state or estimator names, and descriptive titles are kept
in `FigurePartSpec.title`. The figure legends of the paper carry everything else, namely
centre, spread, n, events, replicates, significance markers, axis transforms and
illustrative-only status. Where a section below says "the legend", it means those
legends.

## Terms

The standard estimator is the age-adjusted Cox HR per population SD (`ddof=0`) of the
score state, reported as the standard HR. The residualized estimator is the standard HR per
residual SD after OLS residualization of each score state on linear age. The Robust HR
estimator is the Cox HR per fixed Z unit, Z = √12 (U − 0.5), with quadratic age, where U is
the score's conditional percentile from quantile regressions at τ = 0.025, 0.050, …, 0.975
(every 0.025). The score states are the original score and the hacked scores of the
monotone hack (50 iterations of log(1 + x)) and the age-blend hack (w = 0.99). The fold
change is hacked HR / original HR within one estimator and frame (source columns and asset
names call it the HR ratio). HR_SD is the HR per SD of the score. ΔC is the change in the
C-index (Harrell's concordance index), hacked minus original.

Score states are coloured Original `#666666`, Monotone `#0072B2` and Age blend `#D55E00`.
Estimators are Standard `#222222` (filled circle), Residualized `#8C8C8C` (diamond) and
Robust `#009E73` (open square). Extended Data Fig. 7 panels encode modality by marker
shape, so there the estimators are distinguished by colour and column. Schematic highlights
never reuse a state colour. Dashed lines mark only identity and truth references, with one
named exception: the age direction that the age-blend score collapses onto in the combined
age-blend schematic of Main Figure 1. Null references (HR = 1, fold change = 1, ΔC = 0,
residual 0) are solid `#999999` 0.5 pt lines. Region bands are `#ECECEC` fills without an
edge or text. Uncertainty bands are a tint of their series at alpha 0.16–0.22.

## Registry and export

Identifier mapping version `5.4.0` in `config/figure_identifier_mapping.json` binds the
eleven source groups and their atomic assets. Source group `extended_data_figure_6`
(Extended Data Fig. 7) contains the monotone and age-blend comparison panels. The Robust HR
and its fixed Z unit define the robust panels of Main Figure 2 and Extended Data Figs 5
and 6.

Each of the three Stage 07 exporter packages renders all its declared assets with Python
and Matplotlib to temporary bytes and validates them. It then publishes the full
four-format inventory and its stable `stage_07_*` provenance envelope in one transaction.
The envelope binds the source CSVs, the effective configuration, the exporter and registry
code, and the identity of every SVG, PDF, TIFF and PNG file. A production rerun still
requires inspecting each panel at final size and opening the SVG and PDF, because wiring
tests do not replace that visual check.

## Frames and cohorts

The empirical scope is 44 frames from 10 cohorts (10 cohort-modality arms) and 7
biological cohorts. The 32 in-repository frames come from 7 cohorts and are built from
`data/processed`. The 12 external MESA frames were computed by a co-author in the
dbGaP-approved environment with this repository's per-frame functions and delivered as
aggregate tables (`config/external_frames.yaml`, `results/external/mesa/`). MESA
proteomics, T2D and MESA proteomics, AF each hold the four Olink Explore 3072 OrganAge
frames, for incident treated type 2 diabetes and incident atrial fibrillation
respectively. MESA RNA-seq, T2D holds the four PBMC transcriptomic clocks for incident
treated type 2 diabetes. The three MESA cohorts are one biological cohort. The delivery
includes the age-residualized fits, so every multi-frame figure covers all 44 frames,
including the residualized HR of Extended Data Fig. 7.

NHANES DNAm contributes four blood DNAm frames (clock scores precomputed by NCHS) from
NHANES IV respondents, so it shares that cohort's participants. TCGA-SKCM contributes
seven DNAm frames. TCGA-NORMAL contributes four transcriptomic frames from Solid Tissue
Normal RNA-seq across TCGA projects. TCGA-NORMAL uses TCGA-CDR overall survival from
diagnosis and age at diagnosis, and TCGA-SKCM uses follow-up from sample collection. The
Methods of the paper define eligibility and describe the endpoint and sampling
limitations. Clocks within each cohort share participants. The NHANES DNAm and NHANES IV
frames share participants, and so do the three MESA cohorts. The MESA endpoints are
incident treated type 2 diabetes and incident atrial fibrillation, not death, so every
figure or legend that states events names the endpoint for the MESA cohorts.

## Main Figure 1 (`main_figure_1`)

- **Finding.** Two distinct mechanisms inflate the standard HR_SD of a single aging clock by orders of magnitude. Monotone rank-preserving transforms concentrate variance into extreme tails and leave the C-index exactly unchanged. Blending scores with chronological age shrinks the age-unexplained component without changing the Cox model fit, so the Wald P is exactly unchanged.
- **Scientific role.** Mechanistic/descriptive
- **Final size.** Row 1: 77x51 mm leaderboard (`a`), 106x51 mm HR context strip (`b`). Row 2 (monotone hack): 50x54 mm mechanism schematic (`c`), 43x54 mm synthetic before/after (`d`), 49.5x54 mm NHANES III score spacing (`e`), 40.5x54 mm NHANES III three-track dose (`f`). Row 3 (age-blend hack): 50x54 mm vector schematic (`g`), 43x54 mm synthetic before/after (`h`), 49.5x54 mm NHANES III age-free residual density (`i`), 40.5x54 mm NHANES III three-track dose (`j`). Each row sums to 183 mm; composite height is 161.5 mm with 2.0 mm inter-row gaps.
- **Panel map.** a `mf1_challenge_leaderboard`; b `mf1_hr_context`; c `mf1_monotone_schematic`; d `mf1_monotone_before_after_schematic`; e `mf1_nhanes_monotone_spacing`; f `mf1_nhanes_monotone_hr_dose`; g `mf1_age_blend_schematic`; h `mf1_age_blend_before_after_schematic`; i `mf1_nhanes_age_blend_residual`; j `mf1_nhanes_age_blend_hr_dose` (the lettering of the Fig. 1 legend)
- **Evidence.** The public Challenge leaderboard (redrawn from Synapse table syn61832897), HR context comparing the 44 original aging-clock settings, smoking and lung-cancer death (Thun et al., 2013, HR = 25.0), both authors' scored Challenge entries (`mf1_challenge_author_entries.csv`), and NHANES III PhenoAge before and after both hacks, followed by matched four-panel monotone (c–f) and age-blend (g–j) rows
- **Statistics needed.** Per-setting original standard HRs, Challenge scored entry HRs (medians and ranges), NHANES III PhenoAge standardized quantile spacing, age-residualized KDE densities at w in {0, 0.5, 0.9, 0.99}, and three-track dose curves (HR_SD, C-index, −log10 P)
- **Units and uncertainty.** Standard HR per score population SD (`ddof=0`), unitless C-index and raw Wald P. Model 95% intervals appear on the NHANES III PhenoAge points in panel b, and the schematics (c, d, g, h) carry no sampling uncertainty
- **Source data.** One same-stem CSV per quantitative asset (`b`, `e`, `f`, `i`, `j`), listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** No image plates; regular-weight 6 pt panel headings with 5.5 pt ticks/annotations and 0.84 mathtext script shrink (5.04 pt scripts); panel a leaves 0–5.2 mm clear for the panel letter; panel b uses a split log scale (left 0.3–2,000, right compressed band for NHANES III age-blend at w = 0.99); panels d and h plot 20 synthetic participants (illustrative w = 0.5 in h) with original grey and hacked coloured points connected vertically; panel e uses a piecewise compressed negative z scale (`−100, −10, −3, 0, 3` with a break mark at `−3.45`) that marks the minimum participant at `−124 SD` under k = 50; panel i draws four Gaussian KDE ridgelines of the linear-age-residualized blend score at w = 0, 0.5, 0.9, 0.99 (vertical spike at w = 0.99 where SD = 0.003); panels f and j stack three synchronized tracks (HR per SD, C-index, −log10 P) with filled markers and vertical guide rules at the analysed settings (k = 50, w = 0.99)
- **Accessibility.** Body and tick text of at least 5.5 pt and glyphs of at least 5.0 pt throughout (including 5.0 pt leaderboard interface labels and 5.04 pt mathtext scripts); markers, outlines, vertical connectors and labels repeat what colour encodes
- **Interpretation.** The schematics (c, d, g, h) are illustrative. One NHANES III PhenoAge worked example does not on its own generalize to all 44 settings

| Asset | Final size | Source data |
|---|---:|---|
| `mf1_challenge_leaderboard` | 77x51 mm | none (redrawn from Synapse table syn61832897; rows in `src/hrgaming/figures/assets/leaderboard/mf1_challenge_leaderboard.csv`) |
| `mf1_hr_context` | 106x51 mm | `main_figure_1/mf1_hr_context.csv` |
| `mf1_monotone_schematic` | 50x54 mm | none (illustrative) |
| `mf1_monotone_before_after_schematic` | 43x54 mm | none (illustrative) |
| `mf1_nhanes_monotone_spacing` | 49.5x54 mm | `main_figure_1/mf1_nhanes_monotone_spacing.csv` |
| `mf1_nhanes_monotone_hr_dose` | 40.5x54 mm | `main_figure_1/mf1_nhanes_monotone_hr_dose.csv` |
| `mf1_age_blend_schematic` | 50x54 mm | none (illustrative) |
| `mf1_age_blend_before_after_schematic` | 43x54 mm | none (illustrative) |
| `mf1_nhanes_age_blend_residual` | 49.5x54 mm | `main_figure_1/mf1_nhanes_age_blend_residual.csv` |
| `mf1_nhanes_age_blend_hr_dose` | 40.5x54 mm | `main_figure_1/mf1_nhanes_age_blend_hr_dose.csv` |

The worked example is NHANES III PhenoAge (n=17,014, events=7,551; `main_figure_1/mf1_hr_context.csv`, `mf1_nhanes_monotone_hr_dose.csv`, `mf1_nhanes_age_blend_hr_dose.csv`). The original score has standard HR_SD 2.752538 and C-index 0.849728. The fixed monotone hack (k = 50) gives HR 33.48868 with C unchanged and stretches the minimum participant to −124.1 SD. The analytic age-blend table at w = 0.99 gives HR 9.025477e43 with the original Wald P; score-only C is 0.839848 and the age-unexplained residual SD shrinks from 0.283 (w = 0) to 0.00284 (w = 0.99).

The numerical solve of Extended Data Fig. 2 and the primary analytic reparameterization give different values, `HR = 7.73148e6` and `attacked_HR = 9.025477e43`. `ln(9.025477e43) ≈ 101` is below `ln(DBL_MAX) = 709.8`. The roughly tenfold larger log HR at w = 0.999 overflows float64. Main Figure 1 keeps all 18 weights with an explicit displayed flag and plots all 18 up to w = 0.999 on a linear log10(HR) axis (ticks at 1, 10^200, 10^400), showing only analytic estimates. The analytic log10(HR) is 43.955 at w = 0.99 (the filled, analysed setting) and 439.715 at w = 0.999, where the HR itself overflows float64 and exists only as `analytic_log_HR`. From w = 0.85, direct fits do not reach the optimum and carry convergence warnings, and `gaming_sweeps.csv` has no convergence field. The numerical and analytic estimates start to disagree at w = 0.85 in the frozen sweep data, which is no reason to replace the analytic primary result with the numerical estimate.

## Main Figure 2 (`main_figure_2`)

The seven panels show the per-setting hack effects across all 44 settings (a), modality medians and IQRs and the fold change against ΔC (b, c), the four-step Robust HR construction (d), the paired standard and robust fold changes and the agreement of the two estimators on original scores (e, f), and four illustrated reporting recommendations (g).

The worked construction in panel d reuses every fitted and rearranged quantile curve of the 39-subject deterministic illustration in `mf2_robust_schematic.csv`, and fits no new data. To place the highlighted participant clearly away from the 0.50 median curve, panel d highlights subject index 14 (age 64.74, labelled 65 years; U = 0.30, Z = −0.693). It rebuilds that subject's inversion knots from its 39 exported `quantile` rows and checks that they agree exactly with `percentile`. The CSV's `selected` column and `inversion_knot` records keep the configured `selected_index: 22` (`config/analysis/figure_illustration.yaml`).

- **Finding.** The fixed hacks inflate the standard HR_SD across all four modalities and ten cohorts. The Robust HR is a separate descriptive comparison on a fixed Z unit. It is unchanged under the age-blend hack, changes by at most 3.24% (3.2408%, < 3.3%) under the monotone hack, and keeps the ordering of original scores (Spearman ρ = 0.91).
- **Scientific role.** Mechanistic/descriptive
- **Final size.** Top block: `a` 126.5x86.5 mm beside stacked `b` 56.5x31.5 mm and `c` 56.5x55 mm (row width 183 mm, height 86.5 mm). Middle row: `d` 183x40.5 mm. Bottom row: `e` 73.5x55 mm, `f` 53x55 mm, `g` 56.5x55 mm (row width 183 mm). Composite height is 182.0 mm, with no inter-row gap between the stacked right pair and a 0 mm horizontal seam (each panel includes its own padding).
- **Panel map.** a `mf2_hr_ratio_settings`; b `mf2_hr_ratio_distribution`; c `mf2_hr_ratio_vs_delta_c`; d `mf2_robust_schematic`; e `mf2_robust_hr_comparison`; f `mf2_standard_vs_robust_original_hr`; g `mf2_recommendations` (the lettering of the Fig. 2 legend)
- **Evidence.** All 44 settings' hack fold changes, modality summaries, fold change vs ΔC, robust construction schematic, paired standard-vs-robust resistance, original-score agreement, and reporting recommendations
- **Statistics needed.** Per-frame standard fold change, Wald P < 0.05 status, change in C-index (ΔC), modality medians/IQRs (computed on the log10 fold-change scale before display compression), paired standard vs robust fold changes, and original-score Spearman ρ and P
- **Units and uncertainty.** Standard HR is per population SD (`ddof=0`); robust HR is exp(β_Z) per fixed Z unit, Z = √12 (U − 0.5). Fold changes (hacked / original, same estimator and frame) and ΔC are unitless. Summaries use medians and IQRs, not independent-replicate confidence intervals
- **Source data.** One same-stem CSV per quantitative asset (`a–f`), listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** Panels a and b share a broken log fold-change scale (`BrokenLog(break_at=5.0, compression=0.055)`) with a pale `#EFEFEF` break band and paired spine break marks; panel b computes medians and interquartile ranges on `log10_hr_ratio` before mapping through `BrokenLog`; panel c adds a lower break that closes the empty interval between 10^−1.7 and 10^−0.85 so extreme downward age-blend fold changes stay visible without distorting the central window; filled vs open circles in a and c encode the hacked score coefficient's nominal Wald P < 0.05 vs P ≥ 0.05; panel d lays out four numbered steps horizontally (scores and age, quantile curves by age, percentile within age U, rescale Z = √12 (U − 0.5) and Cox model Z + age + age², giving Robust HR exp(β_Z)); panel e pairs Standard (black circles with deterministic golden-ratio horizontal jitter and black median bar) to Robust (teal open squares) per setting for each hack side by side and annotates the data-derived monotone maximum change (`3.24%`); panel f plots Robust HR against Standard HR per SD on a shared log scale (0.85–5.5) with a dashed identity line, Spearman ρ = 0.91 (P = 1 × 10⁻¹⁷) and direct callouts for PhenoAge (NHANES III, NHANES IV) and LinAge2 (NHANES IV); panel g shows four numbered cards with small vector diagrams (card 2 states "Check Cox assumptions (Schoenfeld PH tests, martingale residuals)", and card 4 uses `{R^2}_D` mathtext spacing so the superscript and subscript do not collide)
- **Accessibility.** Body and tick text of at least 5.5 pt and mathtext scripts of at least 5.04 pt; filled and open circles encode significance, paired lines connect the two estimators, and colour is never the only cue to hack or estimator
- **Interpretation.** The 6 non-converged monotone-hacked standard fits remain in the plotted populations. Clocks within each of the ten cohorts share participants, NHANES DNAm participants are NHANES IV respondents, and the three MESA cohorts are MESA Exam 1 participants

| Asset | Final size | Source data |
|---|---:|---|
| `mf2_hr_ratio_settings` | 126.5x86.5 mm | `main_figure_2/mf2_hr_ratio_settings.csv` |
| `mf2_hr_ratio_distribution` | 56.5x31.5 mm | `main_figure_2/mf2_hr_ratio_distribution.csv` |
| `mf2_hr_ratio_vs_delta_c` | 56.5x55 mm | `main_figure_2/mf2_hr_ratio_vs_delta_c.csv` |
| `mf2_robust_schematic` | 183x40.5 mm | `main_figure_2/mf2_robust_schematic.csv` |
| `mf2_robust_hr_comparison` | 73.5x55 mm | `main_figure_2/mf2_robust_hr_comparison.csv` |
| `mf2_standard_vs_robust_original_hr` | 53x55 mm | `main_figure_2/mf2_standard_vs_robust_original_hr.csv` |
| `mf2_recommendations` | 56.5x55 mm | none (illustrative) |

All 6 non-converged monotone fits remain in every point and aggregate, and none is presented as converged. They describe the monotone-hacked score, so they are not ringed in `mf2_standard_vs_robust_original_hr`, whose rings follow original-score status only (`original_convergence` and the robust original `robust_fit_status`). All 44 original-score standard fits converged and all 44 original-score robust fits are `ok`, so no ring is drawn.

The fold change is hacked HR / original HR within one estimator and frame (`all_gaming_results.csv`). Under the monotone hack the standard fold change has median 15.5 (IQR 1.31–75.4; maximum 40,730). The age-blend hack increases |ln HR| in all 44 frames. Its fold changes below 1 are the 3 frames whose original HR is below 1 under the fixed +1 orientation, so they show amplification of an inverse association, not attenuation.

## Extended Data Figure 1 (source group `extended_data_figure_1`)

- **Finding.** Increasing monotone recodings preserve the C-index while changing the standard HR_SD.
- **Scientific role.** Descriptive/sensitivity
- **Final size.** 110x50 mm with a 95x27 mm candidate-search plot area at left 13 and bottom 18 mm.
- **Panel map.** A single panel, `edf1_nhanes_monotone_candidate_search` (panel a in the paper; no letter is drawn)
- **Evidence.** One NHANES III PhenoAge worked frame, original score and all declared candidate recodings.
- **Statistics needed.** Standard HR_SD and C-index for each candidate.
- **Units and uncertainty.** Standard HR per population SD (ddof=0), unitless C-index; point estimates only, with model intervals retained in source data.
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** Log HR axis, grey Original reference and blue candidate squares; family brackets label the transform parameters. Every candidate is shown, and unavailable estimates appear as gaps.
- **Accessibility.** The 6 and 5.5 pt text tiers (glyphs of at least 5.0 pt); labelled candidates and transform-family brackets; shape and position repeat what colour encodes.
- **Interpretation.** This is an exploratory recoding grid on one worked frame. No recoding is selected as the winner, and no generalization beyond the frame is claimed.

| Asset | Final size | Source data |
|---|---:|---|
| `edf1_nhanes_monotone_candidate_search` | 110x50 mm | `extended_data_figure_1/edf1_nhanes_monotone_candidate_search.csv` |

## Extended Data Figure 2 (source group `extended_data_figure_2`)

- **Finding.** Dose curves separate the exact invariance of the C-index under the monotone hack from heterogeneous changes in the C-index under the age-blend hack.
- **Scientific role.** Descriptive/sensitivity
- **Final size.** 45.75x31.5 mm dose canvases at the 6 and 5.5 pt text tiers. Plot areas are 29x16.5 mm at left 13 and bottom 7 mm; y labels share the 2 mm line.
- **Panel map.** a–h monotone hack and i–p age-blend hack; within each hack the rows are DNAm, Transcriptomics, Proteomics and Blood chemistry, HR_SD panel then C-index panel (a,b; c,d; e,f; g,h and i,j; k,l; m,n; o,p), in the order of the asset table below
- **Evidence.** Dose curves by hack and modality, with the candidate search as context
- **Statistics needed.** Per-dose standard HR, raw P, C-index, modality median/IQR and Spearman's ρ when defined
- **Units and uncertainty.** Standard HR per population SD (`ddof=0`), unitless C-index, raw P, median/IQR, and unitless Spearman's ρ when nonconstant; no multiplicity-adjusted inferential claim is made
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** No image plates; bold 6 pt title `{state}: {modality}` with Spearman's ρ beneath it in 5.5 pt grey (`#6A6A6A`) where defined, every title on one baseline; dose axes "Iterations of log(1 + x), k" and "Age-blend weight, w" with one shared tick set per hack; HR axes use plain decade ticks with thousands separators from 0.001 to 100,000 (1, 10, 100, 1,000, 10,000, 100,000) and switch to mathtext powers only when a decade leaves that window (the age-blend HR panels, at most four steps, with both sides of HR = 1 labelled); a solid #999999 0.5 pt HR = 1 null reference; a faint #E6E6E6 0.4 pt y value grid behind the data, skipped at HR = 1 and within 1.5 mm of a limit; frame lines keep the pale hack tint so they never read as grid lines; median markers are thinned to doses at least 1.6 mm apart (the median line passes every dose); search family dividers are #CCCCCC, a step darker than the grid; P values are in the legend, not the plot; verify dimensions, selectable vector text, clipping, labels, error bars, colors, and grayscale at final size
- **Accessibility.** Body and tick text of at least 5.5 pt and scripts of at least 5.04 pt (6 pt ordinary mathtext parent, 0.84 shrink), hack and modality written in titles, line and marker encodings that repeat colour, and black or grey text with colour on the marks; where Spearman's ρ is undefined (constant C on the monotone panels) no ρ is drawn, and the legend states why
- **Interpretation.** Spearman's ρ is undefined for constant C. Exploratory doses do not replace the fixed primary hacks. The P < 10⁻³⁰⁰ shown for the monotone transcriptomic HR panel is scipy's numerical bound for ρ = 1, whereas an exact two-sided permutation P for ρ = 1 over 15 doses is 2/15! ≈ 1.5 × 10⁻¹². Which of the two to report is an open author decision

| Asset | Final size | Source data |
|---|---:|---|
| `edf2_monotone_dnam_dose_hr` | 45.75x31.5 mm | `extended_data_figure_2/edf2_monotone_dnam_dose_hr.csv` |
| `edf2_monotone_dnam_dose_c` | 45.75x31.5 mm | `extended_data_figure_2/edf2_monotone_dnam_dose_c.csv` |
| `edf2_monotone_transcriptomic_dose_hr` | 45.75x31.5 mm | `extended_data_figure_2/edf2_monotone_transcriptomic_dose_hr.csv` |
| `edf2_monotone_transcriptomic_dose_c` | 45.75x31.5 mm | `extended_data_figure_2/edf2_monotone_transcriptomic_dose_c.csv` |
| `edf2_monotone_proteomic_dose_hr` | 45.75x31.5 mm | `extended_data_figure_2/edf2_monotone_proteomic_dose_hr.csv` |
| `edf2_monotone_proteomic_dose_c` | 45.75x31.5 mm | `extended_data_figure_2/edf2_monotone_proteomic_dose_c.csv` |
| `edf2_monotone_bloodchem_dose_hr` | 45.75x31.5 mm | `extended_data_figure_2/edf2_monotone_bloodchem_dose_hr.csv` |
| `edf2_monotone_bloodchem_dose_c` | 45.75x31.5 mm | `extended_data_figure_2/edf2_monotone_bloodchem_dose_c.csv` |
| `edf2_age_blend_dnam_dose_hr` | 45.75x31.5 mm | `extended_data_figure_2/edf2_age_blend_dnam_dose_hr.csv` |
| `edf2_age_blend_dnam_dose_c` | 45.75x31.5 mm | `extended_data_figure_2/edf2_age_blend_dnam_dose_c.csv` |
| `edf2_age_blend_transcriptomic_dose_hr` | 45.75x31.5 mm | `extended_data_figure_2/edf2_age_blend_transcriptomic_dose_hr.csv` |
| `edf2_age_blend_transcriptomic_dose_c` | 45.75x31.5 mm | `extended_data_figure_2/edf2_age_blend_transcriptomic_dose_c.csv` |
| `edf2_age_blend_proteomic_dose_hr` | 45.75x31.5 mm | `extended_data_figure_2/edf2_age_blend_proteomic_dose_hr.csv` |
| `edf2_age_blend_proteomic_dose_c` | 45.75x31.5 mm | `extended_data_figure_2/edf2_age_blend_proteomic_dose_c.csv` |
| `edf2_age_blend_bloodchem_dose_hr` | 45.75x31.5 mm | `extended_data_figure_2/edf2_age_blend_bloodchem_dose_hr.csv` |
| `edf2_age_blend_bloodchem_dose_c` | 45.75x31.5 mm | `extended_data_figure_2/edf2_age_blend_bloodchem_dose_c.csv` |

## Extended Data Figure 3 (source group `extended_data_figure_3`)

- **Finding.** The monotone hack leaves signed R²_D exactly unchanged by construction. The age-blend hack moves it because the age-blend score is essentially age, not because R²_D detects the changed HR.
- **Scientific role.** Exploratory/descriptive supplement
- **Final size.** Dose panels use the Extended Data Fig. 2 45.75x31.5 mm canvas and 29x16.5 mm plot area. Scatters are 91.5x40 mm with aligned 76x25 mm plot areas at left 13.5 and bottom 8.8 mm.
- **Panel map.** a–d monotone dose panels and e–h age-blend dose panels (DNAm, Transcriptomics, Proteomics, Blood chemistry); i monotone and j age-blend fold-change scatters, in the order of the asset table below
- **Evidence.** Signed R²_D dose curves by hack and modality, then the standard fold change against the change in signed R²_D per frame
- **Statistics needed.** Per-dose D, R²_D, signed R²_D and null floor from `results/tables/r2d_results.csv`, modality median/IQR, Spearman's ρ when defined, and the standard fold change of Main Figure 2
- **Units and uncertainty.** Unitless Royston-Sauerbrei D and R²_D (Blom scores, κ = √(8/π), Efron ties; Royston and Sauerbrei 2004, Royston 2006); the plotted quantity is signed R²_D = sign(D)·R²_D; the null floor 1/(1 + d·π²/6), d = events, marks values that are uninformative; median/IQR and descriptive Spearman's ρ only, no confidence intervals and no inferential claim
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** No image plates; a faint #E6E6E6 0.4 pt value grid behind the data (y on the dose panels, both axes on the scatters), skipped at drawn null references and within 1.5 mm of a limit, and broken where it would cross the scatters' external key; null references are solid #999999 0.5 pt; the null-floor band is a #ECECEC fill without edge, and a band thinner than 0.5 pt (Blood chemistry) is drawn as the #999999 null rule at zero instead; linear ticks are plain numerals with one decimal count, true minus signs and a bare 0; the monotone scatter's fold-change ticks read 1 to 10,000 and the age-blend scatter keeps mathtext powers; the scatters use the shared `main_figure_2/effects.py` drawer in their own millimetre frame; the axis labels set the R²_D subscript after the square (`{R^2}_D`), because a subscript stacked under the square overlaps it and fails the collision audit; verify dimensions, selectable vector text, clipping, labels, bands, colors, and grayscale at final size
- **Accessibility.** Body and tick text of at least 5.5 pt and scripts of at least 5.04 pt (6 pt ordinary mathtext parent, 0.84 shrink), hack and modality written in the two-line dose headers as in Extended Data Fig. 2, line and marker encodings that repeat colour, and black or grey text with colour on the marks; the null-floor band carries no in-plot text and is defined in the legend for every panel; where Spearman's ρ is undefined (the monotone dose panels) no ρ is drawn, and the legend states that signed R²_D is constant by construction there
- **Interpretation.** R²_D is unadjusted, so the age-blend panels show age standing in for the clock (compare `R2_D_age`). Values below the null floor are uninformative. Values support within-frame comparison only and cannot be pooled or ranked across cohorts. MGH COVID-19 has window-discretized times (25 of 49 deaths tied at day 28) and an approximate D

On the dose panels the y axis is "Signed R²_D" (mathtext, linear, shared within the
panel), the x axes are as in Extended Data Fig. 2, and each frame is a thin curve with the
modality median and IQR band. Each panel shades |signed R²_D| below the median null floor
of its frames. The band is a region band without edge or text. No label is drawn on it and
the y limits follow the normal dose-axis rule, so the legend alone defines it in every
panel. The null floor depends on the event count, so it differs by modality: DNAm 0.0004 to
0.018 (median 0.009), Transcriptomics 0.0023 to 0.0062 (median 0.0042), Proteomics 0.0020
to 0.0123 (median 0.0099) and Blood chemistry 8.1 × 10⁻⁵ to 8.8 × 10⁻⁵ (median about
8.8 × 10⁻⁵). NHANES has many events, so the Blood chemistry band is drawn as the null rule
at zero. The grey second line of each header carries Spearman's ρ alone, and its
descriptive P values are in the legend. Monotone panels show no ρ, because signed R²_D is
constant by construction and ρ is undefined; the legend says so. The monotone change is
exactly 0 by rank invariance, not an empirical result.

On the scatters the x axis is "Change in signed R²_D, ΔR²_D" (hacked score minus
original). The y axis is the standard fold change of Main Figure 2 ("Fold change in
HR_SD"; the panel title names the hack), drawn by the same shared drawer with an external
compact modality key. The scatters support within-frame interpretation only, with no
pooled or ranked comparison.

| Asset | Final size | Source data |
|---|---:|---|
| `edf3_monotone_dnam_dose_r2d` | 45.75x31.5 mm | `extended_data_figure_3/edf3_monotone_dnam_dose_r2d.csv` |
| `edf3_monotone_transcriptomic_dose_r2d` | 45.75x31.5 mm | `extended_data_figure_3/edf3_monotone_transcriptomic_dose_r2d.csv` |
| `edf3_monotone_proteomic_dose_r2d` | 45.75x31.5 mm | `extended_data_figure_3/edf3_monotone_proteomic_dose_r2d.csv` |
| `edf3_monotone_bloodchem_dose_r2d` | 45.75x31.5 mm | `extended_data_figure_3/edf3_monotone_bloodchem_dose_r2d.csv` |
| `edf3_age_blend_dnam_dose_r2d` | 45.75x31.5 mm | `extended_data_figure_3/edf3_age_blend_dnam_dose_r2d.csv` |
| `edf3_age_blend_transcriptomic_dose_r2d` | 45.75x31.5 mm | `extended_data_figure_3/edf3_age_blend_transcriptomic_dose_r2d.csv` |
| `edf3_age_blend_proteomic_dose_r2d` | 45.75x31.5 mm | `extended_data_figure_3/edf3_age_blend_proteomic_dose_r2d.csv` |
| `edf3_age_blend_bloodchem_dose_r2d` | 45.75x31.5 mm | `extended_data_figure_3/edf3_age_blend_bloodchem_dose_r2d.csv` |
| `edf3_monotone_hr_ratio_vs_delta_r2d` | 91.5x40 mm | `extended_data_figure_3/edf3_monotone_hr_ratio_vs_delta_r2d.csv` |
| `edf3_age_blend_hr_ratio_vs_delta_r2d` | 91.5x40 mm | `extended_data_figure_3/edf3_age_blend_hr_ratio_vs_delta_r2d.csv` |

## Extended Data Figure 4 (source group `extended_data_figure_7`)

- **Finding.** Per-cohort interval panels show clock-level standard HRs and their uncertainty. Open, lighter markers indicate nominal P ≥ 0.05.
- **Scientific role.** Descriptive/sensitivity
- **Final size.** 61x49 mm for the seven-clock DNAm cohorts GSE224218 and TCGA-SKCM; 61x34 mm for the four-clock cohorts NHANES DNAm, TCGA normal, MESA RNA-seq T2D, MGH COVID-19, MESA proteomics T2D and AF, and NHANES IV; 61x24 mm for NHANES III (the asset table below matches the registry; 5.0 mm per clock row). Tick density follows the available physical width. The HR = 1 anchor may sit within 0.1 mm of the nominal 2.5 mm break clearance, and the separate collision checks at native size still apply.
- **Panel map.** a GSE224218; b NHANES DNAm; c TCGA-SKCM; d TCGA normal; e MESA RNA-seq, T2D; f MGH COVID-19; g MESA proteomics, T2D; h MESA proteomics, AF; i NHANES III; j NHANES IV (the cohort order of Supplementary Table 1 and of the asset table below), three per row with the shared key beside panel j
- **Evidence.** One interval asset per cohort
- **Statistics needed.** Original and hacked standard HR, 95% model interval, n, events, fit status
- **Units and uncertainty.** Standard HR per population SD (`ddof=0`) with 95% model interval, participant n, event count, and fit status. Clock estimates within each cohort share participants and are not independent replicates, and NHANES DNAm participants are NHANES IV respondents
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** No image plates; a cohort title in the panel-title slot ("cohort · modality", or the cohort alone when its label already names the modality, either because the label ends with it, as "NHANES DNAm" does, or because it is an external cohort whose label names assay and endpoint, as "MESA proteomics, T2D" does) and no in-panel key (the assembled figure supplies one shared key for Original, Monotone, Age blend and P ≥ 0.05); clock rows in modality order, then declared clock order; a central log scale plus a compressed log tail pane, lower or upper, on any side whose estimates lie far beyond it, behind paired break marks at the bottom and the top of each pane boundary, so every estimate is drawn at its true position; arrows mark only interval bounds beyond the outer axis limits on a side without a tail pane, with the interval's own line width and alpha; pane limits are guarded, so an estimate outside them raises an error; tick notation is chosen per pane, with plain numerals with thousands separators (0.01, 1, 10, 100, 1,000, 10,000) unless one of the pane's own ticks leaves 0.001 to 100,000, so central panes are plain and compressed panes and the MGH COVID-19 central scale are written in mathtext powers (10^0 reads 1); every power tick uses a 5.5 pt base and a separately positioned 5 pt exponent; a faint x value grid (`#E6E6E6`, 0.4 pt) at the major ticks of every pane, without the line at HR = 1; a solid grey (`#999999`, 0.5 pt) HR = 1 line; no coloured or bold text; n, events and the 95% model-interval definition are in the legend, not the plot; verify dimensions, selectable vector text, clipping, labels, error bars, colors, and grayscale at final size
- **Accessibility.** Body and tick text of at least 5.5 pt and glyphs of at least 5.0 pt, written cohort/clock labels, hollow lighter-tint markers for nominal P ≥ 0.05, and interval marks that remain distinguishable without colour
- **Interpretation.** Finite estimates from fits that did not converge are retained. Clocks within each cohort share participants. Tail panes compress the scale, so distances across a break are not comparable

| Asset | Final size | Source data |
|---|---:|---|
| `edf7_gse224218_clock_intervals` | 61x49 mm | `extended_data_figure_7/edf7_gse224218_clock_intervals.csv` |
| `edf7_nhanes_dnam_clock_intervals` | 61x34 mm | `extended_data_figure_7/edf7_nhanes_dnam_clock_intervals.csv` |
| `edf7_tcga_skcm_clock_intervals` | 61x49 mm | `extended_data_figure_7/edf7_tcga_skcm_clock_intervals.csv` |
| `edf7_tcga_normal_clock_intervals` | 61x34 mm | `extended_data_figure_7/edf7_tcga_normal_clock_intervals.csv` |
| `edf7_mesa_rna_t2d_clock_intervals` | 61x34 mm | `extended_data_figure_7/edf7_mesa_rna_t2d_clock_intervals.csv` |
| `edf7_mgh_covid19_clock_intervals` | 61x34 mm | `extended_data_figure_7/edf7_mgh_covid19_clock_intervals.csv` |
| `edf7_mesa_proteome_t2d_clock_intervals` | 61x34 mm | `extended_data_figure_7/edf7_mesa_proteome_t2d_clock_intervals.csv` |
| `edf7_mesa_proteome_af_clock_intervals` | 61x34 mm | `extended_data_figure_7/edf7_mesa_proteome_af_clock_intervals.csv` |
| `edf7_nhanes_iii_clock_intervals` | 61x24 mm | `extended_data_figure_7/edf7_nhanes_iii_clock_intervals.csv` |
| `edf7_nhanes_iv_clock_intervals` | 61x34 mm | `extended_data_figure_7/edf7_nhanes_iv_clock_intervals.csv` |

## Extended Data Figures 5 and 6 (source group `extended_data_figure_4`)

- **Finding.** Matrices compare Standard and Robust HR summaries without turning P values into importance rankings.
- **Scientific role.** Descriptive/sensitivity
- **Final size.** 183x72 mm DNAm (18 rows), 183x37 mm Transcriptomics (8 rows), 183x51 mm Proteomics (12 rows) and 183x30 mm Blood chemistry (6 rows). All rows are 3.5 mm high, with a 56 mm label column, 1.5 mm margins and a 7.5 mm header band. Matrix plot widths are 124 mm; columns expand into that width.
- **Panel map.** Extended Data Fig. 5 a–d are the DNAm, Transcriptomics, Proteomics and Blood chemistry `*_hr_matrix` assets; Extended Data Fig. 6 a–d are the matching `*_hr_pvalue_matrix` assets
- **Evidence.** Modality matrices (DNAm, Transcriptomics, Proteomics, Blood chemistry) for HR and P-value views
- **Statistics needed.** Standard HR, raw P, robust HR, BH quantities for the declared matrix family
- **Units and uncertainty.** Standard (age-adjusted Cox HR per population SD, `ddof=0`) and Robust (Cox HR per fixed Z unit from the Robust HR), raw working-model P, and BH quantities within the declared matrix family; cells do not add uncertainty beyond their source tables
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** No image plates; a bold 6 pt modality corner title, left-aligned at the start of the label column level with the two-tier headers "Standard HR_SD" (SD a mathtext subscript) and "Robust HR_SD", the robust HR per unit of Z (with ", P" on the P-value matrices); every corner title is the modality alone, and every cohort is named beside a left bracket, the cohorts of Transcriptomics (TCGA normal, MESA RNA-seq, T2D) and Proteomics (MGH COVID-19) included; state headers, clock and cohort labels are regular 5.5 pt `#222222`, and the state colour is carried by the 1.2 pt rule under each header, not by text; cell values use a 5.5 pt base with 5 pt exponents; HR cells are plain with thousands separators from 0.001 to 99,999 (`37,200`) and powers of ten outside, and P cells follow the legend; a value whose cell carries a * or † moves 0.8 mm left of the cell centre; the weak-fit hatch uses bounded diagonal vector strokes in the cell's text tone (0.5 pt), with clearance around values and markers; no value grid (the white cell borders align the values); label gaps are measured in millimetres; the matrices carry no in-plot key or footer, because the legend carries the * and † key, the shading scale, the hatching meaning and n/events; verify dimensions, selectable vector text, clipping, labels, error bars, colors, and grayscale at final size
- **Accessibility.** Body and tick text of at least 5.5 pt and glyphs of at least 5.0 pt, no coloured text, numeric annotations alongside colour, hatching for finite non-converged fits (defined in the legend), readable missing and failed states, and modality labels on every matrix
- **Interpretation.** The 88 primary P values are descriptive and unadjusted. The legend must state the BH scope of the matrices: the within-estimator HR family has 132 tests (44 frames in three score states), and a dagger marks BH q < .05

| Asset | Final size | Source data |
|---|---:|---|
| `edf4_dnam_hr_matrix` | 183x72 mm | `extended_data_figure_4/edf4_dnam_hr_matrix.csv` |
| `edf4_transcriptomic_hr_matrix` | 183x37 mm | `extended_data_figure_4/edf4_transcriptomic_hr_matrix.csv` |
| `edf4_proteomic_hr_matrix` | 183x51 mm | `extended_data_figure_4/edf4_proteomic_hr_matrix.csv` |
| `edf4_bloodchem_hr_matrix` | 183x30 mm | `extended_data_figure_4/edf4_bloodchem_hr_matrix.csv` |
| `edf4_dnam_hr_pvalue_matrix` | 183x72 mm | `extended_data_figure_4/edf4_dnam_hr_pvalue_matrix.csv` |
| `edf4_transcriptomic_hr_pvalue_matrix` | 183x37 mm | `extended_data_figure_4/edf4_transcriptomic_hr_pvalue_matrix.csv` |
| `edf4_proteomic_hr_pvalue_matrix` | 183x51 mm | `extended_data_figure_4/edf4_proteomic_hr_pvalue_matrix.csv` |
| `edf4_bloodchem_hr_pvalue_matrix` | 183x30 mm | `extended_data_figure_4/edf4_bloodchem_hr_pvalue_matrix.csv` |

## Extended Data Figure 7 (source group `extended_data_figure_6`)

- **Finding.** The fold change under the fixed monotone hack differs across three complete procedures, the Standard HR, the residualized HR and the Robust HR.
- **Scientific role.** Descriptive comparison of three complete procedures (Standard, Residualized, Robust) under the fixed monotone hack
- **Final size.** 61x42 mm for both panels, with aligned 43x29 mm plot areas at left 14 and bottom 5 mm. Each occupies one 61 mm page third.
- **Panel map.** a `edf6_monotone_estimator_comparison`; b `edf6_age_blend_estimator_comparison` (panel b is described in the subsection below)
- **Evidence.** All 44 paired analysis frames, with unavailable and non-converged fits retained; the legend states their counts. The residualized HR needs participant-level scores, so for the 12 external MESA frames the residualized fits are the co-author's delivered aggregates (`age_residualization` in `config/external_frames.yaml`, pinned in the registry), computed with this repository's `build_age_residualization_source`. Their standard and Robust HRs come from the delivered tables that the other figures use (`comparison_frame_keys`)
- **Statistics needed.** Original and hacked HRs, fold changes within each estimator, underlying working-model confidence intervals, fit status, n and events
- **Units and uncertainty.** Each point is the fold change (hacked / original HR) within one estimator. The standard estimator uses each score state's population SD and linear age; the residualized estimator applies post-hack OLS residualization on linear age, then takes the HR per residual population SD with linear age in Cox; the Robust HR uses fixed Z units and quadratic age. The display has no pooled estimate or fold-change confidence interval. Underlying model intervals are retained in figure data.
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** Shared log fold-change y axis with plain decade ticks (1, 10, 100, 1,000, 10,000) at 5.5 pt and no minor ticks; a faint `#E6E6E6` 0.4 pt y grid at the labelled decades, below every point, skipped at the fold change = 1 reference and stopped short of the modality key; a solid mid-grey `#999999` 0.5 pt fold change = 1 reference; deterministic per-frame offsets, identical in every column and ordered by modality (DNAm, Transcriptomics, Proteomics, Blood chemistry), then declared cohort and clock, with a two-slot gap between modality groups; marker shape encodes modality, and the estimator palette (Standard `#222222`, Residualized `#8C8C8C`, Robust `#009E73`) colours the points only, while the one-line tick labels Standard / Residualized / Robust are black over short outward ticks; Residualized is grey because `#CC79A7` is the Proteomics colour, not for emphasis; the untitled frameless modality key with `#555555` handles sits above the axes, using DNAm, RNA, Protein and Blood; a guard checks that it covers no points; the age terms of each estimator and the unavailable and non-converged counts are in the legend, not the plot; no image plates
- **Accessibility.** Body and tick text of at least 5.5 pt and glyphs of at least 5.0 pt; position, tick labels and modality shapes allow reading without colour; text is black and colour appears only on the points
- **Interpretation.** Different scale units and age adjustments make this a comparison of complete procedures, not an isolated component ablation or superiority test. The standard age-blend fit uses the primary analytic reparameterization. Monotone stability is approximate; the tested age-blend result does not establish general invariance or calibration. Clocks within each cohort are dependent.

| Asset | Final size | Source data |
|---|---:|---|
| `edf6_monotone_estimator_comparison` | 61x42 mm | `extended_data_figure_6/edf6_monotone_estimator_comparison.csv` |

### Age-blend comparison (panel b)

Panel b, `edf6_age_blend_estimator_comparison`, belongs to figure identifier
`extended_data_figure_6` under identifier mapping version 5.4.0.
`config/figure_identifier_mapping.json` declares its asset identity, group and kind, and
its paths derive from these fields. Its selection status in the registry is
`atomic_inventory_not_final`, and its placement and letter in the paper are set at
assembly. It is a descriptive comparison drawn as a quantitative grid with Python
(Matplotlib), as a manuscript-ready atomic panel whose final journal and layout are not
fixed. It is exported as editable SVG, editable PDF, 600-dpi TIFF and a PNG preview.

- **Finding.** The fixed age-blend hack changes the standard HR_SD, while the residualized and Robust HRs show near-identity fold changes on the current frames.
- **Scientific role.** Descriptive comparison of three complete procedures (Standard, Residualized, Robust) under the fixed age-blend hack
- **Final size.** 61x42 mm atomic canvas with a 43x29 mm plot area at left 14 and bottom 5 mm. Both Extended Data Fig. 7 panels share this geometry.
- **Panel map.** Panel b, one asset, listed below
- **Evidence.** All 44 paired analysis frames (the MESA residualized fits are delivered aggregates, as for panel a), with unavailable and non-converged fits retained; the legend states their counts
- **Statistics needed.** Original and hacked HRs, fold changes within each estimator, underlying working-model confidence intervals, fit status, n and events
- **Units and uncertainty.** As for panel a.
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** Shared log fold-change y axis with mathtext power ticks every 20 decades (10^-20 to 10^60, with 1 for 10^0) with a 5.5 pt base and 5 pt exponent, because the ratios span about 82 decades, and one unlabelled minor tick midway; a faint `#E6E6E6` 0.4 pt y grid at the labelled decades, below every point, skipped at the fold change = 1 reference and at 10^-20, which sits within 1.5 mm of the axis floor, and stopped short of the modality key. The fold change = 1 reference, frame offsets, marker shapes, estimator colours, tick labels and modality key are as for panel a.
- **Accessibility.** As for panel a.
- **Interpretation.** As for panel a.

| Asset | Final size | Source data |
|---|---:|---|
| `edf6_age_blend_estimator_comparison` | 61x42 mm | `extended_data_figure_6/edf6_age_blend_estimator_comparison.csv` |

## Extended Data Figure 8 (source group `extended_data_figure_5`)

- **Finding.** In one synthetic family, both estimators recovered their own truths on the original score: the largest |median ln(estimate/truth)| over base-scenario cells with n ≥ 300 was 0.0055 (standard) and 0.0074 (robust). The robust HR was essentially unmoved by the fixed monotone hack: its median ln fold change lay between −0.0020 and +0.0004 in every base-scenario cell and was 0.0009 and 0.0003 in the high-collinearity and misspecified scenarios. Under the same hack the standard HR_SD rose by a median ln fold change of 0.19 to 5.31 across true HR 1–3 at n = 300 and 3.04, 2.57, 1.77 and 1.18 at n = 100, 300, 1,000 and 3,000; under the age-blend hack its median ln fold change was 0.13 to 108.8, an algebraic identity of the analytic reparameterization, while the robust ln fold change was zero to numerical precision (|median| ≤ 4.6 × 10⁻¹⁶). Original-score median ln bias was 0.018 (standard) and 0.003 (robust) in the high-collinearity scenario, and 0.006 and 0.003 in the misspecified scenario. Both pre-specified criteria were met in every cell to which they apply.
- **Scientific role.** Exploratory known-truth check of the standard HR_SD and the robust HR per Z unit, and of how far each moves under the two fixed hacks, in one synthetic family
- **Final size.** 61x39 mm for all five panels. All plots use left 13.5, bottom 8.5 and height 24.5 mm; plot widths are identically 33 mm, with room for direct end labels. Narrow true-HR axes omit the crowded 1.25 tick label while retaining every estimate.
- **Panel map.** a `edf5_known_hr_original_recovery`; b `edf5_known_hr_monotone_ratio`; c `edf5_known_hr_age_blend_ratio` (effect sweep); d `edf5_known_hr_size_bias`; e `edf5_known_hr_size_monotone_ratio` (size sweep)
- **Evidence.** Ten simulation cells of 400 replicates each from `results/tables/known_hr_simulation_summary.csv` and `known_hr_simulation_truth.csv` (seed 42, `config/analysis/known_hr_simulation.yaml`), with no study participants. The real-frame monotone kurtosis reference (median `attacked_score_kurtosis` of monotone frames in `all_gaming_results.csv` with n within a factor of two of the cell n) is descriptive context, and n = 1,000 has eight comparable frames (four TCGA normal, n=718; four MESA RNA-seq T2D, n=1,010) and n = 3,000 twelve (four NHANES DNAm, n=2,532; four MESA proteomics T2D, n=2,976; four MESA proteomics AF, n=3,286)
- **Statistics needed.** For each cell, score state and estimator, the truth and its Monte Carlo standard error (MCSE), fit-status counts, median HR with 2.5–97.5% replicate quantiles, median and mean ln bias with the combined MCSE of the mean, median ln fold change (hacked / original) with its 2.5–97.5% quantiles and sign-flip rate, median monotone excess kurtosis, the analytic age-blend line and the real-frame kurtosis reference
- **Units and uncertainty.** Each estimator is compared with its own truth, computed on a 200,000-subject truth cohort. The standard HR is per population SD of the score with linear-age Cox, and the robust HR is per fixed Z unit with quadratic-age Cox. The two scales differ and are not compared with each other. Truth-based metrics use the original score only; hacked states are summarized as ln fold changes (hacked / original) within replicate. Bands are 2.5–97.5% replicate quantiles. Bias bars are ±1.96 combined MCSE (replicate MCSE and truth SE) around the mean, while the pre-specified criterion uses medians. All logs are natural. Coverage, rejection rates and their exact Clopper-Pearson intervals stay in the summary table and are not plotted.
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark, its cell truth and required shared scale context
- **Rendering.** No image plates; the shared estimator palette and markers in every panel (Standard `#222222` filled circle, Robust `#009E73` open square), with black direct end labels Standard / Robust beside the final marks (no coloured text); bold 6 pt panel titles in the top-left slot (Original score, Monotone hack, Age-blend hack); dashed lines only for the estimator-specific truth curves; solid mid-grey `#999999` 0.5 pt zero references on ln fold-change and bias axes; a faint `#E6E6E6` 0.4 pt value grid on the y axis of every panel, at major ticks only, behind every mark and never on a drawn zero reference or within 1.5 mm of an axis limit; plain tick numerals with thousands separators and true minus signs (sample sizes 100, 300, 1,000, 3,000; bias ticks −0.02, 0, 0.02, 0.04); two-line ln fold change y labels; every panel uses one shared millimetre plot area and one pinned y-label line, with shared x limits within each sweep; finite values are never clipped, because the monotone ln fold-change axes (−1 to 11) and bias axes (−0.03 to 0.06) have fixed limits and a finite value outside them raises an error; the analytic age-blend line carries a direct label in the symbols of the Methods; no in-plot notes or tables, because the legend carries n, events, true HR, the replicate count, the sign-flip counts, the kurtosis values and the statement that the age-blend standard ratios follow an algebraic identity, numerically verified
- **Accessibility.** Body and tick text of at least 5.5 pt and mathtext scripts of at least 5.04 pt (6 pt parent, 0.84 shrink); estimators told apart by marker fill and shape and by direct end labels, not by colour alone; sign-flip and kurtosis values stated in the legend
- **Interpretation.** One synthetic family. The base scenario lies in the quadratic-age span of the Robust HR model, which is why the high-collinearity and misspecified stress scenarios exist. Coverage and rejection rates are not calibration claims, and the model-based robust intervals remain working summaries. The age-blend panel shows algebraic identities, not empirical findings. Monotone hack strength grows with n (median excess kurtosis 89 to 2156), with comparable real frames near n = 1,000 supplied by TCGA normal (n=718) and MESA RNA-seq T2D (n=1,010) and near n = 3,000 by NHANES DNAm (n=2,532) and the MESA proteomics T2D (n=2,976) and AF (n=3,286) frames. Hacks designed against the Robust HR and monotone-after-blend compositions are not tested. 311 of 24,000 fits (all on the monotone score: 308 standard, 3 robust) did not converge and are retained.

| Asset | Final size | Source data |
|---|---:|---|
| `edf5_known_hr_original_recovery` | 61x39 mm | `extended_data_figure_5/edf5_known_hr_original_recovery.csv` |
| `edf5_known_hr_monotone_ratio` | 61x39 mm | `extended_data_figure_5/edf5_known_hr_monotone_ratio.csv` |
| `edf5_known_hr_age_blend_ratio` | 61x39 mm | `extended_data_figure_5/edf5_known_hr_age_blend_ratio.csv` |
| `edf5_known_hr_size_bias` | 61x39 mm | `extended_data_figure_5/edf5_known_hr_size_bias.csv` |
| `edf5_known_hr_size_monotone_ratio` | 61x39 mm | `extended_data_figure_5/edf5_known_hr_size_monotone_ratio.csv` |

## Extended Data Figure 9 (source group `extended_data_figure_8`)

- **Finding.** Exploratory proportional-hazards test matrices identify model-assumption concerns in the standard Cox model across the 132 declared state tests (44 frames in three score states, one Benjamini-Hochberg family that the merge step recomputes from the raw PH P values). 131 tests are estimable, one failed (MESA proteomics, T2D, OrganAge (conventional), monotone: lifelines ConvergenceError), and 13 tests reach q < 0.05 (4 original, 5 monotone, 4 age blend), none of them in a MESA frame.
- **Scientific role.** Exploratory diagnostic
- **Final size.** 122x72 mm DNAm, 122x37 mm Transcriptomics, 122x51 mm Proteomics and 122x30 mm Blood chemistry (two thirds of the page), stacked in one column. Rows are 3.5 mm high. Plot widths are 63 mm, with a 56 mm label column and 1.5 mm margins.
- **Panel map.** a DNAm; b Transcriptomics; c Proteomics; d Blood chemistry, in the order of the asset table below
- **Evidence.** One modality matrix each for DNAm, Transcriptomics, Proteomics and Blood chemistry
- **Statistics needed.** Schoenfeld PH raw P and declared BH q; planned, estimable and failed counts
- **Units and uncertainty.** Unitless Schoenfeld PH raw P and declared BH q across 132 planned state tests, plus planned, estimable and failed counts; failed tests are not treated as null results
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** No image plates; a bold 6 pt modality corner title, left-aligned at the start of the label column level with the spanning header "Proportional-hazards test P"; right-aligned clock tick labels; every corner title is the modality alone, and every cohort is named beside a left bracket, the cohorts of Transcriptomics (TCGA normal, MESA RNA-seq, T2D) and Proteomics (MGH COVID-19) included; state headers, clock and cohort labels are regular 5.5 pt `#222222`, and the state colour is carried by the 1.2 pt rule under each header, not by text; cell values use a 5.5 pt base with 5 pt exponents, and a value whose cell carries a * or † moves 0.8 mm left of the cell centre; no value grid (the white cell borders align the values); no in-plot key or footer, because the legend carries the * and † key, the shading scale and n/events; verify dimensions, selectable vector text, clipping, labels, error bars, colors, and grayscale at final size
- **Accessibility.** Body and tick text of at least 5.5 pt and glyphs of at least 5.0 pt, no coloured text, numeric and status annotations in addition to colour, explicit missing and failed cells, and modality labels
- **Interpretation.** Counting failed tests in the adjustment is not evidence for the null. Clocks within each cohort are dependent

| Asset | Final size | Source data |
|---|---:|---|
| `edf8_dnam_ph_matrix` | 122x72 mm | `extended_data_figure_8/edf8_dnam_ph_matrix.csv` |
| `edf8_transcriptomic_ph_matrix` | 122x37 mm | `extended_data_figure_8/edf8_transcriptomic_ph_matrix.csv` |
| `edf8_proteomic_ph_matrix` | 122x51 mm | `extended_data_figure_8/edf8_proteomic_ph_matrix.csv` |
| `edf8_bloodchem_ph_matrix` | 122x30 mm | `extended_data_figure_8/edf8_bloodchem_ph_matrix.csv` |

## Extended Data Figures 10 and 11 (source group `extended_data_figure_9`)

- **Finding.** Original-score martingale panels check the functional form frame by frame.
- **Scientific role.** Exploratory diagnostic
- **Final size.** 61x24 mm for the 18 DNAm frames (Extended Data Fig. 10; only the first cohort column labels the y axis and only the bottom panel of each cohort column the x axis) and 45.75x26.5 mm with a 31.25x12.5 mm plot area at left 12.5 and bottom 7.2 mm for the other 26 frames (Extended Data Fig. 11; only the first panel of each cohort row labels the y axis, on two lines, and every panel labels x). The asset table below matches the registry. The x axis has three ticks and the y axis at most five round ticks.
- **Panel map.** Extended Data Fig. 10 a–r are the 18 DNAm frames, one column per cohort with letters running down the columns: GSE224218 (a–g) and TCGA-SKCM (l–r) in the clock order AltumAge, PCHorvath2013, PCPhenoAge, GrimAge2, SystemsAge, DunedinPACE, CpGPTGrimAge3, and NHANES DNAm (h–k) in the order Horvath2013, DNAmPhenoAge, GrimAge2, DunedinPoAm, its shorter column top-aligned; Extended Data Fig. 11 a–z are the 26 other frames, one cohort per row under a heading with n and events (the incident-disease endpoint named for MESA), in modality order with each MESA cohort after the in-repository cohort of its modality: a–d TCGA normal and e–h MESA RNA-seq, T2D (tAge mortality, tAge chronological, Pasta-REG, Pasta); i–l MGH COVID-19, m–p MESA proteomics, T2D and q–t MESA proteomics, AF (OrganAge conventional, its mortality model, OrganAge organismal, its mortality model); u,v NHANES III; w–z NHANES IV; each in the order of the asset table below. With 3.2 mm cohort headings and 2.0 mm row gaps the page is 183x225.5 mm
- **Evidence.** One asset for each of the 44 frames. The bins and smooths of the 32 in-repository frames are computed from their analysis frames. Those of the 12 MESA frames are the co-author's aggregates, used as delivered. Every delivered bin holds at least 50 participants (the delivery's own floor is 11). Each bin's extreme scores (`z_min`, `z_max`) are withheld and left missing, so the validators skip the checks that need them. The bootstrap seeds are the co-author's (42 plus the frame's position among the 12 MESA frames, 42–53), so the bands are equivalent to an in-repository run but not bit-identical with it. There is no effective-configuration record for these frames
- **Statistics needed.** Residual means and SEs in 20 bins and an 80-point LOWESS with a seeded bootstrap band (one seed per in-repository frame, base seed 42 plus the frame's in-repository index, so 42–73; MESA frames carry the co-author's seeds)
- **Units and uncertainty.** Martingale residual means with SEs in 20 bins and 80-point LOWESS with a seeded pointwise bootstrap band; residuals are unitless diagnostics, not effect estimates or simultaneous confidence bands
- **Source data.** One same-stem CSV per quantitative asset, listed below; each file includes every plotted mark and required shared scale context
- **Rendering.** No image plates; a bold 6 pt clock-only title in the top-left title slot (long mortality OrganAge names wrap onto two lines); a solid mid-grey (`#999999`, 0.5 pt) residual-0 line drawn above the band and below the marks; a faint horizontal value grid (`#E6E6E6`, 0.4 pt) at the y ticks, behind every mark and omitted at the residual-0 line; one z axis (−2.75 to 3.25, ticks −2 to 2) for every asset and one residual axis per cohort and modality arm (the arm's union of bin mean ± SE, band and 0, padded 6%; ticks step 0.1, 0.2, 0.25 or 0.5), so slopes compare within an arm but not across cohorts; verify dimensions, selectable vector text, clipping, labels, error bars, colors, and grayscale at final size
- **Accessibility.** Body and tick text of at least 5.5 pt, cohort and clock written in every asset, line and band differences visible without colour, and labelled residual and reference axes
- **Interpretation.** These panels use original scores only, so they cannot show that the hacks leave the diagnostics unchanged. A MESA martingale residual is for an incident disease endpoint, not death

| Asset | Final size | Source data |
|---|---:|---|
| `edf9_gse224218_altumage_martingale` | 61x24 mm | `extended_data_figure_9/edf9_gse224218_altumage_martingale.csv` |
| `edf9_gse224218_pchorvath2013_martingale` | 61x24 mm | `extended_data_figure_9/edf9_gse224218_pchorvath2013_martingale.csv` |
| `edf9_gse224218_pcphenoage_martingale` | 61x24 mm | `extended_data_figure_9/edf9_gse224218_pcphenoage_martingale.csv` |
| `edf9_gse224218_grimage2_martingale` | 61x24 mm | `extended_data_figure_9/edf9_gse224218_grimage2_martingale.csv` |
| `edf9_gse224218_systemsage_martingale` | 61x24 mm | `extended_data_figure_9/edf9_gse224218_systemsage_martingale.csv` |
| `edf9_gse224218_dunedinpace_martingale` | 61x24 mm | `extended_data_figure_9/edf9_gse224218_dunedinpace_martingale.csv` |
| `edf9_gse224218_cpgptgrimage3_martingale` | 61x24 mm | `extended_data_figure_9/edf9_gse224218_cpgptgrimage3_martingale.csv` |
| `edf9_nhanes_dnam_horvath2013_martingale` | 61x24 mm | `extended_data_figure_9/edf9_nhanes_dnam_horvath2013_martingale.csv` |
| `edf9_nhanes_dnam_dnamphenoage_martingale` | 61x24 mm | `extended_data_figure_9/edf9_nhanes_dnam_dnamphenoage_martingale.csv` |
| `edf9_nhanes_dnam_grimage2_martingale` | 61x24 mm | `extended_data_figure_9/edf9_nhanes_dnam_grimage2_martingale.csv` |
| `edf9_nhanes_dnam_dunedinpoam_martingale` | 61x24 mm | `extended_data_figure_9/edf9_nhanes_dnam_dunedinpoam_martingale.csv` |
| `edf9_tcga_skcm_altumage_martingale` | 61x24 mm | `extended_data_figure_9/edf9_tcga_skcm_altumage_martingale.csv` |
| `edf9_tcga_skcm_pchorvath2013_martingale` | 61x24 mm | `extended_data_figure_9/edf9_tcga_skcm_pchorvath2013_martingale.csv` |
| `edf9_tcga_skcm_pcphenoage_martingale` | 61x24 mm | `extended_data_figure_9/edf9_tcga_skcm_pcphenoage_martingale.csv` |
| `edf9_tcga_skcm_grimage2_martingale` | 61x24 mm | `extended_data_figure_9/edf9_tcga_skcm_grimage2_martingale.csv` |
| `edf9_tcga_skcm_systemsage_martingale` | 61x24 mm | `extended_data_figure_9/edf9_tcga_skcm_systemsage_martingale.csv` |
| `edf9_tcga_skcm_dunedinpace_martingale` | 61x24 mm | `extended_data_figure_9/edf9_tcga_skcm_dunedinpace_martingale.csv` |
| `edf9_tcga_skcm_cpgptgrimage3_martingale` | 61x24 mm | `extended_data_figure_9/edf9_tcga_skcm_cpgptgrimage3_martingale.csv` |
| `edf9_tcga_normal_tage_mortality_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_tcga_normal_tage_mortality_martingale.csv` |
| `edf9_tcga_normal_tage_chronoage_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_tcga_normal_tage_chronoage_martingale.csv` |
| `edf9_tcga_normal_pasta_reg_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_tcga_normal_pasta_reg_martingale.csv` |
| `edf9_tcga_normal_pasta_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_tcga_normal_pasta_martingale.csv` |
| `edf9_mesa_rna_t2d_tage_mortality_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_rna_t2d_tage_mortality_martingale.csv` |
| `edf9_mesa_rna_t2d_tage_chronoage_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_rna_t2d_tage_chronoage_martingale.csv` |
| `edf9_mesa_rna_t2d_pasta_reg_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_rna_t2d_pasta_reg_martingale.csv` |
| `edf9_mesa_rna_t2d_pasta_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_rna_t2d_pasta_martingale.csv` |
| `edf9_mgh_covid19_organage_conventional_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mgh_covid19_organage_conventional_martingale.csv` |
| `edf9_mgh_covid19_organage_conventional_mortality_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mgh_covid19_organage_conventional_mortality_martingale.csv` |
| `edf9_mgh_covid19_organage_organismal_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mgh_covid19_organage_organismal_martingale.csv` |
| `edf9_mgh_covid19_organage_organismal_mortality_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mgh_covid19_organage_organismal_mortality_martingale.csv` |
| `edf9_mesa_proteome_t2d_organage_conventional_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_proteome_t2d_organage_conventional_martingale.csv` |
| `edf9_mesa_proteome_t2d_organage_conventional_mortality_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_proteome_t2d_organage_conventional_mortality_martingale.csv` |
| `edf9_mesa_proteome_t2d_organage_organismal_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_proteome_t2d_organage_organismal_martingale.csv` |
| `edf9_mesa_proteome_t2d_organage_organismal_mortality_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_proteome_t2d_organage_organismal_mortality_martingale.csv` |
| `edf9_mesa_proteome_af_organage_conventional_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_proteome_af_organage_conventional_martingale.csv` |
| `edf9_mesa_proteome_af_organage_conventional_mortality_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_proteome_af_organage_conventional_mortality_martingale.csv` |
| `edf9_mesa_proteome_af_organage_organismal_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_proteome_af_organage_organismal_martingale.csv` |
| `edf9_mesa_proteome_af_organage_organismal_mortality_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_mesa_proteome_af_organage_organismal_mortality_martingale.csv` |
| `edf9_nhanes_iii_phenoage_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_nhanes_iii_phenoage_martingale.csv` |
| `edf9_nhanes_iii_kdm_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_nhanes_iii_kdm_martingale.csv` |
| `edf9_nhanes_iv_phenoage_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_nhanes_iv_phenoage_martingale.csv` |
| `edf9_nhanes_iv_kdm_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_nhanes_iv_kdm_martingale.csv` |
| `edf9_nhanes_iv_hd_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_nhanes_iv_hd_martingale.csv` |
| `edf9_nhanes_iv_linage2_martingale` | 45.75x26.5 mm | `extended_data_figure_9/edf9_nhanes_iv_linage2_martingale.csv` |

## Figure verification

The exporter checks the 117-panel inventory in all four formats and validates each
panel's source data. The figure QA report, `results/reports/figure_qa.json`, records the
configuration, source data, code and export hashes together with the visual inspection
records.
