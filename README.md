# How to more than double your aging clock's hazard ratio

Aging clocks are often compared by their age-adjusted mortality hazard ratio (HR) per
standard deviation of the score. We studied 22 clocks in 44 clock-cohort-endpoint settings.
This repository analyses 32 of them, and a co-author analysed the other 12 in MESA under
controlled access. Two changes to the score produced large changes in this HR.

| Score transformation | Observed effect |
|---|---|
| Apply an increasing logarithmic transformation 50 times | The HR rose by a median factor of 15.5 and by as much as 40,700. Every participant kept the same rank, so score-only Harrell's C stayed the same. |
| Standardize the score and age, then blend them with 99% weight on age | The largest HR fold change exceeded 10<sup>64</sup>. The Wald P value of the age-adjusted model stayed the same. |

We also estimate an HR from each participant's score percentile among people of the same
age. Age blending did not change this robust HR, and the monotone transformation changed it
by at most 3.24%.

## Reproduce the figures

Install Python 3.11, [uv](https://docs.astral.sh/uv/), Make and the Arial font, then run
these commands from the repository root.

```bash
make setup
make verify-ci
```

`make verify-ci` rebuilds all 117 figure panels from the committed figure data and compares
the exports with the committed files. It needs no cohort downloads.

## Reproduce the analysis

To start from processed data, place the 23 files listed in
`results/reports/processed_checkpoint_adoption.json` under `data/processed/` and run
`make pipeline`. The pipeline checks the input hashes, then rebuilds the analysis tables,
figure data and figures. `make verify` repeats the rebuild in a clean checkout and compares
every output. Its figure audit runs an external figure validator. Set
`HRGAMING_NATURE_FIGURE_SKILL_DIR` to the directory that contains its
`scripts/validate_figure.py`.

To start from public sources, install the scoring dependencies and run the acquisition,
preprocessing and scoring stages. These stages download data and need network access.

```bash
make env-scoring
make heavy
```

`make test`, `make lint` and `make typecheck` run the development checks. `make help` lists
every target.

## Cohorts

| Cohort | Clocks | n (events) | Source |
|---|---|---:|---|
| GSE224218, adult ependymoma | 7 DNA methylation | 152 (34) | NCBI GEO |
| NHANES DNAm, whole blood, NHANES 1999–2002 participants aged 50+ | 4 DNA methylation (precomputed by NCHS) | 2,532 (1,361) | NCHS |
| TCGA-SKCM, melanoma | 7 DNA methylation | 273 (66) | Genomic Data Commons |
| TCGA normal tissue | 4 transcriptomic | 718 (260) | Genomic Data Commons |
| MGH COVID-19 | 4 proteomic | 383 (49) | Mendeley Data |
| NHANES III | 2 blood chemistry | 17,014 (7,551) | BioAge, NCHS |
| NHANES IV | 4 blood chemistry | 30,706 (6,905) | BioAge, NCHS |
| MESA proteomics, T2D | 4 proteomic (Olink Explore 3072) | 2,976 (305 incident treated type 2 diabetes) | dbGaP, controlled access; aggregate results only |
| MESA proteomics, AF | 4 proteomic (Olink Explore 3072) | 3,286 (61 incident atrial fibrillation) | dbGaP, controlled access; aggregate results only |
| MESA RNA-seq, T2D | 4 transcriptomic (PBMC) | 1,010 (98 incident treated type 2 diabetes) | dbGaP, controlled access; aggregate results only |

Events are deaths except in MESA. The NHANES DNAm participants are a subset of the NHANES IV
respondents, so these two cohorts are not independent. The three MESA cohorts all come from
MESA Exam 1 participants. This repository holds no MESA participant-level data. A co-author
ran this repository's per-frame functions under the dbGaP data use agreement and delivered
the aggregate tables in [results/external/mesa](results/external/mesa/). The pipeline merges
them into the published tables. The [dataset registry](config/datasets.yaml) records each
source with its licence and terms of use.

## Repository layout

| Path | Contents |
|---|---|
| [results/tables](results/tables/) | HRs and concordance changes, including [fixed attacks](results/tables/all_gaming_results.csv) and [robust HRs](results/tables/robust_validation.csv) |
| [results/figure_data](results/figure_data/) | The data behind each figure panel |
| [results/figures](results/figures/) | Panel exports in PDF, SVG, PNG and TIFF |
| [src/hrgaming](src/hrgaming/) | The Python package |
| [workflow](workflow/) | The Snakemake workflow |
| [config](config/) | Datasets, schemas and versioned analysis settings |

The code is released under the [MIT licence](LICENSE).
