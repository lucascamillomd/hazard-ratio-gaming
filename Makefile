# Reproducible build of the HR-gaming pipeline.
#
#   The Python stages run in the uv-managed venv (`uv run --locked`). The R test suite
#   runs in the digest-pinned Docker image (docker/r/run_r.sh). The stages are
#   numbered 01 to 08, and Snakemake (workflow/Snakefile) holds the dependency graph.
#   README.md covers setup.
#
# Quick start:
#   make env            # create the Python env from uv.lock
#   make env-scoring    # add the pinned pyaging + CpGPT scoring environment
#   make docker-r       # build the R container (needed for make test-r)
#   make renv-check     # confirm that image matches docker/r/renv.lock
#   make analysis       # reproduce all result tables from data/processed
#   make figures        # reproduce all figures from the tables
#   make all            # analysis, then figures (the light path)
#
# The heavy stages (data and scoring) need the git-ignored data tree (about 24 GB) and
# hours of compute. They run as Snakemake rules (workflow/rules/{acquire,preprocess,
# cpgpt,score}.smk) through `make heavy` or the numbered stage targets, and `make all`
# does not include them.
#   make heavy          # download public data, build a candidate processed checkpoint and records
#   make full           # heavy, then the light path from the adopted checkpoint

# Python runs from the committed uv lock. R runs only in the pinned container
# described in docker/r/README.md.
PY      := uv run --locked python
# --resources mem_mb=8000 caps the summed declared memory of concurrent jobs
# (workflow/rules/score.smk declares each scoring rule's budget), so two DNAm scoring
# jobs never overlap. --resources takes any number of values, so it must not be the
# last option. Snakemake would read a target written after it ($(SNAKE) all) as
# another resource. SNAKE_RULE_LIMIT is empty except in the make verify clean room,
# which sets it from the environment to "--allowed-rules <light rules> --". That
# build can then never schedule an acquisition, build or scoring rule.
SNAKE_RULE_LIMIT ?=
SNAKE   := uv run --locked snakemake --snakefile workflow/Snakefile --resources mem_mb=8000 --cores 2 --scheduler greedy $(SNAKE_RULE_LIMIT)
# The data-free known-HR simulation spreads its replicates over every core, and the
# worker count never changes its tables. Multi-target recipes (stage-05, analysis,
# all and the make verify clean room) run it on two cores, which takes about 16 minutes.
SNAKE_ALL_CORES := $(subst --cores 2,--cores all,$(SNAKE))
PYSCORE := uv run --locked --extra scoring python
RUNR    := docker/r/run_r.sh
# Tag of the R image built from docker/r/Dockerfile.r. run_r.sh sets its own IMAGE_TAG
# with the same default. `make IMAGE_TAG=custom ...` reaches the wrapper because make
# exports command-line variables, but editing the default below does not. After such
# an edit, run_r.sh and docker/r/build.sh still use hrgaming-r:latest.
IMAGE_TAG ?= hrgaming-r:latest

PROC := data/processed
TAB  := results/tables
FIG  := results/figures

STAGE_01_TARGETS := stage-01-build-geo-phenotypes stage-01-build-nhanes-dnam
STAGE_02_TARGETS := stage-02-build-geo-betas
STAGE_03_TARGETS := stage-03-score-cpgpt-proxies stage-03-score-pyaging
STAGE_04_TARGETS := stage-04-calculate-gaming stage-04-calculate-gaming-sweeps \
	stage-04-calculate-ph-tests stage-04-calculate-forest-hr-ci \
	stage-04-calculate-r2d-results
STAGE_05_TARGETS := stage-05-calculate-robust-validation \
	stage-05-merge-external-frames stage-05-calculate-derived-tables \
	stage-05-calculate-known-hr-simulation
STAGE_06_TARGETS := stage-06-calculate-figure-source-data \
	stage-06-calculate-martingale-source-data
STAGE_07_TARGETS := stage-07-export-all-figure-parts
STAGE_08_TARGETS := stage-08-verify-outputs stage-08-verify-svg-baseline \
	stage-08-verify-tcga-skcm stage-08-verify-tcga-normal

.DEFAULT_GOAL := help
.PHONY: help env env-scoring docker-r \
	renv-lock renv-check setup data scoring tcga-skcm-scoring \
	analysis pipeline figures all reports heavy \
	clean-figures clean-reports check format lint typecheck test test-r \
	verify verify-ci full verify-full verify-processed-checkpoint verify-analysis-population stage-01 stage-02 stage-03 stage-04 \
	stage-05 stage-06 stage-07 stage-08 $(STAGE_01_TARGETS) $(STAGE_02_TARGETS) \
	$(STAGE_03_TARGETS) $(STAGE_04_TARGETS) $(STAGE_05_TARGETS) \
	$(STAGE_06_TARGETS) $(STAGE_07_TARGETS) $(STAGE_08_TARGETS) \
	tcga-skcm-download tcga-skcm-cohort tcga-skcm-data \
	stage-01-acquire-tcga-normal stage-02-build-tcga-normal stage-03-score-tcga-normal \
	stage-08-verify-tcga-normal tcga-skcm-betas \
	stage-02-build-tcga-skcm-betas

# Keep the explicit download and cohort build ordered even under `make -j`.
.NOTPARALLEL: tcga-skcm-data

help:                      ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# Environment
env:                       ## Create or sync the Python env from uv.lock (editable install of hrgaming)
	uv sync --locked
	@echo "Python env ready. Activate with: source .venv/bin/activate"

env-scoring:               ## Sync the scoring extra (pinned pyaging 0.6.2 and CpGPT 0.0.13)
	uv sync --locked --extra scoring

docker-r:                  ## Build the digest-pinned R image (hrgaming-r:latest)
	docker/r/build.sh

renv-lock: docker-r        ## Regenerate docker/r/renv.lock from the built R image
	docker run --rm -v "$(CURDIR)/docker/r:/lock" $(IMAGE_TAG) \
	  Rscript /lock/snapshot_renv.R --write /lock/renv.lock

renv-check:                ## Check the built R image against docker/r/renv.lock
	docker run --rm -v "$(CURDIR)/docker/r:/lock:ro" $(IMAGE_TAG) \
	  Rscript /lock/snapshot_renv.R --check /lock/renv.lock

setup: env                 ## Create the env and install the pre-commit hooks
	uv run --locked pre-commit install

# TCGA-SKCM heavy-data targets, run only on request and not by the numbered stages
tcga-skcm-download:        ## Download the frozen open-access GDC assays and clinical snapshot, never overwriting (heavy)
	$(SNAKE) data/raw/TCGA-SKCM/acquisition_manifest.json

tcga-skcm-cohort:          ## Publish the paired 469-case base ledger and the collection-endpoint ledger
	$(SNAKE) data/processed/TCGA-SKCM/selected_samples.csv

tcga-skcm-data: tcga-skcm-download tcga-skcm-cohort  ## Run all of TCGA-SKCM Stage 01 (download, then cohort)

tcga-skcm-betas: stage-02-build-tcga-skcm-betas  ## Build the paired 450K beta matrix (heavy)

tcga-skcm-scoring:         ## Score TCGA-SKCM DNAm with pyaging (heavy)
	$(SNAKE) data/processed/TCGA-SKCM/TCGA-SKCM_clock_predictions.csv

# Stage 01: independent data preparation targets
stage-01: $(STAGE_01_TARGETS)

stage-01-build-geo-phenotypes:
	$(SNAKE) data/processed/GSE224218_pheno.csv

stage-01-build-nhanes-dnam:  ## Acquire and build the NHANES DNAm cohort (precomputed NCHS clocks)
	$(SNAKE) data/processed/NHANES_DNAM/NHANES_DNAM.csv

# Stage 02: preprocessing, which waits for every Stage 01 target
stage-02: stage-01
	+$(MAKE) $(STAGE_02_TARGETS)

stage-02-build-geo-betas:
	$(SNAKE) data/interim/GSE224218/betas.parquet

stage-02-build-tcga-skcm-betas:  ## Build the paired TCGA-SKCM SeSAMe 450K matrix (heavy)
	$(SNAKE) data/interim/TCGA-SKCM/betas.parquet

# Stage 03: pyaging scoring and CpGPT proxies, which wait for Stage 02
stage-03: stage-02
	+$(MAKE) $(STAGE_03_TARGETS)

stage-03-score-cpgpt-proxies:
	$(SNAKE) data/processed/GSE224218_cpgpt_proxies.csv data/processed/TCGA-SKCM/TCGA-SKCM_cpgpt_proxies.csv

stage-03-score-pyaging:
	$(SNAKE) data/processed/GSE224218_clock_predictions.csv data/processed/bloodchem/NHANES_III.csv data/processed/bloodchem/NHANES_IV.csv data/processed/TCGA-NORMAL_transcriptomic_scores.csv data/processed/TCGA-SKCM/TCGA-SKCM_clock_predictions.csv data/processed/proteomic/MGH_COVID19.csv

# Stage 04: independent in-repository analyses from the adopted processed checkpoint.
# Stage 04 and the robust validation write the in-repository frames under
# results/tables/in_repository/. stage-05-merge-external-frames writes the tables in
# results/tables/, which add the external frames (config/external_frames.yaml).
stage-04:
	$(SNAKE) $(TAB)/in_repository/all_gaming_results.csv $(TAB)/in_repository/gaming_sweeps.csv \
		$(TAB)/in_repository/ph_assumption_tests.csv $(TAB)/in_repository/forest_hr_ci.csv \
		$(TAB)/in_repository/r2d_results.csv

stage-04-calculate-gaming:
	$(SNAKE) $(TAB)/in_repository/all_gaming_results.csv

stage-04-calculate-gaming-sweeps:
	$(SNAKE) $(TAB)/in_repository/gaming_sweeps.csv

stage-04-calculate-ph-tests:
	$(SNAKE) $(TAB)/in_repository/ph_assumption_tests.csv

stage-04-calculate-forest-hr-ci:
	$(SNAKE) $(TAB)/in_repository/forest_hr_ci.csv

stage-04-calculate-r2d-results:
	$(SNAKE) $(TAB)/in_repository/r2d_results.csv

# Stage 05: the Snakemake graph holds the dependencies
stage-05:
	$(SNAKE) results/tables/robust_validation.csv \
		results/reports/stage_05_merge_external_frames.json \
		results/tables/cross_dataset_gaming_summary.csv \
		results/tables/frame_diagnostics.csv \
		results/tables/known_hr_simulation_summary.csv

stage-05-calculate-robust-validation:
	$(SNAKE) $(TAB)/in_repository/robust_validation.csv

stage-05-merge-external-frames:  ## Merge the in-repository tables with the external frames' pinned tables
	$(SNAKE) results/reports/stage_05_merge_external_frames.json

stage-05-calculate-derived-tables:
	$(SNAKE) results/tables/cross_dataset_gaming_summary.csv

stage-05-calculate-known-hr-simulation:
	$(SNAKE_ALL_CORES) results/tables/known_hr_simulation_summary.csv

# Stage 06: the Snakemake graph holds the table and frame dependencies
stage-06:
	$(SNAKE) results/reports/stage_06_calculate_figure_source_data.json \
		results/reports/stage_06_calculate_martingale_source_data.json

stage-06-calculate-figure-source-data:
	$(SNAKE) results/reports/stage_06_calculate_figure_source_data.json

stage-06-calculate-martingale-source-data:
	$(SNAKE) results/reports/stage_06_calculate_martingale_source_data.json

# Stage 07: one transaction publishes all 468 figure files (117 assets in four formats)
stage-07:
	$(SNAKE) results/reports/stage_07_export_all_figure_parts.json

stage-07-export-main-figure-1-parts:
	$(SNAKE) results/reports/stage_07_export_all_figure_parts.json

stage-07-export-main-figure-2-parts:
	$(SNAKE) results/reports/stage_07_export_all_figure_parts.json

stage-07-export-extended-data-parts:
	$(SNAKE) results/reports/stage_07_export_all_figure_parts.json

stage-07-export-all-figure-parts:
	$(SNAKE) results/reports/stage_07_export_all_figure_parts.json

# Stage 08: read-only verification targets. The stage-08 aggregate waits for Stage 07
stage-08: stage-07
	+$(MAKE) $(STAGE_08_TARGETS)

stage-08-verify-outputs:
	$(PY) scripts/08_verification/verify_outputs.py

stage-08-verify-svg-baseline:
	$(PY) scripts/08_verification/verify_svg_baseline.py

stage-08-verify-tcga-skcm:
	$(PYSCORE) scripts/08_verification/verify_tcga_skcm.py

# User-facing aggregates
data: stage-02             ## Build data and feature matrices (Stages 01–02)

scoring: $(STAGE_03_TARGETS)  ## Score every cohort with pyaging 0.6.2 and CpGPT 0.0.13 proxies

analysis:                  ## Reproduce the primary and derived tables from processed data
	$(SNAKE) results/tables/all_gaming_results.csv results/tables/gaming_sweeps.csv \
		results/tables/forest_hr_ci.csv results/tables/ph_assumption_tests.csv \
		results/tables/robust_validation.csv \
		results/tables/cross_dataset_gaming_summary.csv \
		results/tables/frame_diagnostics.csv \
		results/tables/r2d_results.csv results/tables/known_hr_simulation_summary.csv

figures:                   ## Reproduce the figure source data and figures from existing tables
	$(SNAKE) results/reports/stage_07_export_all_figure_parts.json

pipeline:                  ## Run the light default workflow from the adopted processed checkpoint
	$(SNAKE) all

all: pipeline              ## Light path: tables and figures from existing processed data

reports:                   ## Build the deterministic output manifest into results/reports/
	$(PY) scripts/08_verification/verify_reports.py --out results/reports

verify-processed-checkpoint: ## Verify the adopted processed checkpoint that Stage 04 reads
	$(PY) scripts/08_verification/verify_processed_checkpoint.py

verify-analysis-population: ## Check every declared analysis population against the accepted golden
	uv run --locked python scripts/08_verification/verify_analysis_population.py

verify:                    ## Clean-room rebuild, then verify outputs match the committed goldens exactly
	+$(MAKE) stage-08-verify-outputs
	+$(MAKE) verify-processed-checkpoint verify-analysis-population
	$(PY) -c "from pathlib import Path; import sys; from hrgaming.verification_cleanroom import verify_full_in_disposable_worktree; verify_full_in_disposable_worktree(Path.cwd(), Path(sys.executable))"

# Rebuild 468 of the 601 outputs from the committed figure data in a disposable
# checkout. CI has no raw or processed data. The other 133 outputs (22 tables and 111
# figure_data files) need the adopted processed checkpoint, a run of the known-HR
# simulation for its three tables (the core count changes only the runtime), and the
# heavy run for the CpGPT repeatability table and note. Exports on the same host
# match byte for byte on any display, because figure parts render on an Agg canvas.
# Rasters from another architecture are compared within the pixel tolerance in
# scripts/08_verification/verify_outputs.py.
verify-ci:                 ## Rebuild and verify publication figures without data/
	$(PY) scripts/08_verification/verify_ci_cleanroom.py

heavy:                     ## Download public data and build pyaging and CpGPT scores, fill reports and provenance records
	$(SNAKE) heavy

# The light path checks the adopted checkpoint against
# results/reports/processed_checkpoint_adoption.json. If `heavy` changed any score,
# that check fails until the candidate passes the population check and is adopted
# with scripts/08_verification/verify_processed_checkpoint.py --write.
full:                      ## Run from raw downloads to publication outputs: heavy, then the light path
	@echo "full: heavy needs network access and the scoring extra (make env-scoring)."
	+$(MAKE) heavy
	+$(MAKE) all
	+$(MAKE) reports

verify-full: verify        ## Clean-room verification plus the TCGA bundle checks (needs data/)
	+$(MAKE) stage-08-verify-tcga-skcm stage-08-verify-tcga-normal

check:                     ## Verify the package imports and paths resolve
	$(PY) -c "import hrgaming, hrgaming.paths as p; p.ensure_dirs(); print('hrgaming OK; ROOT', p.ROOT)"

format:                    ## Format with Ruff
	uv run --locked ruff format .

lint:                      ## Lint with Ruff
	uv run --locked ruff check .

typecheck:                 ## Static type-check with ty
	uv run --locked ty check

test:                      ## Run the Python test suite
	uv run --locked pytest

test-r: renv-check         ## Run the R testthat suite in the pinned container, after the renv lock check
	$(RUNR) tests/r/run_tests.R

clean-figures:             ## Remove generated figures (tables and data are kept)
	$(PY) scripts/08_verification/clean_generated.py figures

clean-reports:             ## Remove generated reports (keeps .gitkeep)
	$(PY) scripts/08_verification/clean_generated.py reports

# Figure QA reads the current exports and the recorded visual inspection notes.
.PHONY: figure-source-audit figure-visual-evidence figure-qa
figure-source-audit:
	$(PY) scripts/08_verification/audit_figure_sources.py --output results/reports/figure_source_audit.json

figure-visual-evidence:
	$(PY) scripts/08_verification/build_figure_contact_sheets.py --visual-observations results/reports/figure_visual_observations.json

figure-qa: figure-source-audit figure-visual-evidence
	$(PY) scripts/08_verification/build_figure_qa.py --source-audit results/reports/figure_source_audit.json --visual-observations results/reports/figure_visual_observations.json

# TCGA-NORMAL heavy targets, run only on request.
stage-01-acquire-tcga-normal:  ## Download the frozen normal-tissue STAR counts and the pinned TCGA-CDR
	$(SNAKE) data/raw/TCGA-NORMAL/acquisition_manifest.json

stage-02-build-tcga-normal:  ## Build the normal-tissue cohort ledgers and RNA count matrix
	$(SNAKE) data/processed/TCGA-NORMAL/phenotype.csv data/interim/TCGA-NORMAL/rna_counts.parquet

stage-03-score-tcga-normal:  ## Score the four normal-tissue transcriptomic clocks
	$(SNAKE) data/processed/TCGA-NORMAL_transcriptomic_scores.csv

# RNA reconciliation rebuilds the matrix, which peaked at 3.91 GB resident. Allow
# 5,000 MB and run it apart from other heavy jobs, as with the SKCM bundle verifier.
stage-08-verify-tcga-normal:  ## Verify the TCGA-NORMAL heavy bundle without scoring
	$(PY) scripts/08_verification/verify_tcga_normal.py
