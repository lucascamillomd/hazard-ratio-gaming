"""Score the pyaging 0.6.2 clocks into the Stage 04 processed tables (heavy path).

Each rule makes one ``python -m hrgaming.scoring.pyaging`` call per cohort and
modality. The call verifies ``config/pyaging_models.json`` before any prediction. It
then writes the scores together with ``<name>_fill_report.csv``,
``<name>_feature_fill_report.csv`` and ``<name>_range_report.csv`` in one
transaction. NHANES scoring also writes ``<name>_time_origin.csv`` (each
respondent's follow-up origin).

As with the builders in preprocess.smk, every input is read through ``ancient()``
and no source code is declared. ``rule all``, which reads existing processed files
through ``ancient()``, therefore never re-plans a scoring rule. It plans one only
when a processed table it needs is missing. To rescore an existing table, pass
``--forcerun``. The rules need the ``scoring`` extra in ``.venv``. The DNAm rules
include ``cpgptgrimage3``, which takes the cohort's CpGPT protein proxies
(``<name>_cpgpt_proxies.csv``, from workflow/rules/cpgpt.smk) as input. The rules
use GEO_DATASET_PATTERN, NHANES_DATASET_PATTERN, LOG_LEVELS and record_step from
workflow/Snakefile.

Each rule ends with ``record_step``, which writes the provenance record
``results/reports/provenance/03_score_pyaging_<modality>_<dataset>.json`` for the
scores and reports. The record ties them to the input matrix, the phenotype, the
proxies, the pins file and each pinned pyaging model file that the cohort's clocks
load.

Each rule declares ``mem_mb`` as its measured peak plus a margin, or as a
conservative estimate. The Makefile caps the total at ``--resources mem_mb=8000``,
so two DNAm scoring jobs never run together. SystemsAge alone needs about 4 GB while
it predicts, because its float32 rotation is converted to float64.
``MallocLargeCache=0`` makes the macOS allocator return freed large blocks at once
(other systems ignore it), so peak memory is the live set rather than the sum of
earlier temporaries.
"""

PYAGING_PINS = "config/pyaging_models.json"
# Declared memory in MB, set from the measured peak resident set (``/usr/bin/time -l``)
# plus a margin. The measured peaks are 7.8 GB for DNAm (TCGA-SKCM), 0.6 GB for
# NHANES IV and 0.5 GB for MGH proteomic. The DNAm resident set includes about 2 GB of
# clean, memory-mapped SystemsAge weight pages, and its physical footprint peaks at
# 5.7–5.9 GB. TCGA-NORMAL transcriptomic scoring (718 samples) peaked at 1.12 GB, so
# 1.5 GB leaves 34% headroom.
SCORING_MEM_MB = {"dnam": 7900, "transcriptomic": 1500, "bloodchem": 1500, "proteomic": 1500}
SCORING_PYTHON = "MallocLargeCache=0 .venv/bin/python -m hrgaming.scoring.pyaging"


def scoring_outputs(scores, stage, dataset="{dataset}"):
    """Return the scores table, the three reports written beside it, and its provenance record."""
    stem = scores.removesuffix(".csv")
    return {
        "scores": update(scores),
        "fill": update(f"{stem}_fill_report.csv"),
        "feature_fill": update(f"{stem}_feature_fill_report.csv"),
        "ranges": update(f"{stem}_range_report.csv"),
        "provenance": update(record_path(stage, dataset)),
    }


SCORING_REPORTS = ("scores", "fill", "feature_fill", "ranges")


rule score_pyaging_dnam:
    input:
        betas=ancient("data/interim/{dataset}/betas.parquet"),
        phenotype=ancient("data/processed/{dataset}_pheno.csv"),
        proxies=ancient("data/processed/{dataset}_cpgpt_proxies.csv"),
        pins=ancient(PYAGING_PINS),
    output:
        **scoring_outputs("data/processed/{dataset}_clock_predictions.csv", "03.score_pyaging_dnam"),
    resources:
        mem_mb=SCORING_MEM_MB["dnam"],
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    wildcard_constraints:
        dataset=GEO_DATASET_PATTERN,
    log:
        "logs/score_pyaging_dnam/{dataset}.log",
    shell:
        SCORING_PYTHON + " geo-dnam --dataset {wildcards.dataset} "
        "--matrix {input.betas:q} --phenotype {input.phenotype:q} "
        "--proxies {input.proxies:q} --pins {input.pins:q} "
        "--analysis {params.analysis:q} --output {output.scores:q} --log {log:q} "
        "{params.levels}"
        + record_step(
            "03.score_pyaging_dnam",
            producer="hrgaming.scoring.pyaging",
            sections=("pyaging",),
            inputs=("betas", "phenotype", "proxies"),
            outputs=SCORING_REPORTS,
            pyaging_pins="pins",
            pyaging_modality="dnam",
        )


rule score_pyaging_dnam_tcga_skcm:
    input:
        betas=ancient("data/interim/TCGA-SKCM/betas.parquet"),
        selected=ancient("data/processed/TCGA-SKCM/selected_samples.csv"),
        phenotype=ancient("data/processed/TCGA-SKCM/phenotype.csv"),
        proxies=ancient("data/processed/TCGA-SKCM/TCGA-SKCM_cpgpt_proxies.csv"),
        pins=ancient(PYAGING_PINS),
    output:
        **scoring_outputs(
            "data/processed/TCGA-SKCM/TCGA-SKCM_clock_predictions.csv",
            "03.score_pyaging_dnam",
            "TCGA-SKCM",
        ),
    resources:
        mem_mb=SCORING_MEM_MB["dnam"],
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    log:
        "logs/score_pyaging_dnam/TCGA-SKCM.log",
    shell:
        SCORING_PYTHON + " tcga-dnam --dataset TCGA-SKCM "
        "--matrix {input.betas:q} --selected {input.selected:q} "
        "--phenotype {input.phenotype:q} --proxies {input.proxies:q} --pins {input.pins:q} "
        "--analysis {params.analysis:q} --output {output.scores:q} --log {log:q} "
        "{params.levels}"
        + record_step(
            "03.score_pyaging_dnam",
            dataset="TCGA-SKCM",
            producer="hrgaming.scoring.pyaging",
            sections=("pyaging", "tcga_skcm"),
            inputs=("betas", "selected", "phenotype", "proxies"),
            outputs=SCORING_REPORTS,
            pyaging_pins="pins",
            pyaging_modality="dnam",
        )


rule score_pyaging_transcriptomic_tcga_normal:
    input:
        counts=ancient("data/interim/TCGA-NORMAL/rna_counts.parquet"),
        phenotype=ancient("data/processed/TCGA-NORMAL/phenotype.csv"),
        pins=ancient(PYAGING_PINS),
    output:
        **scoring_outputs(
            "data/processed/TCGA-NORMAL_transcriptomic_scores.csv",
            "03.score_pyaging_transcriptomic",
            "TCGA-NORMAL",
        ),
    resources:
        mem_mb=SCORING_MEM_MB["transcriptomic"],
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    log:
        "logs/score_pyaging_transcriptomic/TCGA-NORMAL.log",
    shell:
        SCORING_PYTHON + " tcga-normal --dataset TCGA-NORMAL "
        "--matrix {input.counts:q} "
        "--phenotype {input.phenotype:q} --pins {input.pins:q} "
        "--analysis {params.analysis:q} --output {output.scores:q} --log {log:q} "
        "{params.levels}"
        + record_step(
            "03.score_pyaging_transcriptomic",
            dataset="TCGA-NORMAL",
            producer="hrgaming.scoring.pyaging",
            sections=("pyaging", "tcga_normal"),
            inputs=("counts", "phenotype"),
            outputs=SCORING_REPORTS,
            pyaging_pins="pins",
            pyaging_modality="transcriptomic",
        )


rule score_pyaging_bloodchem:
    input:
        clock_inputs=ancient("data/interim/{dataset}/clock_inputs.parquet"),
        schema=ancient("config/schemas/{dataset}.schema.yaml"),
        pins=ancient(PYAGING_PINS),
    output:
        **scoring_outputs("data/processed/bloodchem/{dataset}.csv", "03.score_pyaging_bloodchem"),
        time_origin=update("data/processed/bloodchem/{dataset}_time_origin.csv"),
    resources:
        mem_mb=SCORING_MEM_MB["bloodchem"],
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    wildcard_constraints:
        dataset=NHANES_DATASET_PATTERN,
    log:
        "logs/score_pyaging_bloodchem/{dataset}.log",
    shell:
        SCORING_PYTHON + " nhanes --dataset {wildcards.dataset} "
        "--matrix {input.clock_inputs:q} --schema {input.schema:q} --pins {input.pins:q} "
        "--analysis {params.analysis:q} --output {output.scores:q} --log {log:q} "
        "{params.levels}"
        + record_step(
            "03.score_pyaging_bloodchem",
            producer="hrgaming.scoring.pyaging",
            sections=("pyaging",),
            inputs=("clock_inputs", "schema"),
            outputs=(*SCORING_REPORTS, "time_origin"),
            pyaging_pins="pins",
            pyaging_modality="bloodchem",
        )


rule score_pyaging_proteomic:
    input:
        clock_inputs=ancient("data/interim/MGH_COVID19/clock_inputs.parquet"),
        schema=ancient("config/schemas/MGH_COVID19.schema.yaml"),
        input_map=ancient("config/schemas/mgh_covid19_inputs.yaml"),
        pins=ancient(PYAGING_PINS),
    output:
        **scoring_outputs(
            "data/processed/proteomic/MGH_COVID19.csv",
            "03.score_pyaging_proteomic",
            "MGH_COVID19",
        ),
    resources:
        mem_mb=SCORING_MEM_MB["proteomic"],
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    log:
        "logs/score_pyaging_proteomic/MGH_COVID19.log",
    shell:
        SCORING_PYTHON + " olink --dataset MGH_COVID19 "
        "--matrix {input.clock_inputs:q} --schema {input.schema:q} --input-map {input.input_map:q} "
        "--pins {input.pins:q} "
        "--analysis {params.analysis:q} --output {output.scores:q} --log {log:q} "
        "{params.levels}"
        + record_step(
            "03.score_pyaging_proteomic",
            dataset="MGH_COVID19",
            producer="hrgaming.scoring.pyaging",
            sections=("pyaging",),
            inputs=("clock_inputs", "schema", "input_map"),
            outputs=SCORING_REPORTS,
            pyaging_pins="pins",
            pyaging_modality="proteomic",
        )
