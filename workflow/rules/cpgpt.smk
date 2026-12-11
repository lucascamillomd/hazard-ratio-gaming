"""Predict the CpGPT 0.0.13 plasma-protein proxies for cpgptgrimage3 (heavy path).

``score_cpgpt_proxies`` (GEO) and ``score_cpgpt_proxies_tcga_skcm`` run
``python -m hrgaming.scoring.cpgpt`` once per DNAm cohort. Each run verifies
``config/cpgpt_artifacts.json`` before any prediction. It then writes
``<name>_cpgpt_proxies.csv`` (the 16 proxies, in ``pyaging.cpgpt_proxy_features``
order) and ``<name>_cpgpt_proxies_report.csv`` (the missing-input fraction and seed
for each sample) beside the cohort's clock scores, in one transaction. The DNAm
scoring rules in score.smk read the proxies table.

``cpgpt_repeatability`` reruns CpGPT on ``cpgpt.repeatability_dataset`` with
``cpgpt.seed`` and ``cpgpt.repeatability_seed``. Beside that cohort's proxies, it
writes the Pearson r of each proxy and of the resulting cpgptgrimage3 score. The
4,689 vocabulary CpGs fit within ``max_input_length``, so the seed only reorders
tokens, and the CpGPT 0.0.13 encoder does not depend on token order. The check
therefore measures floating-point nondeterminism, not sensitivity to the seed. It is
a separate target, and no rule here reads its output.

As in score.smk, every input is read through ``ancient()`` and no source code is
declared, so ``rule all`` never plans these rules. They need the ``scoring`` extra
in ``.venv``. They use GEO_DATASET_PATTERN, LOG_LEVELS, PYAGING_PINS, record_step and
ANALYSIS from the Snakefile and score.smk.

Each rule ends with ``record_step``, which writes the provenance record
``results/reports/provenance/03_<name>_<dataset>.json`` for the proxies or the
repeatability table. The record ties them to the betas, the phenotype and every
pinned CpGPT artifact. For the repeatability check it also lists the pinned
cpgptgrimage3 models. ``publish_cpgpt_repeatability`` (in workflow/Snakefile, next
to ``heavy``) publishes the table as ``results/tables/cpgpt_repeatability.csv`` with
a companion note, using the same transactional publication as Stages 04–07.

CpGPT reads only the model's 4,689 vocabulary CpGs and copies only their rows of the
5.2 GB embedding table, so a run peaks at 1.3–1.6 GB resident (``/usr/bin/time -l``).
``mem_mb`` adds a margin. The DNAm scoring rules declare 7900 MB under
``--resources mem_mb=8000``, so a CpGPT job never runs beside a DNAm scoring job.
"""

CPGPT_PINS = "config/cpgpt_artifacts.json"
CPGPT_MEM_MB = 2500
CPGPT_PYTHON = "MallocLargeCache=0 .venv/bin/python -m hrgaming.scoring.cpgpt"
REPEATABILITY_DATASET = ANALYSIS.cpgpt.repeatability_dataset
CPGPT_HEAD_CLOCK = next(
    clock for clock, spec in ANALYSIS.pyaging.clocks.items() if spec.pyaging_name == "cpgptgrimage3"
)


def proxy_outputs(proxies, dataset="{dataset}"):
    """Return the proxies table, the report written beside it, and its provenance record."""
    return {
        "proxies": update(proxies),
        "report": update(proxies.removesuffix(".csv") + "_report.csv"),
        "provenance": update(record_path("03.score_cpgpt_proxies", dataset)),
    }


rule score_cpgpt_proxies:
    input:
        betas=ancient("data/interim/{dataset}/betas.parquet"),
        phenotype=ancient("data/processed/{dataset}_pheno.csv"),
        pins=ancient(CPGPT_PINS),
    output:
        **proxy_outputs("data/processed/{dataset}_cpgpt_proxies.csv"),
    resources:
        mem_mb=CPGPT_MEM_MB,
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    wildcard_constraints:
        dataset=GEO_DATASET_PATTERN,
    log:
        "logs/score_cpgpt_proxies/{dataset}.log",
    shell:
        CPGPT_PYTHON + " geo --dataset {wildcards.dataset} "
        "--matrix {input.betas:q} --phenotype {input.phenotype:q} --pins {input.pins:q} "
        "--analysis {params.analysis:q} --output {output.proxies:q} --log {log:q} "
        "{params.levels}"
        + record_step(
            "03.score_cpgpt_proxies",
            producer="hrgaming.scoring.cpgpt",
            sections=("cpgpt", "pyaging"),
            inputs=("betas", "phenotype"),
            outputs=("proxies", "report"),
            cpgpt_pins="pins",
        )


rule score_cpgpt_proxies_tcga_skcm:
    input:
        betas=ancient("data/interim/TCGA-SKCM/betas.parquet"),
        selected=ancient("data/processed/TCGA-SKCM/selected_samples.csv"),
        phenotype=ancient("data/processed/TCGA-SKCM/phenotype.csv"),
        pins=ancient(CPGPT_PINS),
    output:
        **proxy_outputs("data/processed/TCGA-SKCM/TCGA-SKCM_cpgpt_proxies.csv", "TCGA-SKCM"),
    resources:
        mem_mb=CPGPT_MEM_MB,
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    log:
        "logs/score_cpgpt_proxies/TCGA-SKCM.log",
    shell:
        CPGPT_PYTHON + " tcga --dataset TCGA-SKCM "
        "--matrix {input.betas:q} --selected {input.selected:q} "
        "--phenotype {input.phenotype:q} --pins {input.pins:q} "
        "--analysis {params.analysis:q} --output {output.proxies:q} --log {log:q} "
        "{params.levels}"
        + record_step(
            "03.score_cpgpt_proxies",
            dataset="TCGA-SKCM",
            producer="hrgaming.scoring.cpgpt",
            sections=("cpgpt", "pyaging", "tcga_skcm"),
            inputs=("betas", "selected", "phenotype"),
            outputs=("proxies", "report"),
            cpgpt_pins="pins",
        )


rule cpgpt_repeatability:
    input:
        betas=ancient(f"data/interim/{REPEATABILITY_DATASET}/betas.parquet"),
        phenotype=ancient(f"data/processed/{REPEATABILITY_DATASET}_pheno.csv"),
        pins=ancient(CPGPT_PINS),
        pyaging_pins=ancient(PYAGING_PINS),
    output:
        table=update(f"data/processed/{REPEATABILITY_DATASET}_cpgpt_repeatability.csv"),
        provenance=update(record_path("03.cpgpt_repeatability", REPEATABILITY_DATASET)),
    resources:
        mem_mb=CPGPT_MEM_MB,
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    log:
        f"logs/cpgpt_repeatability/{REPEATABILITY_DATASET}.log",
    shell:
        CPGPT_PYTHON + f" repeatability --dataset {REPEATABILITY_DATASET} "
        "--matrix {input.betas:q} --phenotype {input.phenotype:q} --pins {input.pins:q} "
        "--pyaging-pins {input.pyaging_pins:q} --analysis {params.analysis:q} "
        "--output {output.table:q} --log {log:q} {params.levels}"
        + record_step(
            "03.cpgpt_repeatability",
            dataset=REPEATABILITY_DATASET,
            producer="hrgaming.scoring.cpgpt",
            sections=("cpgpt", "pyaging"),
            inputs=("betas", "phenotype"),
            outputs=("table",),
            cpgpt_pins="pins",
            pyaging_pins="pyaging_pins",
            pyaging_clocks=(CPGPT_HEAD_CLOCK,),
        )
