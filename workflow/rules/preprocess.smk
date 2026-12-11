"""Build the GEO, NHANES, MGH and TCGA cohorts and matrices (heavy path).

``rule all`` plans these rules only when an adopted checkpoint file it needs is
missing. It reads existing checkpoint files through ``ancient()``, and these rules
read their acquisition manifest through ``ancient()`` and declare no source-code
inputs, so neither a newer manifest nor a code edit re-plans them. To rebuild an
existing output, pass ``--forcerun``.

The NHANES builder also reads its input map through ``ancient()`` and needs the
scoring extra (``pyreadr``) in ``.venv``. The NHANES_DNAM builder reads its own map
and the NHANES map (for the Linked Mortality File layout) through ``ancient()``. It
writes the cohort's Stage 04 table directly, because NCHS precomputed the clock
scores. The TCGA-SKCM builders read the frozen GDC manifest and audit through
``ancient()``. The RNA and beta builds also read the cohort's selected ledger through
``ancient()``. A copy of the ledger taken from the checkpoint (as in the clean-room
light rebuild) therefore never plans the TCGA-SKCM matrix, scoring or acquisition
rules. A missing matrix is still built. To rebuild an existing matrix after a new
ledger, pass ``--forcerun``.

The rules use GEO_DOWNLOADS, GEO_DATASET_PATTERN, NHANES_DATASET_PATTERN,
TCGA_SKCM_FROZEN, TCGA_NORMAL_FROZEN, LOG_LEVELS and record_step from
workflow/Snakefile.

Each rule ends with ``record_step``, which writes the provenance record
``results/reports/provenance/<NN>_<name>_<dataset>.json`` for its outputs. The record
ties them to the acquisition manifest (which lists the SHA-256 of every raw file),
the rule's other inputs, the configuration and the code.
"""

from hrgaming.geo_cohorts import BETA_SOURCES

# Declared memory in MB. The Makefile caps the sum with ``--resources mem_mb=8000``.
# The measured peak resident sets are 4.1 GB for the TCGA-SKCM betas and 0.8 GB for
# NHANES. The GEO matrix parse (a float64 matrix, its transpose and a Parquet round
# trip) has not been measured, so it claims the whole budget and never runs beside a
# DNAm scoring job. The NHANES_DNAM build reads two DEMO files, two Linked Mortality
# Files and the 1.2 MB dnmepi file.
BUILD_MEM_MB = {
    "geo_phenotype": 1000,
    "geo_betas": 8000,
    "nhanes_cohort": 1500,
    "nhanes_dnam_cohort": 1000,
    "mgh_cohort": 1500,
    "tcga_skcm_cohort": 1000,
    # The TCGA-NORMAL cohort build peaked at 392 MB resident, so 600 MB leaves 53%
    # headroom. The RNA build peaked at 3.91 GB (740 STAR columns, /usr/bin/time -l),
    # so 5 GB leaves 28% headroom.
    "tcga_normal_cohort": 600,
    "tcga_normal_rna": 5000,
    "tcga_skcm_betas": 5000,
}

PARSED_BETA_PATTERN = "|".join(
    re.escape(dataset) for dataset in sorted(set(BETA_SOURCES) & set(GEO_DOWNLOADS))
)


rule build_geo_phenotype:
    input:
        manifest=ancient("data/raw/{dataset}/acquisition_manifest.json"),
    output:
        phenotype=update("data/processed/{dataset}_pheno.csv"),
        provenance=update(record_path("01.build_phenotype", "{dataset}")),
    params:
        levels=LOG_LEVELS,
    wildcard_constraints:
        dataset=GEO_DATASET_PATTERN,
    resources:
        mem_mb=BUILD_MEM_MB["geo_phenotype"],
    log:
        "logs/build_geo_phenotype/{dataset}.log",
    shell:
        ".venv/bin/python -m hrgaming.geo_cohorts phenotype --dataset {wildcards.dataset} "
        "--manifest {input.manifest:q} --output {output.phenotype:q} --log {log:q} {params.levels}"
        + record_step(
            "01.build_phenotype",
            producer="hrgaming.geo_cohorts",
            inputs=("manifest",),
            outputs=("phenotype",),
        )


rule build_geo_betas:
    input:
        manifest=ancient("data/raw/{dataset}/acquisition_manifest.json"),
    output:
        betas=update("data/interim/{dataset}/betas.parquet"),
        provenance=update(record_path("02.build_betas", "{dataset}")),
    params:
        levels=LOG_LEVELS,
    wildcard_constraints:
        dataset=PARSED_BETA_PATTERN,
    resources:
        mem_mb=BUILD_MEM_MB["geo_betas"],
    log:
        "logs/build_geo_betas/{dataset}.log",
    shell:
        ".venv/bin/python -m hrgaming.geo_cohorts betas --dataset {wildcards.dataset} "
        "--manifest {input.manifest:q} --output {output.betas:q} --log {log:q} {params.levels}"
        + record_step(
            "02.build_betas",
            producer="hrgaming.geo_cohorts",
            inputs=("manifest",),
            outputs=("betas",),
        )


rule build_nhanes_cohort:
    input:
        manifest=ancient("data/raw/{dataset}/acquisition_manifest.json"),
        input_map=ancient("config/schemas/nhanes_linage2_inputs.yaml"),
    output:
        clock_inputs=update("data/interim/{dataset}/clock_inputs.parquet"),
        attrition=update("data/interim/{dataset}/attrition.csv"),
        provenance=update(record_path("01.build_cohort", "{dataset}")),
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    wildcard_constraints:
        dataset=NHANES_DATASET_PATTERN,
    resources:
        mem_mb=BUILD_MEM_MB["nhanes_cohort"],
    log:
        "logs/build_nhanes_cohort/{dataset}.log",
    shell:
        ".venv/bin/python -m hrgaming.nhanes --dataset {wildcards.dataset} "
        "--manifest {input.manifest:q} --input-map {input.input_map:q} "
        "--analysis {params.analysis:q} --output {output.clock_inputs:q} "
        "--attrition {output.attrition:q} --log {log:q} {params.levels}"
        + record_step(
            "01.build_cohort",
            producer="hrgaming.nhanes",
            sections=("pyaging",),
            inputs=("manifest", "input_map"),
            outputs=("clock_inputs", "attrition"),
        )


rule build_nhanes_dnam_cohort:
    input:
        manifest=ancient("data/raw/NHANES_DNAM/acquisition_manifest.json"),
        input_map=ancient("config/schemas/nhanes_dnam_inputs.yaml"),
        lmf_map=ancient("config/schemas/nhanes_linage2_inputs.yaml"),
    output:
        table=update("data/processed/NHANES_DNAM/NHANES_DNAM.csv"),
        time_origin=update("data/processed/NHANES_DNAM/NHANES_DNAM_time_origin.csv"),
        attrition=update("data/processed/NHANES_DNAM/attrition.csv"),
        missingness=update("data/processed/NHANES_DNAM/missingness.csv"),
        provenance=update(record_path("01.build_cohort", "NHANES_DNAM")),
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    resources:
        mem_mb=BUILD_MEM_MB["nhanes_dnam_cohort"],
    log:
        "logs/build_nhanes_dnam_cohort/NHANES_DNAM.log",
    shell:
        ".venv/bin/python -m hrgaming.nhanes_dnam --manifest {input.manifest:q} "
        "--input-map {input.input_map:q} --lmf-map {input.lmf_map:q} "
        "--analysis {params.analysis:q} --table {output.table:q} "
        "--time-origin {output.time_origin:q} --attrition {output.attrition:q} "
        "--missingness {output.missingness:q} --log {log:q} {params.levels}"
        + record_step(
            "01.build_cohort",
            dataset="NHANES_DNAM",
            producer="hrgaming.nhanes_dnam",
            sections=("pyaging",),
            inputs=("manifest", "input_map", "lmf_map"),
            outputs=("table", "time_origin", "attrition", "missingness"),
        )


rule build_mgh_covid19_cohort:
    input:
        manifest=ancient("data/raw/MGH_COVID19/acquisition_manifest.json"),
        input_map=ancient("config/schemas/mgh_covid19_inputs.yaml"),
        aliases=ancient("config/mgh_olink_symbol_aliases.csv"),
    output:
        clock_inputs=update("data/interim/MGH_COVID19/clock_inputs.parquet"),
        exclusions=update("data/interim/MGH_COVID19/exclusions.csv"),
        provenance=update(record_path("01.build_cohort", "MGH_COVID19")),
    params:
        levels=LOG_LEVELS,
    resources:
        mem_mb=BUILD_MEM_MB["mgh_cohort"],
    log:
        "logs/build_mgh_covid19_cohort/MGH_COVID19.log",
    shell:
        ".venv/bin/python -m hrgaming.mgh_covid --manifest {input.manifest:q} "
        "--input-map {input.input_map:q} --aliases {input.aliases:q} "
        "--clock-inputs {output.clock_inputs:q} --exclusions {output.exclusions:q} "
        "--log {log:q} {params.levels}"
        + record_step(
            "01.build_cohort",
            dataset="MGH_COVID19",
            producer="hrgaming.mgh_covid",
            inputs=("manifest", "input_map", "aliases"),
            outputs=("clock_inputs", "exclusions"),
        )


rule build_tcga_skcm_cohort:
    input:
        manifest=ancient("data/raw/TCGA-SKCM/acquisition_manifest.json"),
        gdc_manifest=ancient(TCGA_SKCM_FROZEN["manifest"]),
        audit=ancient(TCGA_SKCM_FROZEN["audit"]),
    output:
        **{
            name.removesuffix(".csv"): update(f"data/processed/TCGA-SKCM/{name}")
            for name in TCGA_SKCM_COHORT_FILES
        },
        provenance=update(record_path("01.build_cohort", "TCGA-SKCM")),
    params:
        analysis="config/analysis",
        output_dir="data/processed/TCGA-SKCM",
        levels=LOG_LEVELS,
    resources:
        mem_mb=BUILD_MEM_MB["tcga_skcm_cohort"],
    log:
        "logs/build_tcga_skcm_cohort/TCGA-SKCM.log",
    shell:
        ".venv/bin/python -m hrgaming.tcga_skcm.build cohort "
        "--manifest {input.manifest:q} --gdc-manifest {input.gdc_manifest:q} "
        "--audit {input.audit:q} --analysis {params.analysis:q} "
        "--output-dir {params.output_dir:q} --log {log:q} {params.levels}"
        + record_step(
            "01.build_cohort",
            dataset="TCGA-SKCM",
            producer="hrgaming.tcga_skcm.build",
            sections=("tcga_skcm",),
            inputs=("manifest", "gdc_manifest", "audit"),
            outputs=tuple(name.removesuffix(".csv") for name in TCGA_SKCM_COHORT_FILES),
        )


rule build_tcga_skcm_betas:
    input:
        manifest=ancient("data/raw/TCGA-SKCM/acquisition_manifest.json"),
        gdc_manifest=ancient(TCGA_SKCM_FROZEN["manifest"]),
        selected=ancient("data/processed/TCGA-SKCM/selected_samples.csv"),
    output:
        matrix=update("data/interim/TCGA-SKCM/betas.parquet"),
        provenance=update(record_path("02.build_betas", "TCGA-SKCM")),
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    resources:
        mem_mb=BUILD_MEM_MB["tcga_skcm_betas"],
    log:
        "logs/build_tcga_skcm_betas/TCGA-SKCM.log",
    shell:
        ".venv/bin/python -m hrgaming.tcga_skcm.build betas "
        "--manifest {input.manifest:q} --gdc-manifest {input.gdc_manifest:q} "
        "--selected {input.selected:q} --analysis {params.analysis:q} "
        "--output {output.matrix:q} --log {log:q} {params.levels}"
        + record_step(
            "02.build_betas",
            dataset="TCGA-SKCM",
            producer="hrgaming.tcga_skcm.build",
            sections=("tcga_skcm",),
            inputs=("manifest", "gdc_manifest", "selected"),
            outputs=("matrix",),
        )


rule build_tcga_normal_cohort:
    input:
        manifest=ancient("data/raw/TCGA-NORMAL/acquisition_manifest.json"),
        gdc_manifest=ancient(TCGA_NORMAL_FROZEN["manifest"]),
    output:
        **{
            name.removesuffix(".csv"): update(f"data/processed/TCGA-NORMAL/{name}")
            for name in TCGA_NORMAL_COHORT_FILES
        },
        provenance=update(record_path("01.build_cohort", "TCGA-NORMAL")),
    params:
        analysis="config/analysis",
        output_dir="data/processed/TCGA-NORMAL",
        levels=LOG_LEVELS,
    resources:
        mem_mb=BUILD_MEM_MB["tcga_normal_cohort"],
    log:
        "logs/build_tcga_normal_cohort/TCGA-NORMAL.log",
    shell:
        ".venv/bin/python -m hrgaming.tcga_normal.build cohort "
        "--manifest {input.manifest:q} --gdc-manifest {input.gdc_manifest:q} "
        "--analysis {params.analysis:q} --output-dir {params.output_dir:q} "
        "--log {log:q} {params.levels}"
        + record_step(
            "01.build_cohort", dataset="TCGA-NORMAL", producer="hrgaming.tcga_normal.build",
            sections=("tcga_normal",), inputs=("manifest", "gdc_manifest"),
            outputs=tuple(name.removesuffix(".csv") for name in TCGA_NORMAL_COHORT_FILES),
        )


rule build_tcga_normal_rna:
    input:
        manifest=ancient("data/raw/TCGA-NORMAL/acquisition_manifest.json"),
        gdc_manifest=ancient(TCGA_NORMAL_FROZEN["manifest"]),
        selected=ancient("data/processed/TCGA-NORMAL/selected_samples.csv"),
    output:
        matrix=update("data/interim/TCGA-NORMAL/rna_counts.parquet"),
        provenance=update(record_path("02.build_rna_counts", "TCGA-NORMAL")),
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    resources:
        mem_mb=BUILD_MEM_MB["tcga_normal_rna"],
    log:
        "logs/build_tcga_normal_rna/TCGA-NORMAL.log",
    shell:
        ".venv/bin/python -m hrgaming.tcga_normal.rna rna "
        "--manifest {input.manifest:q} --gdc-manifest {input.gdc_manifest:q} "
        "--selected {input.selected:q} --analysis {params.analysis:q} "
        "--output {output.matrix:q} --log {log:q} {params.levels}"
        + record_step(
            "02.build_rna_counts", dataset="TCGA-NORMAL", producer="hrgaming.tcga_normal.rna",
            sections=("tcga_normal",), inputs=("manifest", "gdc_manifest", "selected"),
            outputs=("matrix",),
        )
