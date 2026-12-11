"""Download the public data for the heavy path, creating files and never overwriting them.

``rule all`` reads the adopted processed checkpoint through ``ancient()``, and the
builders read these acquisition manifests through ``ancient()``. ``rule all``
therefore plans an acquisition only when a checkpoint file it needs is missing. To
refresh an existing manifest, pass ``--forcerun`` with ``acquire_geo``,
``acquire_nhanes``, ``acquire_nhanes_dnam``, ``acquire_mgh_covid19``,
``acquire_tcga_skcm`` or ``acquire_tcga_normal``.

The TCGA-SKCM files come from the frozen GDC manifest and clinical audit, read
through ``ancient()``. TCGA-NORMAL uses its frozen GDC manifest and the TCGA-CDR
workbook pinned in the configuration. The rules use GEO_DOWNLOADS,
GEO_DATASET_PATTERN, NHANES_DOWNLOADS, NHANES_DATASET_PATTERN, NHANES_DNAM_DOWNLOADS,
MGH_DOWNLOADS, pinned_arguments, TCGA_SKCM_FROZEN, TCGA_NORMAL_FROZEN and LOG_LEVELS
from workflow/Snakefile.

Each rule ends with ``record_step`` (workflow/Snakefile). It writes the provenance
record ``results/reports/provenance/01_acquire_<dataset>.json`` for the acquisition
manifest, which lists the URL, size and SHA-256 of every downloaded file.
"""

# Downloads stream to disk, so the process itself is the largest resident set.
ACQUIRE_MEM_MB = 1000


rule acquire_geo:
    output:
        manifest=update("data/raw/{dataset}/acquisition_manifest.json"),
        provenance=update(record_path("01.acquire", "{dataset}")),
    params:
        urls=lambda wildcards: " ".join(
            f"--url {shlex.quote(url)}" for url in GEO_DOWNLOADS[wildcards.dataset]
        ),
        levels=LOG_LEVELS,
    wildcard_constraints:
        dataset=GEO_DATASET_PATTERN,
    resources:
        mem_mb=ACQUIRE_MEM_MB,
    log:
        "logs/acquire_geo/{dataset}.log",
    shell:
        ".venv/bin/python -m hrgaming.acquisition --dataset {wildcards.dataset} {params.urls} "
        "--manifest {output.manifest:q} --log {log:q} {params.levels}"
        + record_step("01.acquire", producer="hrgaming.acquisition", outputs=("manifest",))


rule acquire_nhanes:
    output:
        manifest=update("data/raw/{dataset}/acquisition_manifest.json"),
        provenance=update(record_path("01.acquire", "{dataset}")),
    params:
        urls=lambda wildcards: " ".join(
            f"--url {shlex.quote(url)}" for url in NHANES_DOWNLOADS[wildcards.dataset]
        ),
        levels=LOG_LEVELS,
    wildcard_constraints:
        dataset=NHANES_DATASET_PATTERN,
    resources:
        mem_mb=ACQUIRE_MEM_MB,
    log:
        "logs/acquire_nhanes/{dataset}.log",
    shell:
        ".venv/bin/python -m hrgaming.acquisition --dataset {wildcards.dataset} {params.urls} "
        "--manifest {output.manifest:q} --log {log:q} {params.levels}"
        + record_step("01.acquire", producer="hrgaming.acquisition", outputs=("manifest",))


rule acquire_nhanes_dnam:
    output:
        manifest=update("data/raw/NHANES_DNAM/acquisition_manifest.json"),
        provenance=update(record_path("01.acquire", "NHANES_DNAM")),
    params:
        pinned=pinned_arguments(NHANES_DNAM_DOWNLOADS),
        levels=LOG_LEVELS,
    resources:
        mem_mb=ACQUIRE_MEM_MB,
    log:
        "logs/acquire_nhanes_dnam/NHANES_DNAM.log",
    shell:
        ".venv/bin/python -m hrgaming.acquisition --dataset NHANES_DNAM {params.pinned} "
        "--manifest {output.manifest:q} --log {log:q} {params.levels}"
        + record_step(
            "01.acquire",
            dataset="NHANES_DNAM",
            producer="hrgaming.acquisition",
            outputs=("manifest",),
        )


rule acquire_mgh_covid19:
    output:
        manifest=update("data/raw/MGH_COVID19/acquisition_manifest.json"),
        provenance=update(record_path("01.acquire", "MGH_COVID19")),
    params:
        pinned=pinned_arguments(MGH_DOWNLOADS),
        levels=LOG_LEVELS,
    resources:
        mem_mb=ACQUIRE_MEM_MB,
    log:
        "logs/acquire_mgh_covid19/MGH_COVID19.log",
    shell:
        ".venv/bin/python -m hrgaming.acquisition --dataset MGH_COVID19 {params.pinned} "
        "--manifest {output.manifest:q} --log {log:q} {params.levels}"
        + record_step(
            "01.acquire",
            dataset="MGH_COVID19",
            producer="hrgaming.acquisition",
            outputs=("manifest",),
        )


rule acquire_tcga_skcm:
    input:
        gdc_manifest=ancient(TCGA_SKCM_FROZEN["manifest"]),
        audit=ancient(TCGA_SKCM_FROZEN["audit"]),
    output:
        manifest=update("data/raw/TCGA-SKCM/acquisition_manifest.json"),
        provenance=update(record_path("01.acquire", "TCGA-SKCM")),
    params:
        levels=LOG_LEVELS,
    resources:
        mem_mb=ACQUIRE_MEM_MB,
    log:
        "logs/acquire_tcga_skcm/TCGA-SKCM.log",
    shell:
        ".venv/bin/python -m hrgaming.tcga_skcm.acquisition "
        "--gdc-manifest {input.gdc_manifest:q} --audit {input.audit:q} "
        "--manifest {output.manifest:q} --log {log:q} {params.levels}"
        + record_step(
            "01.acquire",
            dataset="TCGA-SKCM",
            producer="hrgaming.tcga_skcm.acquisition",
            inputs=("gdc_manifest", "audit"),
            outputs=("manifest",),
        )


rule acquire_tcga_normal:
    input:
        gdc_manifest=ancient(TCGA_NORMAL_FROZEN["manifest"]),
    output:
        manifest=update("data/raw/TCGA-NORMAL/acquisition_manifest.json"),
        provenance=update(record_path("01.acquire", "TCGA-NORMAL")),
    params:
        analysis="config/analysis",
        levels=LOG_LEVELS,
    resources:
        mem_mb=ACQUIRE_MEM_MB,
    log:
        "logs/acquire_tcga_normal/TCGA-NORMAL.log",
    shell:
        ".venv/bin/python -m hrgaming.tcga_normal.acquisition "
        "--gdc-manifest {input.gdc_manifest:q} --analysis {params.analysis:q} "
        "--manifest {output.manifest:q} --log {log:q} {params.levels}"
        + record_step(
            "01.acquire", dataset="TCGA-NORMAL", producer="hrgaming.tcga_normal.acquisition",
            sections=("tcga_normal",), inputs=("gdc_manifest",), outputs=("manifest",),
        )
