"""Dry-run checks for the real light-path Snakemake graph."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

from hrgaming.analysis_frames import repository_dataset_order
from hrgaming.paths import ROOT
from hrgaming.processed_checkpoint import analysis_inputs, resolve_adopted_analysis_inputs


def _run(*arguments: str, root: Path = ROOT) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    # Resolve the path so that the macOS symlink from /var to /private/var cannot
    # change the cache path Snakemake records between runs.
    scratch = Path(tempfile.gettempdir()).resolve()
    environment["XDG_CACHE_HOME"] = str(scratch / "hrgaming-snake-cache")
    environment["MPLCONFIGDIR"] = str(scratch / "hrgaming-workflow-mpl")
    environment["HRGAMING_ROOT"] = str(root)
    environment["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "--snakefile",
            "workflow/Snakefile",
            "--cores",
            "2",
            "--scheduler",
            "greedy",
            "--dry-run",
            "--nocolor",
            *arguments,
        ],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
    )


@pytest.fixture
def adopted_inputs():
    """Use the accepted production checkpoint only when all files are available."""
    try:
        return resolve_adopted_analysis_inputs(
            ROOT, ROOT / "results/reports/processed_checkpoint_adoption.json"
        )
    except (OSError, ValueError) as error:
        pytest.skip(f"production checkpoint unavailable in this checkout: {error}")


def test_production_graph_declares_checkpoint_parallel_fits_and_complete_groups(adopted_inputs):
    """A dry run from accepted inputs plans independent fits and grouped update outputs."""
    # The registry and the declared scope define the inventory. Every scope dataset
    # contributes, and nothing outside the scope does.
    assert {dataset for dataset, _path, _role in analysis_inputs(ROOT)} == set(
        repository_dataset_order()
    )
    result = _run("--forceall")
    assert result.returncode == 0, result.stderr + result.stdout
    for rule in (
        "checkpoint configuration_manifest",
        "rule gaming:",
        "rule gaming_sweeps:",
        "rule forest_hr_ci:",
        "rule r2d_results:",
        "rule ph_tests:",
        "rule robust_validation:",
        "rule derived_tables:",
    ):
        assert rule in result.stdout
    assert "extended_data_figure_8_ph.csv (update)" in result.stdout
    assert "cross_dataset_gaming_summary.csv (update)" in result.stdout
    assert adopted_inputs[-1].identifier in result.stdout


def _heavy_root(root: Path) -> Path:
    """Copy the workflow, configuration, and package into a data-free checkout."""
    for name in ("config", "workflow", "src/hrgaming"):
        shutil.copytree(ROOT / name, root / name)
    shutil.copyfile(ROOT / "pyproject.toml", root / "pyproject.toml")
    return root


_SCORING_TARGETS = {
    "score_pyaging_dnam": "data/processed/GSE224218_clock_predictions.csv",
    "score_pyaging_dnam_tcga_skcm": "data/processed/TCGA-SKCM/TCGA-SKCM_clock_predictions.csv",
    "score_pyaging_transcriptomic_tcga_normal": (
        "data/processed/TCGA-NORMAL_transcriptomic_scores.csv"
    ),
    "score_pyaging_bloodchem": "data/processed/bloodchem/NHANES_III.csv",
}


def test_heavy_rules_plan_without_data_or_results(tmp_path):
    """Acquisition, builders, CpGPT proxies and scoring all plan in a data-free checkout.

    GEO and NHANES files come from registry URLs, NHANES_DNAM files from its pinned
    registry downloads, and TCGA-SKCM files from the frozen GDC manifest. Only
    light-path rules resolve the adopted checkpoint and configuration manifest, so
    these targets need neither ``data/`` nor ``results/``. The scoring rules write the
    Stage 04 tables with their fill and range reports. The DNAm scoring rules read
    ``<name>_cpgpt_proxies.csv`` beside their scores, and ``cpgpt_repeatability`` writes
    the configured cohort's table.
    """
    root = _heavy_root(tmp_path / "repository")
    registry = yaml.safe_load((ROOT / "config/datasets.yaml").read_text())["datasets"]

    result = _run(
        "--printshellcmds",
        "data/processed/GSE224218_pheno.csv",
        "data/interim/GSE224218/betas.parquet",
        "data/processed/NHANES_DNAM/NHANES_DNAM.csv",
        "data/interim/NHANES_III/clock_inputs.parquet",
        "data/interim/NHANES_IV/attrition.csv",
        "data/interim/TCGA-NORMAL/rna_counts.parquet",
        "data/interim/TCGA-SKCM/betas.parquet",
        *_SCORING_TARGETS.values(),
        "data/processed/GSE224218_cpgpt_repeatability.csv",
        root=root,
    )

    assert result.returncode == 0, result.stderr + result.stdout
    for rule in (
        "acquire_geo",
        "build_geo_phenotype",
        "build_geo_betas",
        "acquire_nhanes_dnam",
        "build_nhanes_dnam_cohort",
        "acquire_nhanes",
        "build_nhanes_cohort",
        "acquire_tcga_skcm",
        "build_tcga_skcm_cohort",
        "acquire_tcga_normal",
        "build_tcga_normal_cohort",
        "build_tcga_normal_rna",
        "build_tcga_skcm_betas",
        "score_cpgpt_proxies",
        "score_cpgpt_proxies_tcga_skcm",
        "cpgpt_repeatability",
        *_SCORING_TARGETS,
    ):
        assert f"rule {rule}:" in result.stdout
    for dataset in ("GSE224218", "NHANES_III", "NHANES_IV"):
        for url in registry[dataset]["downloads"]:
            assert f"--url {url}" in result.stdout
    for download in registry["NHANES_DNAM"]["pinned_downloads"]:
        assert (
            f"--pinned {download['name']} {download['url']} {download['sha256']} {download['size']}"
        ) in result.stdout
    for target in _SCORING_TARGETS.values():
        stem = target.removesuffix(".csv")
        for report in ("fill_report", "feature_fill_report", "range_report"):
            assert f"{stem}_{report}.csv" in result.stdout
    for fragment in (
        "-m hrgaming.nhanes --dataset NHANES_IV",
        "-m hrgaming.tcga_skcm.acquisition --gdc-manifest config/tcga_skcm_manifest.json "
        "--audit config/tcga_skcm_manifest_audit.json",
        *(f"-m hrgaming.tcga_skcm.build {product} " for product in ("cohort", "betas")),
        "-m hrgaming.acquisition --dataset NHANES_DNAM --pinned dnmepi.sas7bdat",
        "-m hrgaming.nhanes_dnam --manifest data/raw/NHANES_DNAM/acquisition_manifest.json "
        "--input-map config/schemas/nhanes_dnam_inputs.yaml "
        "--lmf-map config/schemas/nhanes_linage2_inputs.yaml",
        "--time-origin data/processed/NHANES_DNAM/NHANES_DNAM_time_origin.csv",
        "--attrition data/processed/NHANES_DNAM/attrition.csv",
        "--missingness data/processed/NHANES_DNAM/missingness.csv",
        "-m hrgaming.scoring.pyaging geo-dnam --dataset GSE224218 "
        "--matrix data/interim/GSE224218/betas.parquet",
        "-m hrgaming.scoring.pyaging tcga-dnam --dataset TCGA-SKCM",
        "-m hrgaming.tcga_normal.rna rna ",
        "-m hrgaming.scoring.pyaging tcga-normal --dataset TCGA-NORMAL "
        "--matrix data/interim/TCGA-NORMAL/rna_counts.parquet",
        "-m hrgaming.scoring.pyaging nhanes --dataset NHANES_III "
        "--matrix data/interim/NHANES_III/clock_inputs.parquet "
        "--schema config/schemas/NHANES_III.schema.yaml --pins config/pyaging_models.json",
        "-m hrgaming.scoring.cpgpt geo --dataset GSE224218 "
        "--matrix data/interim/GSE224218/betas.parquet",
        "--pins config/cpgpt_artifacts.json",
        "--output data/processed/GSE224218_cpgpt_proxies.csv",
        "-m hrgaming.scoring.cpgpt tcga --dataset TCGA-SKCM",
        "--output data/processed/TCGA-SKCM/TCGA-SKCM_cpgpt_proxies.csv",
        "-m hrgaming.scoring.cpgpt repeatability --dataset GSE224218",
        "--pyaging-pins config/pyaging_models.json",
        "--proxies data/processed/GSE224218_cpgpt_proxies.csv",
        "--proxies data/processed/TCGA-SKCM/TCGA-SKCM_cpgpt_proxies.csv",
        "data/processed/GSE224218_cpgpt_proxies_report.csv",
        "data/processed/TCGA-SKCM/TCGA-SKCM_cpgpt_proxies_report.csv",
    ):
        assert fragment in result.stdout
    assert "checkpoint configuration_manifest" not in result.stdout
