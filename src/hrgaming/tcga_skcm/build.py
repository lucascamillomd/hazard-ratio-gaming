"""TCGA-SKCM cohort ledgers and beta matrix from manifest-verified raw files.

Every consumed raw file is checked against the dataset's acquisition manifest (SHA-256) before it is
read. GDC's published MD5 was checked at acquisition. The module builds two products:

- ``cohort``: the five ledgers (``selected_samples.csv``, ``phenotype.csv``,
  ``clinical_exclusions.csv``, ``missingness.csv``, ``attrition.csv``) under
  ``data/processed/TCGA-SKCM/``, published only after the selected, scoring, and event counts equal
  ``config/analysis/tcga_skcm.yaml``.
- ``betas``: SeSAMe level-3 betas of every selected sample in the GEO beta layout
  (``data/interim/TCGA-SKCM/betas.parquet``).

Run as ``python -m hrgaming.tcga_skcm.build {cohort,betas}``. The Snakemake rules
``build_tcga_skcm_cohort`` and ``build_tcga_skcm_betas`` call it.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import pandas as pd
from loguru import logger

from hrgaming.acquisition import read_manifest, verified_inputs
from hrgaming.geo_cohorts import write_beta_matrix
from hrgaming.io import publish_bytes, resolved_destination
from hrgaming.rule_logging import add_log_arguments, rule_log
from hrgaming.tcga_skcm.acquisition import (
    CLINICAL_FILE_NAME,
    ClinicalSnapshotContract,
    load_clinical_snapshot,
    load_validated_clinical_snapshot_contract,
)
from hrgaming.tcga_skcm.contracts import TcgaManifest
from hrgaming.tcga_skcm.dnam import build_beta_matrix
from hrgaming.tcga_skcm.manifest import load_tcga_manifest
from hrgaming.tcga_skcm.outputs import (
    COHORT_FILES,
    build_cohort_artifacts,
    serialize_cohort_artifacts,
)
from hrgaming.tcga_skcm.selection import resolve_scoring_cohort

# Data type, GDC workflow, and platform each selected assay file must carry.
_ASSAYS = {
    "rna": ("Gene Expression Quantification", "STAR - Counts", None),
    "dnam": (
        "Methylation Beta Value",
        "SeSAMe Methylation Beta Estimation",
        "Illumina Human Methylation 450",
    ),
}


def build_cohort(
    acquisition_manifest: Path,
    manifest: TcgaManifest,
    contract: ClinicalSnapshotContract,
    *,
    sample_type_precedence: Sequence[str],
    expected_selected_cases: int,
    expected_scoring_cases: int,
    expected_scoring_events: int,
) -> dict[str, pd.DataFrame]:
    """Build the outcome-blind selection and collection-origin clinical ledgers.

    Args:
        acquisition_manifest: ``data/raw/TCGA-SKCM/acquisition_manifest.json``.
        manifest: Frozen GDC file snapshot used for paired selection.
        contract: Audited clinical request whose response SHA-256 the snapshot
            must match.
        sample_type_precedence: Tumour sample types, most preferred first.
        expected_selected_cases: Required paired-tumour case count.
        expected_scoring_cases: Required clinically eligible case count.
        expected_scoring_events: Required death count among eligible cases.

    Returns:
        dict[str, DataFrame]: The five ledgers keyed by file name, in
        :data:`COHORT_FILES` order.

    Raises:
        ValueError: If the clinical snapshot differs from its manifest or audit,
            or any of the three counts differs from its expected value.
    """
    (clinical_path,) = verified_inputs(acquisition_manifest, [CLINICAL_FILE_NAME])
    clinical = load_clinical_snapshot(
        clinical_path,
        expected_sha256=contract.response_sha256,
        expected_cases=contract.expected_cases,
    )
    artifacts = build_cohort_artifacts(
        manifest,
        clinical,
        sample_type_precedence=sample_type_precedence,
        expected_selected_cases=expected_selected_cases,
    )
    resolve_scoring_cohort(
        artifacts["selected_samples.csv"],
        artifacts["phenotype.csv"],
        expected_selected_cases=expected_selected_cases,
        expected_scoring_cases=expected_scoring_cases,
        expected_events=expected_scoring_events,
    )
    return artifacts


def write_cohort(artifacts: Mapping[str, pd.DataFrame], output_dir: Path) -> None:
    """Publish the five cohort ledgers as one transactional group."""
    directory = resolved_destination(Path(output_dir) / COHORT_FILES[0]).parent
    directory.mkdir(parents=True, exist_ok=True)
    publish_bytes(serialize_cohort_artifacts(artifacts, directory))


def selected_assay_files(
    selected: pd.DataFrame, manifest: TcgaManifest, modality: Literal["rna", "dnam"]
) -> pd.DataFrame:
    """Bind each selected sample to its frozen assay file for one modality.

    Args:
        selected: Selected ledger with ``case_id``, ``sample_id``, and the
            modality's ``<modality>_file_id``.
        manifest: Frozen GDC file snapshot.
        modality: ``rna`` (STAR Counts) or ``dnam`` (SeSAMe 450K betas).

    Returns:
        DataFrame: ``case_id``, ``sample_id``, ``<modality>_file_id``, and
        ``<modality>_file_name`` in ledger order.

    Raises:
        ValueError: If identifiers are missing or duplicated, a file ID is not a
            frozen file of that modality, or its case or sample differs.
    """
    file_id = f"{modality}_file_id"
    columns = ["case_id", "sample_id", file_id]
    missing = sorted(set(columns) - set(selected.columns))
    if missing:
        raise ValueError(f"selected-sample ledger is missing required columns: {missing}")
    ledger = selected.loc[:, columns].astype("string")
    for column in columns:
        if ledger[column].isna().any() or ledger[column].duplicated().any():
            raise ValueError(f"selected-sample ledger {column} must be nonmissing and unique")
    data_type, workflow, platform = _ASSAYS[modality]
    records = {record.file_id: record for record in manifest.files}
    names = []
    for row in ledger.itertuples(index=False):
        record = records.get(str(getattr(row, file_id)))
        if record is None or (record.data_type, record.workflow_type) != (data_type, workflow):
            raise ValueError(f"{getattr(row, file_id)} is not a frozen {workflow} file")
        if platform is not None and record.platform != platform:
            raise ValueError(f"{record.file_id} platform is not {platform}")
        if (record.case_id, record.sample_id) != (row.case_id, row.sample_id):
            raise ValueError(f"{record.file_id} case_id/sample_id differs from the ledger")
        names.append(record.file_name)
    return ledger.astype(str).assign(**{f"{modality}_file_name": names})


def build_betas(
    acquisition_manifest: Path,
    manifest: TcgaManifest,
    selected: pd.DataFrame,
    *,
    expected_selected_cases: int,
) -> pd.DataFrame:
    """Build the level-3 betas of every selected sample, samples by CpG.

    Raises:
        ValueError: If the ledger is not the locked cohort (before any raw file
            is read) or a file is not the acquired frozen file.
    """
    _require_selected_cases(selected, expected_selected_cases)
    files = selected_assay_files(selected, manifest, "dnam")
    paths = _acquired_frozen_files(acquisition_manifest, manifest, files["dnam_file_name"])
    return build_beta_matrix(files, paths[0].parent)


def _require_selected_cases(selected: pd.DataFrame, expected: int) -> None:
    if len(selected) != expected:
        raise ValueError(
            f"TCGA-SKCM assay builds require exactly {expected} selected cases, "
            f"found {len(selected)}"
        )


def _acquired_frozen_files(
    acquisition_manifest: Path, manifest: TcgaManifest, names: pd.Series
) -> list[Path]:
    """Return the raw files acquired under the current frozen MD5, after checking their SHA-256."""
    frozen = {record.file_name: record.md5 for record in manifest.files}
    records = read_manifest(acquisition_manifest)
    for name in names:
        record = records.get(name)
        if record is not None and record.upstream_md5 != frozen[name]:
            raise ValueError(
                f"{name} was acquired under MD5 {record.upstream_md5}, not the frozen "
                f"manifest's {frozen[name]}"
            )
    return verified_inputs(acquisition_manifest, names.tolist())


def main(argv: Sequence[str] | None = None) -> None:
    """Build one TCGA-SKCM product for the Snakemake ``build_tcga_skcm_*`` rules."""
    from hrgaming.configuration import load_analysis

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("cohort", "betas"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gdc-manifest", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--selected", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    needed = ("audit", "output_dir") if args.product == "cohort" else ("selected", "output")
    absent = [f"--{name.replace('_', '-')}" for name in needed if vars(args)[name] is None]
    if absent:
        parser.error(f"{args.product} requires {' '.join(absent)}")
    with rule_log(args):
        config = load_analysis(args.analysis).tcga_skcm
        manifest = load_tcga_manifest(args.gdc_manifest)
        if args.product == "cohort":
            contract = load_validated_clinical_snapshot_contract(manifest, args.audit)
            artifacts = build_cohort(
                args.manifest,
                manifest,
                contract,
                sample_type_precedence=config.sample_type_precedence,
                expected_selected_cases=config.expected_selected_cases,
                expected_scoring_cases=config.expected_scoring_cases,
                expected_scoring_events=config.expected_scoring_events,
            )
            write_cohort(artifacts, args.output_dir)
            phenotype = artifacts["phenotype.csv"]
            logger.info(
                "TCGA-SKCM: {} selected cases, {} scoring cases, {} events",
                len(artifacts["selected_samples.csv"]),
                len(phenotype),
                int(phenotype["event"].sum()),
            )
            return
        selected = pd.read_csv(args.selected, dtype="string")
        betas = build_betas(
            args.manifest,
            manifest,
            selected,
            expected_selected_cases=config.expected_selected_cases,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_beta_matrix(betas, args.output)
        logger.info("TCGA-SKCM: betas {} samples x {} CpG", *betas.shape)


if __name__ == "__main__":
    main()
