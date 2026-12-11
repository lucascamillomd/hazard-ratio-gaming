"""Outcome-blind normal-sample selection from frozen GDC file relationships."""

from dataclasses import asdict

import pandas as pd

from hrgaming.tcga_normal.contracts import TcgaNormalManifest


def validate_case_identity(frame: pd.DataFrame) -> None:
    """Reject cases shared by projects or barcodes shared by distinct cases."""
    if frame[["case_id", "barcode", "project_id"]].isna().any(axis=None):
        raise ValueError("case identity must be nonmissing")
    for key, value in [("case_id", "project_id"), ("case_id", "barcode"), ("barcode", "case_id")]:
        if frame.groupby(key)[value].nunique().gt(1).any():
            raise ValueError(f"{key} maps to more than one {value}")


def select_one_normal_per_case(manifest: TcgaNormalManifest) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop ambiguous samples, then keep the first sample UUID within each case.

    The audit contains one row per discarded sample and its rule code. Its
    rna_file_count records ambiguity without counting each file as a new sample.
    """
    rows = pd.DataFrame([asdict(record) for record in manifest.records]).rename(
        columns={"submitter_id": "barcode"}
    )
    validate_case_identity(rows)
    counts = rows.groupby("sample_id")["file_id"].nunique()
    rows = rows.assign(rna_file_count=rows.sample_id.map(counts))
    candidates = rows.sort_values(["case_id", "sample_id", "file_id"]).drop_duplicates("sample_id")
    ambiguous = candidates.rna_file_count.gt(1)
    remaining = candidates.loc[~ambiguous]
    duplicates = remaining.duplicated("case_id", keep="first")
    audit = (
        pd.concat(
            [
                candidates.loc[ambiguous].assign(rule_code="ambiguous_rna_files"),
                remaining.loc[duplicates].assign(rule_code="duplicate_normal_sample"),
            ]
        )
        .sort_values(["case_id", "sample_id"])
        .reset_index(drop=True)
    )
    selected = remaining.loc[~duplicates].drop(columns="rna_file_count").reset_index(drop=True)
    return selected, audit
