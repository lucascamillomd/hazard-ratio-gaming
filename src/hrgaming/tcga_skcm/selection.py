"""Outcome-blind paired-sample selection and the exact TCGA-SKCM scoring subset."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hrgaming.tcga_skcm.contracts import GdcFileRecord

_RNA_DATA_TYPE = "Gene Expression Quantification"
_DNAM_DATA_TYPE = "Methylation Beta Value"
SELECTED_COLUMNS = (
    "case_id",
    "sample_id",
    "sample_type",
    "sample_type_precedence_rank",
    "case_tie_break_rank",
    "rna_file_id",
    "rna_analyte_id",
    "rna_aliquot_id",
    "dnam_file_id",
    "dnam_analyte_id",
    "dnam_aliquot_id",
)


def select_paired_tumours(
    records: Sequence[GdcFileRecord], precedence: Sequence[str]
) -> pd.DataFrame:
    """Select one exact RNA-DNAm tumour-sample pair per TCGA case.

    Selection uses only immutable biospecimen metadata. Exact GDC sample UUIDs
    define pairs; sample-type precedence and then lexical sample UUID define the
    selected pair for cases with multiple paired tumours. RNA and DNAm may have
    distinct analyte and aliquot UUIDs because the pairing unit is the sample.

    Args:
        records: One row per frozen GDC molecular file. Each sample may have at
            most one file for each required modality.
        precedence: Ordered tumour sample-type labels, most preferred first.
            Labels absent from this sequence are excluded as non-tumour tissue.

    Returns:
        DataFrame: One row per selected case, sorted by ``case_id``. Columns
        contain the exact sample, sample-selection ranks, and modality-specific
        file, analyte, and aliquot identifiers. No clinical outcome or score is
        read or returned.

    Raises:
        ValueError: If precedence is empty or duplicated, a sample has multiple
            files for one modality, an unsupported data type is present, or an
            exact cross-modality pair disagrees on case or sample type.
    """
    ordered_types = tuple(precedence)
    if (
        not ordered_types
        or any(not isinstance(label, str) or not label for label in ordered_types)
        or len(set(ordered_types)) != len(ordered_types)
    ):
        raise ValueError("precedence must contain unique non-empty sample-type labels")

    by_sample: dict[str, dict[str, GdcFileRecord]] = {}
    for record in records:
        if record.data_type == _RNA_DATA_TYPE:
            modality = "RNA"
        elif record.data_type == _DNAM_DATA_TYPE:
            modality = "DNAm"
        else:
            raise ValueError(f"unsupported GDC data type: {record.data_type!r}")
        modalities = by_sample.setdefault(record.sample_id, {})
        if modality in modalities:
            raise ValueError(f"multiple {modality} files found for sample {record.sample_id}")
        modalities[modality] = record

    precedence_rank = {sample_type: rank for rank, sample_type in enumerate(ordered_types)}
    candidates: list[dict[str, object]] = []
    for sample_id, modalities in by_sample.items():
        if set(modalities) != {"RNA", "DNAm"}:
            continue
        rna = modalities["RNA"]
        dnam = modalities["DNAm"]
        if rna.case_id != dnam.case_id or rna.sample_type != dnam.sample_type:
            raise ValueError(f"cross-modality relationship drift for sample {sample_id}")
        if rna.sample_type not in precedence_rank:
            continue
        candidates.append(
            {
                "case_id": rna.case_id,
                "sample_id": sample_id,
                "sample_type": rna.sample_type,
                "sample_type_precedence_rank": precedence_rank[rna.sample_type] + 1,
                "rna_file_id": rna.file_id,
                "rna_analyte_id": rna.analyte_id,
                "rna_aliquot_id": rna.aliquot_id,
                "dnam_file_id": dnam.file_id,
                "dnam_analyte_id": dnam.analyte_id,
                "dnam_aliquot_id": dnam.aliquot_id,
            }
        )

    if not candidates:
        return pd.DataFrame(columns=pd.Index(SELECTED_COLUMNS))

    candidate_frame = pd.DataFrame(candidates).sort_values(
        ["case_id", "sample_type_precedence_rank", "sample_id"], kind="stable"
    )
    candidate_frame["case_tie_break_rank"] = (
        candidate_frame.groupby("case_id", sort=False).cumcount() + 1
    )
    selected = candidate_frame.loc[candidate_frame["case_tie_break_rank"].eq(1)]
    return selected.loc[:, SELECTED_COLUMNS].reset_index(drop=True)


@dataclass(frozen=True)
class ScoringCohort:
    """Exact collection-origin scoring subset in selected-ledger order.

    Attributes:
        selected: Rows from the immutable assay ledger for scoreable patients.
        phenotype: Complete collection-origin survival rows aligned to ``selected``.
        sample_ids: Ordered sample UUIDs shared by every score table and frame.
        case_ids: Ordered case UUIDs corresponding one-to-one to ``sample_ids``.
    """

    selected: pd.DataFrame
    phenotype: pd.DataFrame
    sample_ids: tuple[str, ...]
    case_ids: tuple[str, ...]


def resolve_scoring_cohort(
    selected: pd.DataFrame,
    phenotype: pd.DataFrame,
    *,
    expected_selected_cases: int,
    expected_scoring_cases: int,
    expected_events: int,
) -> ScoringCohort:
    """Resolve the exact clinically eligible subset without fallback or imputation.

    The immutable paired-assay ledger remains the 469-case provenance base. The scoring cohort is
    its exact intersection with the collection-origin phenotype, in ledger order. A missing clinical
    value is a contract failure, and the function never falls back to complete-case filtering.

    Args:
        selected: One row per outcome-blind paired tumour case, including unique ``case_id`` and
            ``sample_id`` columns in canonical assay order.
        phenotype: One row per eligible case with exact collection age, collection-origin survival,
            binary event, and sex at birth.
        expected_selected_cases: Required assay-ledger cardinality.
        expected_scoring_cases: Required clinically eligible cardinality.
        expected_events: Required event count in the scoring cohort.

    Returns:
        ScoringCohort: Filtered ledger and phenotype in identical canonical order.

    Raises:
        ValueError: If schemas, identifiers, membership, cardinalities, clinical domains, event
            count, or case/sample relationships drift.
    """
    if not isinstance(selected, pd.DataFrame) or not isinstance(phenotype, pd.DataFrame):
        raise ValueError("TCGA scoring cohort inputs must be DataFrames")
    required_selected = {"case_id", "sample_id"}
    required_phenotype = {
        "case_id",
        "sample_id",
        "age_years",
        "time_days",
        "event",
        "sex_at_birth",
    }
    missing_selected = sorted(required_selected - set(selected.columns))
    missing_phenotype = sorted(required_phenotype - set(phenotype.columns))
    if missing_selected:
        raise ValueError(f"TCGA selected ledger is missing required columns: {missing_selected}")
    if missing_phenotype:
        if "age_years" in missing_phenotype:
            raise ValueError("TCGA scoring phenotype requires exact collection age in age_years")
        raise ValueError(f"TCGA scoring phenotype is missing required columns: {missing_phenotype}")
    forbidden = {"age_at_diagnosis", "days_to_death", "days_to_last_follow_up"}
    if forbidden.intersection(phenotype.columns):
        raise ValueError("TCGA scoring phenotype must not expose diagnosis-origin fallback fields")
    if len(selected) != expected_selected_cases:
        raise ValueError(
            f"TCGA assay ledger requires exactly {expected_selected_cases} selected cases"
        )
    if len(phenotype) != expected_scoring_cases:
        raise ValueError(
            f"TCGA scoring phenotype requires exactly {expected_scoring_cases} eligible cases"
        )

    ledger = selected.copy()
    clinical = phenotype.copy()
    for table, label in ((ledger, "selected ledger"), (clinical, "scoring phenotype")):
        for column in ("case_id", "sample_id"):
            values = table[column].astype("string")
            if values.isna().any() or values.duplicated().any() or (values.str.strip() == "").any():
                raise ValueError(f"TCGA {label} {column} values must be nonmissing and unique")
            table[column] = values.astype(str)

    ledger_ids = ledger["sample_id"].tolist()
    clinical_ids = clinical["sample_id"].tolist()
    if not set(clinical_ids).issubset(ledger_ids):
        raise ValueError("TCGA scoring phenotype sample set mismatch with selected ledger")
    ledger_cases = ledger.set_index("sample_id")["case_id"]
    clinical_cases = clinical.set_index("sample_id")["case_id"]
    if not clinical_cases.equals(ledger_cases.loc[clinical_cases.index]):
        raise ValueError("TCGA scoring phenotype case/sample relationship drift")

    scoring_ids = tuple(sample_id for sample_id in ledger_ids if sample_id in set(clinical_ids))
    if len(scoring_ids) != expected_scoring_cases:
        raise ValueError("TCGA scoring cohort membership does not reconcile to phenotype")
    filtered_ledger = (
        ledger.set_index("sample_id", drop=False).loc[list(scoring_ids)].reset_index(drop=True)
    )
    aligned = (
        clinical.set_index("sample_id", drop=False).loc[list(scoring_ids)].reset_index(drop=True)
    )

    age = pd.to_numeric(aligned["age_years"], errors="coerce").astype(float)
    time = pd.to_numeric(aligned["time_days"], errors="coerce").astype(float)
    event = pd.to_numeric(aligned["event"], errors="coerce").astype(float)
    if not np.isfinite(age).all() or (age <= 0).any():
        raise ValueError("TCGA scoring collection age must be finite and strictly positive")
    if not np.isfinite(time).all() or (time <= 0).any():
        raise ValueError("TCGA scoring post-collection time must be finite and strictly positive")
    if not np.isfinite(event).all() or not event.isin([0.0, 1.0]).all():
        raise ValueError("TCGA scoring event must be exactly binary 0/1")
    if int(event.sum()) != expected_events:
        raise ValueError(f"TCGA scoring event count must equal {expected_events}")
    sex = aligned["sex_at_birth"].astype("string").str.strip().str.lower()
    if sex.isna().any() or not sex.isin(["female", "male"]).all():
        raise ValueError("TCGA scoring sex_at_birth must be complete Female or Male")
    aligned["age_years"] = age
    aligned["time_days"] = time
    aligned["event"] = event.astype("int64")
    aligned["sex_at_birth"] = sex.astype(str)
    return ScoringCohort(
        selected=filtered_ledger,
        phenotype=aligned,
        sample_ids=scoring_ids,
        case_ids=tuple(filtered_ledger["case_id"]),
    )
