"""Validated cohort-ledger construction, serialization, and provenance payloads."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from hrgaming.tcga_skcm.clinical import EXCLUSION_COLUMNS, resolve_collection_endpoints
from hrgaming.tcga_skcm.contracts import GdcFileRecord, TcgaManifest
from hrgaming.tcga_skcm.selection import SELECTED_COLUMNS, select_paired_tumours

# The five cohort ledgers, in publication order (also the Snakemake rule outputs).
COHORT_FILES = (
    "selected_samples.csv",
    "phenotype.csv",
    "clinical_exclusions.csv",
    "missingness.csv",
    "attrition.csv",
)

_PHENOTYPE_COLUMNS = (
    "case_id",
    "sample_id",
    "age_years",
    "time_days",
    "event",
    "sex_at_birth",
)

_MISSINGNESS_COLUMNS = (
    "field",
    "denominator",
    "missing_count",
    "missing_fraction",
    "modality",
)

_ATTRITION_COLUMNS = (
    "step",
    "input_count",
    "excluded_count",
    "retained_count",
    "reason",
)


def _normalize_selection_rank(series: pd.Series, column: str) -> pd.Series:
    """Validate a lossless positive signed-integer rank before normalizing to int64."""
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_integer_dtype(series.dtype):
        raise ValueError(f"selected ledger {column} must use a genuine integer dtype")
    limit = np.iinfo(np.int64)
    normalized: list[int] = []
    for value in series.array:
        if (
            pd.isna(value)
            or isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
        ):
            raise ValueError(f"selected ledger {column} contains a non-integral rank")
        integer = int(value)
        if integer < 1 or integer > limit.max:
            raise ValueError(f"selected ledger {column} rank is outside the positive int64 domain")
        normalized.append(integer)
    return pd.Series(normalized, index=series.index, name=series.name, dtype="int64")


def build_cohort_artifacts(
    manifest: TcgaManifest,
    clinical: Sequence[Mapping[str, object]],
    *,
    sample_type_precedence: Sequence[str],
    expected_selected_cases: int,
) -> dict[str, pd.DataFrame]:
    """Build the five outcome-blind selection and clinical-ledger artifacts.

    Missingness is measured over the entire selected base before clinical
    exclusions. Exactly one selected sample per case is required before outcome
    resolution, and that selected count must equal the approved locked value.
    """
    selected = select_paired_tumours(manifest.files, sample_type_precedence)
    if len(selected) != expected_selected_cases:
        raise ValueError(
            "expected exactly "
            f"{expected_selected_cases} selected tumour cases before outcomes, "
            f"found {len(selected)}"
        )
    _require_unique(selected, "selected samples", ("case_id", "sample_id"))
    missingness = _clinical_missingness(selected, clinical, manifest.clinical_fields)
    endpoints, exclusions = resolve_collection_endpoints(selected, clinical)
    _require_unique(endpoints, "phenotype", ("case_id", "sample_id"))
    _require_unique(exclusions, "clinical exclusions", ("case_id", "sample_id"))
    if len(endpoints) + len(exclusions) != len(selected):
        raise ValueError("clinical endpoint and exclusion grains do not reconcile to selection")

    phenotype = endpoints.copy()
    phenotype["sex_at_birth"] = _endpoint_sex(endpoints, clinical)
    phenotype = phenotype.loc[:, list(_PHENOTYPE_COLUMNS)]
    attrition = _attrition(manifest.files, selected, exclusions, endpoints, sample_type_precedence)
    artifacts = {
        "selected_samples.csv": selected,
        "phenotype.csv": phenotype,
        "clinical_exclusions.csv": exclusions,
        "missingness.csv": missingness,
        "attrition.csv": attrition,
    }
    validate_cohort_artifacts(
        artifacts,
        expected_selected=expected_selected_cases,
        clinical_fields=manifest.clinical_fields,
        manifest_records=manifest.files,
        sample_type_precedence=sample_type_precedence,
    )
    return artifacts


def validate_cohort_artifacts(
    artifacts: Mapping[str, pd.DataFrame],
    *,
    expected_selected: int,
    clinical_fields: Sequence[str],
    manifest_records: Sequence[GdcFileRecord],
    sample_type_precedence: Sequence[str],
) -> None:
    """Require exact cohort schemas, missingness inventory, and attrition reconciliation."""
    if tuple(artifacts) != COHORT_FILES:
        raise ValueError(f"cohort artifact names/order must equal {COHORT_FILES}")
    selected = artifacts["selected_samples.csv"]
    phenotype = artifacts["phenotype.csv"]
    exclusions = artifacts["clinical_exclusions.csv"]
    missingness = artifacts["missingness.csv"]
    attrition = artifacts["attrition.csv"]
    selected_columns = list(SELECTED_COLUMNS)
    if selected.columns.tolist() != selected_columns or len(selected) != expected_selected:
        raise ValueError("selected-sample ledger exact schema/count drift")
    expected_selection = select_paired_tumours(manifest_records, sample_type_precedence)
    observed_selection = selected.copy()
    string_columns = [
        column
        for column in selected_columns
        if column not in {"sample_type_precedence_rank", "case_tie_break_rank"}
    ]
    for frame in (expected_selection, observed_selection):
        for column in string_columns:
            frame[column] = frame[column].astype("string")
        for column in ("sample_type_precedence_rank", "case_tie_break_rank"):
            frame[column] = _normalize_selection_rank(frame[column], column)
    try:
        pd.testing.assert_frame_equal(
            observed_selection.reset_index(drop=True),
            expected_selection.reset_index(drop=True),
            check_dtype=True,
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError("selected ledger differs from frozen manifest recomputation") from error
    if phenotype.columns.tolist() != list(_PHENOTYPE_COLUMNS):
        raise ValueError("TCGA phenotype exact collection-endpoint schema drift")
    if exclusions.columns.tolist() != list(EXCLUSION_COLUMNS):
        raise ValueError("TCGA clinical exclusion exact schema drift")
    for frame, label in (
        (selected, "selected"),
        (phenotype, "phenotype"),
        (exclusions, "exclusions"),
    ):
        if (
            frame[["case_id", "sample_id"]].isna().any().any()
            or frame["case_id"].duplicated().any()
            or frame["sample_id"].duplicated().any()
        ):
            raise ValueError(f"TCGA {label} identifiers must be unique and nonmissing")
    selected_pairs = set(selected[["case_id", "sample_id"]].itertuples(index=False, name=None))
    phenotype_pairs = set(phenotype[["case_id", "sample_id"]].itertuples(index=False, name=None))
    exclusion_pairs = set(exclusions[["case_id", "sample_id"]].itertuples(index=False, name=None))
    if phenotype_pairs & exclusion_pairs or phenotype_pairs | exclusion_pairs != selected_pairs:
        raise ValueError("TCGA phenotype/exclusion ledgers do not partition selection")
    if missingness.columns.tolist() != list(_MISSINGNESS_COLUMNS) or missingness["field"].astype(
        str
    ).tolist() != list(clinical_fields):
        raise ValueError("TCGA pre-exclusion missingness exact field inventory drift")
    if missingness["field"].duplicated().any() or missingness["modality"].tolist() != [
        "clinical"
    ] * len(clinical_fields):
        raise ValueError("TCGA pre-exclusion missingness field/modality drift")
    denominators = pd.to_numeric(missingness["denominator"], errors="coerce")
    missing = pd.to_numeric(missingness["missing_count"], errors="coerce")
    fractions = pd.to_numeric(missingness["missing_fraction"], errors="coerce")
    if (
        not denominators.eq(expected_selected).all()
        or missing.isna().any()
        or ((missing < 0) | (missing > expected_selected)).any()
        or not np.allclose(fractions, missing / expected_selected, rtol=0, atol=1e-12)
    ):
        raise ValueError("TCGA pre-exclusion missingness arithmetic drift")
    steps = [
        "exact_rna_dnam_sample_match",
        "tumour_sample_type",
        "one_sample_per_case",
        "valid_collection_endpoint",
    ]
    if (
        attrition.columns.tolist() != list(_ATTRITION_COLUMNS)
        or attrition["step"].tolist() != steps
    ):
        raise ValueError("TCGA attrition exact schema/order drift")
    counts = attrition[["input_count", "excluded_count", "retained_count"]]
    if (
        counts.isna().any().any()
        or (counts < 0).any().any()
        or not np.equal(counts.to_numpy(), np.floor(counts.to_numpy())).all()
        or not (attrition["input_count"] - attrition["excluded_count"]).equals(
            attrition["retained_count"]
        )
    ):
        raise ValueError("TCGA attrition integer arithmetic drift")
    if attrition["retained_count"].iloc[:-1].tolist() != attrition["input_count"].iloc[1:].tolist():
        raise ValueError("TCGA attrition retained/input chain drift")
    final = attrition.iloc[-1]
    if (
        int(final["input_count"]) != expected_selected
        or int(final["excluded_count"]) != len(exclusions)
        or int(final["retained_count"]) != len(phenotype)
    ):
        raise ValueError("TCGA final clinical attrition reconciliation drift")
    expected_attrition = _attrition(
        manifest_records,
        selected,
        exclusions,
        phenotype,
        sample_type_precedence,
    )
    try:
        pd.testing.assert_frame_equal(
            attrition.reset_index(drop=True),
            expected_attrition.reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError("TCGA attrition differs from frozen manifest recomputation") from error


def serialize_cohort_artifacts(
    artifacts: Mapping[str, pd.DataFrame], output_dir: Path
) -> dict[Path, bytes]:
    """Validate the exact five-file inventory and serialize deterministic CSV bytes."""
    if tuple(artifacts) != COHORT_FILES:
        raise ValueError(f"cohort artifact names/order must equal {COHORT_FILES}")
    return {
        Path(output_dir) / name: frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
        for name, frame in artifacts.items()
    }


def _require_unique(frame: pd.DataFrame, name: str, columns: Sequence[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required identifier columns: {missing}")
    for column in columns:
        if frame[column].isna().any() or frame[column].duplicated().any():
            raise ValueError(f"{name} must have one row per unique {column}")


def _clinical_missingness(
    selected: pd.DataFrame,
    clinical: Sequence[Mapping[str, object]],
    fields: Sequence[str],
) -> pd.DataFrame:
    by_case = {
        record.get("case_id"): record
        for record in clinical
        if isinstance(record.get("case_id"), str)
    }
    rows: list[dict[str, object]] = []
    denominator = len(selected)
    for field in fields:
        missing_count = 0
        for selected_row in selected.loc[:, ["case_id", "sample_id"]].itertuples(index=False):
            record = by_case.get(selected_row.case_id)
            if record is None or _clinical_value_missing(
                record, field, str(selected_row.sample_id)
            ):
                missing_count += 1
        rows.append(
            {
                "field": field,
                "denominator": denominator,
                "missing_count": missing_count,
                "missing_fraction": missing_count / denominator if denominator else 0.0,
                "modality": "clinical",
            }
        )
    return pd.DataFrame(
        rows,
        columns=pd.Index(_MISSINGNESS_COLUMNS),
    )


def _clinical_value_missing(
    record: Mapping[str, object], field: str, selected_sample_id: str
) -> bool:
    components = field.split(".")
    if len(components) == 1:
        return not _valid_clinical_value(field, record.get(field))
    root, leaf = components
    container = record.get(root)
    if isinstance(container, Mapping):
        return not _valid_clinical_value(field, container.get(leaf))
    if isinstance(container, Sequence) and not isinstance(container, (str, bytes)):
        mappings = [item for item in container if isinstance(item, Mapping)]
        if root == "samples":
            mappings = [item for item in mappings if item.get("sample_id") == selected_sample_id]
        return not mappings or all(
            not _valid_clinical_value(field, item.get(leaf)) for item in mappings
        )
    return True


def _valid_clinical_value(field: str, value: object) -> bool:
    """Apply endpoint-aligned numeric and category validity before exclusion."""
    numeric_fields = {
        "demographic.days_to_birth",
        "demographic.days_to_death",
        "samples.days_to_collection",
        "diagnoses.days_to_last_follow_up",
        "follow_ups.days_to_follow_up",
    }
    if field in numeric_fields:
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        )
    if field == "demographic.vital_status":
        return isinstance(value, str) and value.strip().casefold() in {"alive", "dead"}
    if field == "demographic.sex_at_birth":
        return isinstance(value, str) and value.strip().casefold() in {"female", "male"}
    if not isinstance(value, str) or not value.strip():
        return False
    return value.strip().casefold() not in {"unknown", "not reported", "not available"}


def _endpoint_sex(endpoints: pd.DataFrame, clinical: Sequence[Mapping[str, object]]) -> pd.Series:
    by_case: dict[str, object] = {}
    for record in clinical:
        case_id = record.get("case_id")
        demographic = record.get("demographic")
        if isinstance(case_id, str) and isinstance(demographic, Mapping):
            by_case[case_id] = demographic.get("sex_at_birth")
    return endpoints["case_id"].map(by_case).astype("string")


def _attrition(
    records: Sequence[GdcFileRecord],
    selected: pd.DataFrame,
    exclusions: pd.DataFrame,
    endpoints: pd.DataFrame,
    precedence: Sequence[str],
) -> pd.DataFrame:
    rna_samples = {
        record.sample_id
        for record in records
        if record.data_type == "Gene Expression Quantification"
    }
    dnam_samples = {
        record.sample_id for record in records if record.data_type == "Methylation Beta Value"
    }
    paired = rna_samples & dnam_samples
    by_sample = {record.sample_id: record for record in records}
    tumour_pairs = {sample for sample in paired if by_sample[sample].sample_type in precedence}
    rows = [
        {
            "step": "exact_rna_dnam_sample_match",
            "input_count": len(rna_samples),
            "excluded_count": len(rna_samples - paired),
            "retained_count": len(paired),
            "reason": "missing_exact_dnam_sample_uuid_match",
        },
        {
            "step": "tumour_sample_type",
            "input_count": len(paired),
            "excluded_count": len(paired - tumour_pairs),
            "retained_count": len(tumour_pairs),
            "reason": "non_tumour_sample_type",
        },
        {
            "step": "one_sample_per_case",
            "input_count": len(tumour_pairs),
            "excluded_count": len(tumour_pairs) - len(selected),
            "retained_count": len(selected),
            "reason": "lower_precedence_or_sample_uuid_tie_break",
        },
        {
            "step": "valid_collection_endpoint",
            "input_count": len(selected),
            "excluded_count": len(exclusions),
            "retained_count": len(endpoints),
            "reason": "see_clinical_exclusions",
        },
    ]
    return pd.DataFrame(
        rows,
        columns=pd.Index(_ATTRITION_COLUMNS),
    )


__all__ = [
    "COHORT_FILES",
    "build_cohort_artifacts",
    "serialize_cohort_artifacts",
    "validate_cohort_artifacts",
]
