"""Immutable configuration and provenance records for TCGA-SKCM."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

DataType = Literal["Gene Expression Quantification", "Methylation Beta Value"]

_LOCKED_SAMPLE_TYPE_PRECEDENCE = (
    "Primary Tumor",
    "Metastatic",
    "Additional Metastatic",
)
_LOCKED_AGE_YEARS_FORMULA = "(-days_to_birth + days_to_collection) / 365.25"
_LOCKED_DEATH_TIME_DAYS_FORMULA = "days_to_death - days_to_collection"
_LOCKED_CENSOR_TIME_DAYS_FORMULA = "latest_valid_follow_up_day - days_to_collection"
_LOCKED_EXPECTED_SELECTED_CASES = 469
_LOCKED_EXPECTED_SCORING_CASES = 273
_LOCKED_EXPECTED_SCORING_EVENTS = 66


@dataclass(frozen=True)
class GdcFileRecord:
    """One immutable GDC file-to-biospecimen relationship.

    Attributes:
        file_id: GDC file UUID.
        file_name: Filename returned by the GDC files endpoint.
        data_type: GDC molecular data type.
        workflow_type: GDC analysis workflow identity.
        platform: Assay platform, or ``None`` for STAR Counts.
        size_bytes: Expected downloaded file size in bytes; strictly positive.
        md5: Lowercase hexadecimal GDC MD5 checksum.
        case_id: GDC case UUID.
        sample_id: GDC biospecimen sample UUID shared across modalities.
        sample_type: GDC sample-type label used by outcome-blind selection.
        analyte_id: Modality-specific GDC analyte UUID.
        aliquot_id: Modality-specific GDC aliquot UUID.
    """

    file_id: str
    file_name: str
    data_type: DataType
    workflow_type: str
    platform: str | None
    size_bytes: int
    md5: str
    case_id: str
    sample_id: str
    sample_type: str
    analyte_id: str
    aliquot_id: str


@dataclass(frozen=True)
class TcgaManifest:
    """Frozen open-GDC snapshot used to acquire the paired cohort.

    The file records have one row per GDC query result. Every RNA record must
    have exactly one DNAm match on ``sample_id`` and agree on case and sample
    type; DNAm-only query records may remain for the later inner match. Filter
    mappings are recursively immutable after loading.
    """

    project_id: Literal["TCGA-SKCM"]
    gdc_api_base: str
    files_endpoint_version: str
    cases_endpoint_version: str
    retrieval_date: date
    gencode_version: Literal["v36"]
    rna_filter: Mapping[str, object]
    dnam_filter: Mapping[str, object]
    clinical_fields: tuple[str, ...]
    files: tuple[GdcFileRecord, ...]


@dataclass(frozen=True)
class TcgaAnalysisConfig:
    """Validated result-affecting settings for the TCGA-SKCM extension.

    Every field is required in ``config/analysis/tcga_skcm.yaml``. There are no Python defaults, so
    omitting a formula, aggregation, or expected cardinality is a configuration error.
    ``config/analysis/pyaging.yaml`` owns the clock inventory, and ``config/analysis/scope.yaml``
    owns the publication scope counts.
    """

    sample_type_precedence: tuple[str, ...]
    age_years_formula: str
    death_time_days_formula: str
    censor_time_days_formula: str
    ensembl_duplicate_aggregation: Literal["sum"]
    expected_selected_cases: int
    expected_scoring_cases: int
    expected_scoring_events: int

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> TcgaAnalysisConfig:
        """Validate and freeze one parsed ``tcga_skcm`` YAML section.

        Args:
            mapping: Parsed section containing every dataclass field exactly.

        Returns:
            TcgaAnalysisConfig: Immutable validated settings.

        Raises:
            ValueError: If a field has the wrong type, an invalid value, or inconsistent
                cardinalities.
        """
        precedence = _string_tuple(mapping["sample_type_precedence"], "sample_type_precedence")
        if precedence != _LOCKED_SAMPLE_TYPE_PRECEDENCE:
            raise ValueError(
                "sample_type_precedence must exactly match the approved ordered precedence"
            )

        formulas = {
            name: _required_string(mapping[name], name)
            for name in (
                "age_years_formula",
                "death_time_days_formula",
                "censor_time_days_formula",
            )
        }
        locked_formulas = {
            "age_years_formula": _LOCKED_AGE_YEARS_FORMULA,
            "death_time_days_formula": _LOCKED_DEATH_TIME_DAYS_FORMULA,
            "censor_time_days_formula": _LOCKED_CENSOR_TIME_DAYS_FORMULA,
        }
        for name, expected in locked_formulas.items():
            if formulas[name] != expected:
                raise ValueError(f"{name} must exactly match the approved formula")

        ensembl_aggregation = mapping["ensembl_duplicate_aggregation"]
        if ensembl_aggregation != "sum":
            raise ValueError("ensembl_duplicate_aggregation must be 'sum'")

        selected_cases = _positive_int(
            mapping["expected_selected_cases"], "expected_selected_cases"
        )
        scoring_cases = _positive_int(mapping["expected_scoring_cases"], "expected_scoring_cases")
        scoring_events = _positive_int(
            mapping["expected_scoring_events"], "expected_scoring_events"
        )
        locked_cardinalities = {
            "expected_selected_cases": (selected_cases, _LOCKED_EXPECTED_SELECTED_CASES),
            "expected_scoring_cases": (scoring_cases, _LOCKED_EXPECTED_SCORING_CASES),
            "expected_scoring_events": (scoring_events, _LOCKED_EXPECTED_SCORING_EVENTS),
        }
        for name, (actual, expected) in locked_cardinalities.items():
            if actual != expected:
                raise ValueError(f"{name} must equal the approved value {expected}")

        return cls(
            sample_type_precedence=precedence,
            age_years_formula=formulas["age_years_formula"],
            death_time_days_formula=formulas["death_time_days_formula"],
            censor_time_days_formula=formulas["censor_time_days_formula"],
            ensembl_duplicate_aggregation="sum",
            expected_selected_cases=selected_cases,
            expected_scoring_cases=scoring_cases,
            expected_scoring_events=scoring_events,
        )


def _required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    if any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{field} must contain non-empty strings")
    return tuple(item for item in value if isinstance(item, str))


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value
