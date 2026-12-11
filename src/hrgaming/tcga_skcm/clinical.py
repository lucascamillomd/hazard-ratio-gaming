"""Collection-anchored age and survival resolution for selected TCGA-SKCM samples."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import cast

import pandas as pd

_ENDPOINT_COLUMNS = ("case_id", "sample_id", "age_years", "time_days", "event")
EXCLUSION_COLUMNS = (
    "case_id",
    "sample_id",
    "exclusion_stage",
    "exclusion_reason",
    "offending_source_fields",
)


def resolve_collection_endpoints(
    selected: pd.DataFrame, clinical: Sequence[Mapping[str, object]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve age and overall-survival follow-up from specimen collection.

    The selected GDC sample UUID identifies the collection day. Age is
    ``(-days_to_birth + days_to_collection) / 365.25``. Dead patients use
    death day minus collection day; living patients use the latest valid value
    across diagnosis last-follow-up and case follow-up records, minus collection
    day. Diagnosis age and diagnosis-origin survival are never fallbacks.

    Args:
        selected: Outcome-blind selected-sample table with unique, non-missing
            ``case_id`` and ``sample_id`` columns.
        clinical: Frozen expanded GDC case records. Each record has a case ID,
            demographic mapping, sample sequence, diagnosis sequence, and
            follow-up sequence. Missing or invalid values cause an explicit
            case-level exclusion rather than imputation.

    Returns:
        tuple[DataFrame, DataFrame]: Collection-anchored endpoints and a
        mutually exclusive clinical-exclusion ledger. Both have one row at most
        per selected case and deterministic ``case_id`` order. ``age_years`` is
        in years, ``time_days`` is strictly positive, and ``event`` is binary.

    Raises:
        ValueError: If required selected columns are absent, selected identifiers
            are missing or duplicated, or the clinical snapshot contains an
            absent, invalid, or duplicated case identifier.
    """
    _validate_selected(selected)
    clinical_by_case = _index_clinical_records(clinical)

    endpoint_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    ordered_selected = selected.loc[:, ["case_id", "sample_id"]].sort_values(
        ["case_id", "sample_id"], kind="stable"
    )
    for row in ordered_selected.itertuples(index=False):
        case_id = str(row.case_id)
        sample_id = str(row.sample_id)
        record = clinical_by_case.get(case_id)
        if record is None:
            exclusion_rows.append(
                _exclusion(case_id, sample_id, "missing_clinical_record", "case_id")
            )
            continue

        samples = record.get("samples")
        matching_samples = [
            sample for sample in _mapping_sequence(samples) if sample.get("sample_id") == sample_id
        ]
        if not matching_samples:
            exclusion_rows.append(
                _exclusion(
                    case_id,
                    sample_id,
                    "missing_selected_sample_clinical_record",
                    "samples.sample_id",
                )
            )
            continue
        if len(matching_samples) > 1:
            exclusion_rows.append(
                _exclusion(
                    case_id,
                    sample_id,
                    "ambiguous_selected_sample_clinical_record",
                    "samples.sample_id",
                )
            )
            continue

        collection_day = _finite_number(matching_samples[0].get("days_to_collection"))
        if collection_day is None:
            exclusion_rows.append(
                _exclusion(
                    case_id,
                    sample_id,
                    "missing_collection_time",
                    "samples.days_to_collection",
                )
            )
            continue

        demographic = record.get("demographic")
        if not isinstance(demographic, Mapping):
            exclusion_rows.append(
                _exclusion(
                    case_id,
                    sample_id,
                    "missing_demographic_record",
                    "demographic",
                )
            )
            continue
        birth_day = _finite_number(demographic.get("days_to_birth"))
        if birth_day is None:
            exclusion_rows.append(
                _exclusion(
                    case_id,
                    sample_id,
                    "missing_birth_time",
                    "demographic.days_to_birth",
                )
            )
            continue

        age_years = (-birth_day + collection_day) / 365.25
        if not math.isfinite(age_years) or age_years <= 0:
            exclusion_rows.append(
                _exclusion(
                    case_id,
                    sample_id,
                    "invalid_collection_age",
                    "demographic.days_to_birth|samples.days_to_collection",
                )
            )
            continue

        vital_status = demographic.get("vital_status")
        normalized_vital = vital_status.strip().casefold() if isinstance(vital_status, str) else ""
        death_day = _finite_number(demographic.get("days_to_death"))
        if normalized_vital == "dead":
            if death_day is None:
                exclusion_rows.append(
                    _exclusion(
                        case_id,
                        sample_id,
                        "dead_without_valid_death_interval",
                        "demographic.days_to_death",
                    )
                )
                continue
            time_days = death_day - collection_day
            event = 1
        elif normalized_vital == "alive":
            if death_day is not None:
                exclusion_rows.append(
                    _exclusion(
                        case_id,
                        sample_id,
                        "contradictory_vital_death_fields",
                        "demographic.vital_status|demographic.days_to_death",
                    )
                )
                continue
            follow_up_days = _follow_up_days(record)
            if not follow_up_days:
                exclusion_rows.append(
                    _exclusion(
                        case_id,
                        sample_id,
                        "alive_without_valid_censor_interval",
                        "diagnoses.days_to_last_follow_up|follow_ups.days_to_follow_up",
                    )
                )
                continue
            time_days = max(follow_up_days) - collection_day
            event = 0
        else:
            exclusion_rows.append(
                _exclusion(
                    case_id,
                    sample_id,
                    "unresolved_vital_status",
                    "demographic.vital_status",
                )
            )
            continue

        if time_days <= 0:
            exclusion_rows.append(
                _exclusion(
                    case_id,
                    sample_id,
                    "nonpositive_post_collection_time",
                    (
                        "demographic.days_to_death|samples.days_to_collection"
                        if event == 1
                        else "latest_valid_follow_up_day|samples.days_to_collection"
                    ),
                )
            )
            continue
        endpoint_rows.append(
            {
                "case_id": case_id,
                "sample_id": sample_id,
                "age_years": age_years,
                "time_days": time_days,
                "event": event,
            }
        )

    endpoints = pd.DataFrame(endpoint_rows, columns=pd.Index(_ENDPOINT_COLUMNS))
    exclusions = pd.DataFrame(exclusion_rows, columns=pd.Index(EXCLUSION_COLUMNS))
    return endpoints, exclusions


def _validate_selected(selected: pd.DataFrame) -> None:
    required = {"case_id", "sample_id"}
    missing = sorted(required - set(selected.columns))
    if missing:
        raise ValueError(f"selected table is missing required column(s): {missing}")
    for field in ("case_id", "sample_id"):
        values = selected[field]
        invalid = values.map(lambda value: not isinstance(value, str) or not value)
        if values.isna().any() or invalid.any():
            raise ValueError(f"selected {field} values must be non-empty strings")
        if values.duplicated().any():
            raise ValueError(f"selected {field} values must be unique")


def _index_clinical_records(
    clinical: Sequence[Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    indexed: dict[str, Mapping[str, object]] = {}
    for record in clinical:
        case_id = record.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("clinical case_id values must be non-empty strings")
        if case_id in indexed:
            raise ValueError(f"clinical case_id values must be unique; duplicate {case_id}")
        indexed[case_id] = record
    return indexed


def _mapping_sequence(value: object) -> list[Mapping[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [cast(Mapping[str, object], item) for item in value if isinstance(item, Mapping)]


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _follow_up_days(record: Mapping[str, object]) -> list[float]:
    candidates: list[float] = []
    for diagnosis in _mapping_sequence(record.get("diagnoses")):
        value = _finite_number(diagnosis.get("days_to_last_follow_up"))
        if value is not None:
            candidates.append(value)
    for follow_up in _mapping_sequence(record.get("follow_ups")):
        value = _finite_number(follow_up.get("days_to_follow_up"))
        if value is not None:
            candidates.append(value)
    return candidates


def _exclusion(
    case_id: str, sample_id: str, reason: str, offending_source_fields: str
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "sample_id": sample_id,
        "exclusion_stage": "clinical_endpoint",
        "exclusion_reason": reason,
        "offending_source_fields": offending_source_fields,
    }
