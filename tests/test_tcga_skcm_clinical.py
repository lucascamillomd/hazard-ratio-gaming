"""Collection-anchored clinical endpoint contract for TCGA-SKCM."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hrgaming.tcga_skcm.clinical import resolve_collection_endpoints

FIXTURE = Path(__file__).parent / "fixtures" / "tcga_skcm" / "clinical.json"


def _selected(*case_ids: str) -> pd.DataFrame:
    cases = case_ids or ("case-dead", "case-alive")
    return pd.DataFrame(
        {
            "case_id": list(cases),
            "sample_id": [case_id.replace("case-", "sample-") for case_id in cases],
        }
    )


def _clinical_valid() -> list[dict[str, Any]]:
    loaded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def _clinical(overrides: Mapping[str, Any]) -> list[dict[str, Any]]:
    record = copy.deepcopy(_clinical_valid()[0])
    demographic = record["demographic"]
    samples = record["samples"]
    assert isinstance(demographic, dict)
    assert isinstance(samples, list)
    selected_sample = next(sample for sample in samples if sample["sample_id"] == "sample-dead")
    for field, value in overrides.items():
        if field == "days_to_collection":
            selected_sample[field] = value
        elif field in {"diagnoses", "follow_ups"}:
            record[field] = value
        else:
            demographic[field] = value
    return [record]


def test_collection_origin_formulas_are_applied_to_the_selected_sample() -> None:
    """Diagnosis origin or the first case sample would yield different age and survival."""
    endpoints, exclusions = resolve_collection_endpoints(_selected(), _clinical_valid())

    dead = endpoints.set_index("case_id").loc["case-dead"]
    alive = endpoints.set_index("case_id").loc["case-alive"]
    assert dead.age_years == pytest.approx((18000 + 400) / 365.25)
    assert dead.time_days == 600
    assert dead.event == 1
    assert alive.age_years == pytest.approx((20000 + 500) / 365.25)
    assert alive.time_days == 400
    assert alive.event == 0
    assert endpoints.columns.tolist() == ["case_id", "sample_id", "age_years", "time_days", "event"]
    assert exclusions.empty


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        pytest.param({"days_to_collection": None}, "missing_collection_time", id="no_collection"),
        pytest.param(
            {
                "days_to_collection": None,
                "days_to_birth": None,
                "diagnoses": [
                    {
                        "age_at_diagnosis": 22000,
                        "days_to_last_follow_up": 3000,
                        "days_to_diagnosis": 10,
                    }
                ],
            },
            "missing_collection_time",
            id="diagnosis_fields_cannot_rescue_the_origin",
        ),
        pytest.param(
            {"days_to_death": 300, "days_to_collection": 400},
            "nonpositive_post_collection_time",
            id="death_before_collection",
        ),
        pytest.param(
            {"days_to_death": None}, "dead_without_valid_death_interval", id="dead_without_death"
        ),
        pytest.param({"days_to_birth": None}, "missing_birth_time", id="no_birth"),
        pytest.param(
            {"vital_status": "Alive", "days_to_death": 1000},
            "contradictory_vital_death_fields",
            id="alive_with_death",
        ),
        pytest.param(
            {"vital_status": "Not Reported"}, "unresolved_vital_status", id="unreported_vital"
        ),
        pytest.param(
            {"vital_status": "Alive", "days_to_death": None, "diagnoses": [], "follow_ups": []},
            "alive_without_valid_censor_interval",
            id="alive_without_follow_up",
        ),
    ],
)
def test_invalid_records_are_excluded_without_diagnosis_fallback(
    record: Mapping[str, object], reason: str
) -> None:
    """Each invalid origin or endpoint has one stable, explicit exclusion reason."""
    endpoints, exclusions = resolve_collection_endpoints(_selected("case-dead"), _clinical(record))

    assert endpoints.empty
    assert exclusions.exclusion_reason.tolist() == [reason]
    assert exclusions.exclusion_stage.tolist() == ["clinical_endpoint"]


def test_censoring_uses_latest_valid_follow_up_across_declared_sources() -> None:
    """Using only one follow-up collection would shorten valid observed survival."""
    clinical = _clinical(
        {
            "vital_status": "Alive",
            "days_to_death": None,
            "diagnoses": [
                {"days_to_last_follow_up": None},
                {"days_to_last_follow_up": 750},
                {"days_to_last_follow_up": "not-a-number"},
            ],
            "follow_ups": [{"days_to_follow_up": 900}, {"days_to_follow_up": 850}],
        }
    )

    endpoints, exclusions = resolve_collection_endpoints(_selected("case-dead"), clinical)

    assert endpoints.time_days.tolist() == [500]
    assert endpoints.event.tolist() == [0]
    assert exclusions.empty


def test_clinical_resolution_records_missing_case_and_sample_origins() -> None:
    """Absent case and exact-sample records remain visible in the exclusion ledger."""
    selected = pd.DataFrame(
        {
            "case_id": ["case-absent", "case-dead"],
            "sample_id": ["sample-absent", "sample-not-in-clinical"],
        }
    )

    endpoints, exclusions = resolve_collection_endpoints(selected, _clinical_valid())

    assert endpoints.empty
    assert exclusions[["case_id", "exclusion_reason"]].to_dict("records") == [
        {"case_id": "case-absent", "exclusion_reason": "missing_clinical_record"},
        {
            "case_id": "case-dead",
            "exclusion_reason": "missing_selected_sample_clinical_record",
        },
    ]


def test_clinical_resolution_fails_closed_on_ambiguous_case_records() -> None:
    """Duplicate selected or clinical case rows cannot be resolved arbitrarily."""
    selected = pd.concat([_selected("case-dead"), _selected("case-dead")], ignore_index=True)
    with pytest.raises(ValueError, match=r"selected.*case_id"):
        resolve_collection_endpoints(selected, _clinical_valid())

    duplicate_clinical = [*_clinical_valid(), copy.deepcopy(_clinical_valid()[0])]
    with pytest.raises(ValueError, match=r"clinical.*case_id"):
        resolve_collection_endpoints(_selected("case-dead"), duplicate_clinical)
