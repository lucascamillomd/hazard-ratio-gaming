"""TCGA-SKCM acquisition contracts and cohort-ledger construction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from _data_scoring_support import GdcSession

from hrgaming.acquisition import (
    MANIFEST_NAME,
    AcquisitionDriftError,
    read_manifest,
)
from hrgaming.tcga_skcm.acquisition import (
    ClinicalSnapshotContract,
    acquire_tcga_skcm,
    clinical_snapshot_url,
    gdc_file_url,
)
from hrgaming.tcga_skcm.manifest import load_tcga_manifest
from hrgaming.tcga_skcm.outputs import build_cohort_artifacts

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_MANIFEST = ROOT / "tests" / "fixtures" / "tcga_skcm" / "manifest.json"
FIXTURE_CLINICAL = ROOT / "tests" / "fixtures" / "tcga_skcm" / "clinical.json"
PRECEDENCE = ("Primary Tumor", "Metastatic", "Additional Metastatic")


def _contract(manifest, payload: bytes, *, fields: str | None = None, cases: int = 2):
    return ClinicalSnapshotContract(
        endpoint="/cases",
        endpoint_version="1",
        filter={
            "op": "and",
            "content": [
                {
                    "op": "in",
                    "content": {"field": "project.project_id", "value": ["TCGA-SKCM"]},
                }
            ],
        },
        fields=",".join(manifest.clinical_fields) if fields is None else fields,
        expand="demographic,samples,diagnoses,follow_ups",
        size=1000,
        expected_cases=cases,
        response_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _clinical_payload(hits: list, total: int | None = None) -> bytes:
    """Return a GDC cases response holding ``hits`` with its pagination total."""
    pagination = {"total": len(hits) if total is None else total}
    return json.dumps({"data": {"hits": hits, "pagination": pagination}}, sort_keys=True).encode()


def _fixture_hits() -> list:
    return json.loads(FIXTURE_CLINICAL.read_text(encoding="utf-8"))


def _one_file_snapshot(body: bytes):
    """Return a one-assay-file frozen manifest, its clinical contract, and both bodies by URL."""
    fixture = load_tcga_manifest(FIXTURE_MANIFEST)
    record = replace(fixture.files[0], size_bytes=len(body), md5=hashlib.md5(body).hexdigest())
    manifest = replace(fixture, files=(record,))
    clinical = _clinical_payload(_fixture_hits())
    contract = _contract(manifest, clinical)
    bodies = {
        gdc_file_url(manifest, record): body,
        clinical_snapshot_url(manifest, contract): clinical,
    }
    return manifest, contract, record, bodies


def test_missing_gdc_file_is_downloaded_and_recorded(tmp_path: Path) -> None:
    """A file not yet on disk is fetched once and checked against GDC's MD5."""
    manifest, contract, record, bodies = _one_file_snapshot(b"counts")
    session = GdcSession(bodies)

    written = acquire_tcga_skcm(manifest, contract, tmp_path, session=session)

    assert sorted(session.urls) == sorted(bodies)
    assert (tmp_path / record.file_name).read_bytes() == b"counts"
    assert read_manifest(written)[record.file_name].upstream_md5 == record.md5


@pytest.mark.parametrize("target", ["assay", "clinical"])
def test_existing_mismatching_file_raises_drift_and_is_untouched(
    tmp_path: Path, target: str
) -> None:
    """Local bytes that differ from the frozen digest fail; the file is never replaced."""
    manifest, contract, record, bodies = _one_file_snapshot(b"counts")
    name = record.file_name if target == "assay" else "clinical_cases_response.json"
    (tmp_path / name).write_bytes(b"drifted")
    session = GdcSession(bodies)

    with pytest.raises(AcquisitionDriftError):
        acquire_tcga_skcm(manifest, contract, tmp_path, session=session)

    assert (tmp_path / name).read_bytes() == b"drifted"
    assert not (tmp_path / MANIFEST_NAME).exists()


def test_cohort_builder_fails_before_clinical_filter_when_selected_count_drifts() -> None:
    """The approved 469-case base is a locked validation target, not a mutable count."""
    manifest = load_tcga_manifest(FIXTURE_MANIFEST)
    clinical = _fixture_hits()

    with pytest.raises(ValueError, match="expected exactly 469 selected tumour cases"):
        build_cohort_artifacts(
            manifest,
            clinical,
            sample_type_precedence=PRECEDENCE,
            expected_selected_cases=469,
        )


def _fixture_cohort_artifacts(clinical: list) -> dict[str, pd.DataFrame]:
    """Build the cohort tables from the fixture manifest keyed to the clinical fixture's IDs."""
    manifest = load_tcga_manifest(FIXTURE_MANIFEST)
    case_map = {
        "10000000-0000-4000-8000-000000000001": ("case-dead", "sample-dead"),
        "10000000-0000-4000-8000-000000000002": ("case-alive", "sample-alive"),
    }
    files = tuple(
        replace(record, case_id=case_map[record.case_id][0], sample_id=case_map[record.case_id][1])
        for record in manifest.files
    )
    return build_cohort_artifacts(
        replace(manifest, files=files),
        clinical,
        sample_type_precedence=PRECEDENCE,
        expected_selected_cases=2,
    )


def test_cohort_artifacts_have_declared_grains_and_preexclusion_missingness() -> None:
    """Fixture publication builds all five reconciled tables before byte serialization."""
    artifacts = _fixture_cohort_artifacts(_fixture_hits())

    assert set(artifacts) == {
        "selected_samples.csv",
        "phenotype.csv",
        "clinical_exclusions.csv",
        "missingness.csv",
        "attrition.csv",
    }
    assert artifacts["selected_samples.csv"]["case_id"].is_unique
    assert artifacts["phenotype.csv"]["case_id"].is_unique
    assert artifacts["clinical_exclusions.csv"].empty
    missingness = artifacts["missingness.csv"].set_index("field")
    assert missingness.loc["demographic.days_to_death", "denominator"] == 2
    assert missingness.loc["demographic.days_to_death", "missing_count"] == 1
    attrition = artifacts["attrition.csv"]
    assert attrition.iloc[-1]["retained_count"] == len(artifacts["phenotype.csv"])
    assert all(isinstance(frame, pd.DataFrame) for frame in artifacts.values())


def test_preexclusion_missingness_treats_unusable_days_and_categories_as_missing() -> None:
    """Missingness uses the same numeric/category validity rules as endpoint resolution."""
    clinical = _fixture_hits()
    clinical[0]["demographic"]["days_to_birth"] = "not numeric"
    clinical[0]["demographic"]["vital_status"] = "Not Reported"
    clinical[0]["demographic"]["sex_at_birth"] = "Unknown"
    clinical[1]["demographic"]["sex_at_birth"] = "Female"
    clinical[0]["samples"][1]["days_to_collection"] = float("inf")
    clinical[1]["diagnoses"] = [{"days_to_last_follow_up": "unknown"}]
    clinical[1]["follow_ups"] = [{"days_to_follow_up": float("nan")}]

    artifacts = _fixture_cohort_artifacts(clinical)
    missingness = artifacts["missingness.csv"].set_index("field")

    assert missingness.loc["demographic.days_to_birth", "missing_count"] == 1
    assert missingness.loc["demographic.vital_status", "missing_count"] == 1
    assert missingness.loc["demographic.sex_at_birth", "missing_count"] == 1
    assert missingness.loc["samples.days_to_collection", "missing_count"] == 1
    assert missingness.loc["diagnoses.days_to_last_follow_up", "missing_count"] == 1
    assert missingness.loc["follow_ups.days_to_follow_up", "missing_count"] == 1
