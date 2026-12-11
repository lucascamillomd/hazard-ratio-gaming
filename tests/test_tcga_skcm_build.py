"""TCGA-SKCM acquisition and interim builds from a frozen GDC manifest fixture."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import pytest
from _data_scoring_support import GdcSession, log_arguments

from hrgaming.acquisition import read_manifest
from hrgaming.geo_cohorts import read_beta_matrix, write_beta_matrix
from hrgaming.tcga_skcm import build
from hrgaming.tcga_skcm.acquisition import (
    CLINICAL_FILE_NAME,
    ClinicalSnapshotContract,
    acquire_tcga_skcm,
    load_validated_clinical_snapshot_contract,
)
from hrgaming.tcga_skcm.contracts import TcgaManifest
from hrgaming.tcga_skcm.manifest import load_tcga_manifest
from hrgaming.tcga_skcm.outputs import COHORT_FILES

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "tcga_skcm"
GDC = "https://api.gdc.cancer.gov"
PRIMARY = ("10000000-0000-4000-8000-000000000001", "20000000-0000-4000-8000-000000000001")
METASTATIC = ("10000000-0000-4000-8000-000000000002", "20000000-0000-4000-8000-000000000002")
PRECEDENCE = ("Primary Tumor", "Metastatic", "Additional Metastatic")
SOURCES = {
    "fixture-primary.rna_seq.augmented_star_gene_counts.tsv": "rna/sample-a",
    "fixture-primary.methylation_array.sesame.level3betas.txt": "dnam/sample-a",
    "fixture-metastatic.rna_seq.augmented_star_gene_counts.tsv": "rna/sample-b",
    "fixture-metastatic.methylation_array.sesame.level3betas.txt": "dnam/sample-b",
}


def _source_bytes(name: str) -> bytes:
    stem = SOURCES[name]
    suffix = name.split(".", 1)[1]
    return (FIXTURES / f"{stem}.{suffix}").read_bytes()


def _clinical_bytes() -> bytes:
    text = (FIXTURES / "clinical.json").read_text(encoding="utf-8")
    for old, new in (
        ("case-dead", PRIMARY[0]),
        ("sample-dead", PRIMARY[1]),
        ("case-alive", METASTATIC[0]),
        ("sample-alive", METASTATIC[1]),
        ("sample-other", "20000000-0000-4000-8000-000000000009"),
    ):
        text = text.replace(f'"{old}"', f'"{new}"')
    hits = json.loads(text)
    for hit, sex in zip(hits, ("female", "male"), strict=True):
        hit["demographic"]["sex_at_birth"] = sex
    document = {"data": {"hits": hits, "pagination": {"total": len(hits)}}}
    return json.dumps(document, sort_keys=True).encode()


def _frozen(tmp_path: Path) -> tuple[Path, Path, GdcSession]:
    """Write a GDC manifest and audit whose digests match the fixture bytes."""
    document = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    bodies: dict[str, bytes] = {}
    for record in document["files"]:
        payload = _source_bytes(record["file_name"])
        record["size_bytes"] = len(payload)
        record["md5"] = hashlib.md5(payload).hexdigest()
        bodies[f"{GDC}/data/{record['file_id']}"] = payload
    gdc_manifest = tmp_path / "config" / "tcga_skcm_manifest.json"
    gdc_manifest.parent.mkdir()
    gdc_manifest.write_text(json.dumps(document), encoding="utf-8")
    clinical = _clinical_bytes()
    request = {
        "name": "clinical_cases",
        "endpoint": "/cases",
        "endpoint_version": "1",
        "filter": {
            "op": "and",
            "content": [
                {"op": "in", "content": {"field": "project.project_id", "value": ["TCGA-SKCM"]}}
            ],
        },
        "fields": ",".join(document["clinical_fields"]),
        "expand": "demographic,samples,diagnoses,follow_ups",
        "size": 1000,
        "pagination_total": 2,
        "response_sha256": hashlib.sha256(clinical).hexdigest(),
    }
    audit = tmp_path / "config" / "tcga_skcm_manifest_audit.json"
    audit.write_text(json.dumps({"requests": [request]}), encoding="utf-8")
    query = {
        "filters": json.dumps(request["filter"], separators=(",", ":"), sort_keys=True),
        "fields": request["fields"],
        "expand": request["expand"],
        "size": 1000,
        "format": "JSON",
    }
    bodies[f"{GDC}/cases?{urlencode(query)}"] = clinical
    return gdc_manifest, audit, GdcSession(bodies)


def _frozen_contract(
    tmp_path: Path,
) -> tuple[TcgaManifest, ClinicalSnapshotContract, GdcSession]:
    gdc_manifest, audit, session = _frozen(tmp_path)
    manifest = load_tcga_manifest(gdc_manifest)
    return manifest, load_validated_clinical_snapshot_contract(manifest, audit), session


def _cohort(
    acquisition: Path, gdc_manifest: Path, audit: Path, *, events: int = 1
) -> dict[str, pd.DataFrame]:
    manifest = load_tcga_manifest(gdc_manifest)
    return build.build_cohort(
        acquisition,
        manifest,
        load_validated_clinical_snapshot_contract(manifest, audit),
        sample_type_precedence=PRECEDENCE,
        expected_selected_cases=2,
        expected_scoring_cases=2,
        expected_scoring_events=events,
    )


@dataclass(frozen=True)
class _Acquired:
    """The fixture cohort acquired into ``raw`` with its frozen manifest and audit."""

    raw: Path
    acquisition: Path
    gdc_manifest: Path
    audit: Path

    @property
    def manifest(self) -> TcgaManifest:
        return load_tcga_manifest(self.gdc_manifest)

    @property
    def selected(self) -> pd.DataFrame:
        return _cohort(self.acquisition, self.gdc_manifest, self.audit)["selected_samples.csv"]


@pytest.fixture
def acquired(tmp_path: Path) -> _Acquired:
    """Acquire the two-case fixture cohort through the fake GDC."""
    gdc_manifest, audit, session = _frozen(tmp_path)
    manifest = load_tcga_manifest(gdc_manifest)
    contract = load_validated_clinical_snapshot_contract(manifest, audit)
    acquisition = acquire_tcga_skcm(
        manifest, contract, tmp_path / "raw" / "TCGA-SKCM", session=session
    )
    return _Acquired(acquisition.parent, acquisition, gdc_manifest, audit)


def _build_assay(
    modality: str,
    acquisition: Path,
    manifest: TcgaManifest,
    selected: pd.DataFrame,
    expected_selected_cases: int = 2,
) -> pd.DataFrame:
    return build.build_betas(
        acquisition, manifest, selected, expected_selected_cases=expected_selected_cases
    )


def test_acquisition_records_every_frozen_file_and_the_clinical_snapshot(tmp_path):
    """Each GDC file and the audited cases response is acquired create-only and recorded."""
    manifest, contract, session = _frozen_contract(tmp_path)

    acquired = acquire_tcga_skcm(manifest, contract, tmp_path / "raw", session=session)

    records = read_manifest(acquired)
    assert sorted(records) == sorted([*SOURCES, CLINICAL_FILE_NAME])
    for record in manifest.files:
        assert records[record.file_name].upstream_md5 == record.md5
        assert records[record.file_name].url == f"{GDC}/data/{record.file_id}"
    assert records[CLINICAL_FILE_NAME].sha256 == contract.response_sha256
    assert sorted(session.urls) == sorted(session.bodies)


def test_cohort_resolves_selected_scoring_cases_and_events(acquired, tmp_path):
    """The cohort build publishes the five ledgers after the scoring-subset gate."""
    artifacts = _cohort(acquired.acquisition, acquired.gdc_manifest, acquired.audit)
    build.write_cohort(artifacts, tmp_path / "processed")

    assert list(artifacts) == list(COHORT_FILES)
    phenotype = pd.read_csv(tmp_path / "processed" / "phenotype.csv")
    assert phenotype["sample_id"].tolist() == [PRIMARY[1], METASTATIC[1]]
    assert phenotype["event"].tolist() == [1, 0]
    assert phenotype["sex_at_birth"].tolist() == ["female", "male"]
    assert sorted(path.name for path in (tmp_path / "processed").iterdir()) == sorted(COHORT_FILES)


def test_cohort_fails_when_scoring_events_drift(acquired):
    """A clinical snapshot that no longer yields the expected events fails before publishing."""
    with pytest.raises(ValueError, match="event count"):
        _cohort(acquired.acquisition, acquired.gdc_manifest, acquired.audit, events=2)


def test_betas_use_the_shared_cpg_by_sample_layout(acquired, tmp_path):
    """The beta build writes the GEO beta layout, readable by the one beta reader."""
    betas = _build_assay("dnam", acquired.acquisition, acquired.manifest, acquired.selected)
    output = tmp_path / "interim" / "betas.parquet"
    output.parent.mkdir()
    write_beta_matrix(betas, output)
    reopened = read_beta_matrix(output)

    assert pd.read_parquet(output).columns.tolist() == ["cpg", PRIMARY[1], METASTATIC[1]]
    assert reopened.index.tolist() == [PRIMARY[1], METASTATIC[1]]
    assert reopened.index.name == "sample"
    assert reopened.columns.tolist() == ["cg00000001", "cg00000002", "cg00000003"]
    assert np.isnan(reopened.loc[PRIMARY[1], "cg00000002"])


def test_rule_entry_points_apply_the_locked_cohort_counts(acquired, tmp_path):
    """Every ``hrgaming.tcga_skcm.build`` product refuses a cohort other than 469 cases.

    The two-case fixture builds through the functions above; through the rule
    entry point it must fail before any output appears.
    """
    selected_path = tmp_path / "selected_samples.csv"
    acquired.selected.to_csv(selected_path, index=False)
    common = [
        "--manifest",
        str(acquired.acquisition),
        "--gdc-manifest",
        str(acquired.gdc_manifest),
        "--analysis",
        str(ROOT / "config" / "analysis"),
        *log_arguments(tmp_path / "log.txt"),
    ]
    for product, name in (("betas", "betas.parquet"),):
        with pytest.raises(
            ValueError,
            match=r"^TCGA-SKCM assay builds require exactly 469 selected cases, found 2$",
        ):
            build.main(
                [
                    product,
                    *common,
                    "--selected",
                    str(selected_path),
                    "--output",
                    str(tmp_path / "interim" / name),
                ]
            )
        assert not (tmp_path / "interim" / name).exists()

    with pytest.raises(
        ValueError,
        match=r"^expected exactly 469 selected tumour cases before outcomes, found 2$",
    ):
        build.main(
            [
                "cohort",
                *common,
                "--audit",
                str(acquired.audit),
                "--output-dir",
                str(tmp_path / "processed"),
            ]
        )
    assert not (tmp_path / "processed").exists() or not any((tmp_path / "processed").iterdir())


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"platform": "Illumina Human Methylation 27"}, "platform"),
        ({"workflow_type": "Liftover"}, "SeSAMe"),
        ({"data_type": "Gene Expression Quantification"}, "SeSAMe"),
    ],
)
def test_selected_dnam_file_must_be_a_sesame_450k_beta_file(change, match):
    """A selected beta file from another platform, workflow, or data type fails."""
    manifest = load_tcga_manifest(FIXTURES / "manifest.json")
    record = next(
        r for r in manifest.files if r.sample_id == PRIMARY[1] and "methylation" in r.file_name
    )
    files = tuple(replace(r, **change) if r == record else r for r in manifest.files)
    selected = pd.DataFrame(
        {"case_id": [PRIMARY[0]], "sample_id": [PRIMARY[1]], "dnam_file_id": [record.file_id]}
    )

    with pytest.raises(ValueError, match=match):
        build.selected_assay_files(selected, replace(manifest, files=files), "dnam")
