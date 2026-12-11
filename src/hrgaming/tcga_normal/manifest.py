"""Validate and freeze the configured GDC Solid Tissue Normal file inventory."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

from hrgaming.configuration import TcgaNormalAnalysisConfig, load_analysis
from hrgaming.io import publish_bytes
from hrgaming.paths import ROOT
from hrgaming.tcga_normal.contracts import TcgaNormalFileRecord, TcgaNormalManifest

DEFAULT_MANIFEST_PATH = ROOT / "config/tcga_normal_manifest.json"
DEFAULT_AUDIT_PATH = ROOT / "config/tcga_normal_manifest_audit.json"
_ROOT_FIELDS = frozenset(TcgaNormalManifest.__dataclass_fields__)
_RECORD_FIELDS = frozenset(TcgaNormalFileRecord.__dataclass_fields__)


def gdc_api_base(cfg: TcgaNormalAnalysisConfig) -> str:
    """Derive the GDC origin from the URL owned by the analysis configuration."""
    url = urlsplit(cfg.cdr_url)
    return f"{url.scheme}://{url.netloc}"


def _exact_fields(value: Any, fields: frozenset[str], context: str) -> None:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{context}: fields must equal {sorted(fields)}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _validate_document(document: Any, cfg: TcgaNormalAnalysisConfig) -> TcgaNormalManifest:
    _exact_fields(document, _ROOT_FIELDS, "manifest")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("schema_version must equal 1")
    if document["gdc_release"] != cfg.gdc_release:
        raise ValueError(f"gdc_release must equal configured release {cfg.gdc_release}")
    if document["gdc_api_base"] != gdc_api_base(cfg):
        raise ValueError("gdc_api_base must equal the configured GDC origin")
    timestamp = document["query_time_utc"]
    try:
        if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
            raise ValueError
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("query_time_utc must be an ISO UTC timestamp") from exc
    if not isinstance(document["records"], list) or not document["records"]:
        raise ValueError("records must be a non-empty list")
    records = []
    relationships = set()
    files: dict[str, tuple[str, str, int]] = {}
    names: dict[str, str] = {}
    samples: dict[str, tuple[str, str, str]] = {}
    for row in document["records"]:
        _exact_fields(row, _RECORD_FIELDS, "record")
        for field in ("file_id", "case_id", "sample_id"):
            try:
                if not isinstance(row[field], str) or str(UUID(row[field])) != row[field]:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"{field} must be a canonical UUID") from exc
        if not isinstance(row["submitter_id"], str) or not re.fullmatch(
            r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", row["submitter_id"]
        ):
            raise ValueError("submitter_id must be a TCGA case barcode")
        name = row["file_name"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or name == "acquisition_manifest.json"
        ):
            raise ValueError("file_name must be a safe plain file name")
        if not isinstance(row["md5sum"], str) or not re.fullmatch(r"[0-9a-f]{32}", row["md5sum"]):
            raise ValueError("md5sum must be lowercase MD5")
        if type(row["file_size"]) is not int or row["file_size"] <= 0:
            raise ValueError("file_size must be a positive integer")
        if row["sample_type"] != cfg.sample_type:
            raise ValueError(f"sample_type must equal {cfg.sample_type!r}")
        if not isinstance(row["project_id"], str) or not re.fullmatch(
            r"TCGA-[A-Z0-9]+", row["project_id"]
        ):
            raise ValueError("project_id must name a TCGA- project")
        key = row["file_id"], row["sample_id"]
        if key in relationships:
            raise ValueError("duplicate file/sample relationship")
        relationships.add(key)
        identity = (name, row["md5sum"], row["file_size"])
        if row["file_id"] in files and files[row["file_id"]] != identity:
            raise ValueError("file_id has inconsistent file metadata")
        files[row["file_id"]] = identity
        if name in names and names[name] != row["file_id"]:
            raise ValueError("file_name is shared by different file IDs")
        names[name] = row["file_id"]
        sample_identity = row["case_id"], row["sample_type"], row["project_id"]
        if row["sample_id"] in samples and samples[row["sample_id"]] != sample_identity:
            raise ValueError("sample_id has inconsistent case/project metadata")
        samples[row["sample_id"]] = sample_identity
        records.append(TcgaNormalFileRecord(**row))
    return TcgaNormalManifest(
        schema_version=document["schema_version"],
        gdc_release=document["gdc_release"],
        gdc_api_base=document["gdc_api_base"],
        query_time_utc=timestamp,
        records=tuple(records),
    )


def load_tcga_normal_manifest(path: Path | None = None) -> TcgaNormalManifest:
    """Load immutable records, rejecting schema drift and configuration mismatches."""
    source = DEFAULT_MANIFEST_PATH if path is None else Path(path)
    document = json.loads(
        source.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
    )
    return _validate_document(document, load_analysis().tcga_normal)


def _query(session: Any, url: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    response = session.get(url, params=params, timeout=(30, 180))
    try:
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError(f"{url}: expected a JSON object")
        return result
    finally:
        response.close()


def _query_hits(session: Any, url: str, params: Mapping[str, Any], identity: str) -> list[dict]:
    hits: list[dict] = []
    seen = set()
    total = None
    while total is None or len(hits) < total:
        data = _query(session, url, {**params, "from": len(hits), "size": 10000})["data"]
        count = data["pagination"]["total"]
        if type(count) is not int or count < 0 or (total is not None and count != total):
            raise ValueError(f"{url}: invalid or changing pagination total")
        total = count
        page = data["hits"]
        if not isinstance(page, list) or (not page and len(hits) != total):
            raise ValueError(f"{url}: incomplete metadata pagination")
        for hit in page:
            if hit[identity] in seen:
                raise ValueError(f"{url}: duplicate metadata hit")
            seen.add(hit[identity])
            hits.append(hit)
        if len(hits) > total:
            raise ValueError(f"{url}: metadata exceeds pagination total")
    return hits


def _require_release(status: Mapping[str, Any], cfg: TcgaNormalAnalysisConfig) -> None:
    version = status["data_release_version"]
    if f"{version['major']}.{version['minor']}" != cfg.gdc_release:
        raise ValueError(f"GDC release differs from configured {cfg.gdc_release}")


def _rna_filter(project: str) -> dict[str, Any]:
    return {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": field, "value": [value]}}
            for field, value in (
                ("cases.project.project_id", project),
                ("access", "open"),
                ("analysis.workflow_type", "STAR - Counts"),
                ("data_type", "Gene Expression Quantification"),
            )
        ],
    }


def freeze_tcga_normal_manifest(
    path: Path, audit_path: Path, *, cfg: TcgaNormalAnalysisConfig, session: Any
) -> None:
    """Query every TCGA project and publish a complete release-checked metadata freeze.

    The query uses only metadata endpoints. It filters the expanded samples explicitly so that a
    file's unrelated sample relationships cannot enter the normal cohort.
    """
    api = gdc_api_base(cfg)
    started = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    status = _query(session, f"{api}/status")
    _require_release(status, cfg)
    projects = sorted(
        hit["project_id"]
        for hit in _query_hits(session, f"{api}/projects", {}, "project_id")
        if hit["project_id"].startswith("TCGA-")
    )
    records = []
    audits = []
    for project in projects:
        query = {
            "filters": json.dumps(_rna_filter(project), sort_keys=True),
            "expand": "cases.samples",
            "fields": ",".join(
                (
                    "file_id",
                    "file_name",
                    "md5sum",
                    "file_size",
                    "cases.case_id",
                    "cases.submitter_id",
                    "cases.project.project_id",
                    "cases.samples.sample_id",
                    "cases.samples.sample_type",
                )
            ),
        }
        hits = _query_hits(session, f"{api}/files", query, "file_id")
        project_rows = []
        for hit in hits:
            for case in hit["cases"]:
                if case["project"]["project_id"] != project:
                    raise ValueError(f"file {hit['file_id']} belongs to a different project")
                for sample in case.get("samples", []):
                    if sample["sample_type"] == cfg.sample_type:
                        project_rows.append(
                            {
                                **{
                                    field: hit[field]
                                    for field in ("file_id", "file_name", "md5sum", "file_size")
                                },
                                "case_id": case["case_id"],
                                "submitter_id": case["submitter_id"],
                                "sample_id": sample["sample_id"],
                                "sample_type": sample["sample_type"],
                                "project_id": project,
                            }
                        )
        records.extend(project_rows)
        audits.append(
            {
                "project_id": project,
                "filter": _rna_filter(project),
                "expand": query["expand"],
                "fields": query["fields"],
                "queried_file_count": len(hits),
                "normal_file_count": len({r["file_id"] for r in project_rows}),
                "normal_case_count": len({r["case_id"] for r in project_rows}),
                "normal_sample_count": len({r["sample_id"] for r in project_rows}),
            }
        )
    records.sort(key=lambda r: (r["project_id"], r["case_id"], r["sample_id"], r["file_id"]))
    document = {
        "schema_version": 1,
        "gdc_release": cfg.gdc_release,
        "gdc_api_base": api,
        "query_time_utc": started,
        "records": records,
    }
    _validate_document(document, cfg)
    cases = len({r["case_id"] for r in records})
    rna_projects = len({r["project_id"] for r in records})
    if cases != cfg.expected_rna_cases or rna_projects < cfg.expected_projects:
        raise ValueError(f"normal RNA inventory differs: {cases} cases, {rna_projects} projects")
    final_status = _query(session, f"{api}/status")
    _require_release(final_status, cfg)
    payload = (json.dumps(document, indent=2) + "\n").encode()
    audit = {
        "schema_version": 1,
        "gdc_release": cfg.gdc_release,
        "query_time_utc": started,
        "completed_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "gdc_status_before": status,
        "gdc_status_after": final_status,
        "manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "rna_cases": cases,
        "rna_projects": rna_projects,
        "normal_files": len({r["file_id"] for r in records}),
        "projects": audits,
    }
    publish_bytes(
        {Path(path): payload, Path(audit_path): (json.dumps(audit, indent=2) + "\n").encode()}
    )
