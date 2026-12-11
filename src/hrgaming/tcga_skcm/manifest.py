"""Strict loader for the frozen TCGA-SKCM GDC manifest."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast
from uuid import UUID

from hrgaming.tcga_skcm.contracts import GdcFileRecord, TcgaManifest

_ROOT_FIELDS = frozenset(
    {
        "project_id",
        "gdc_api_base",
        "files_endpoint_version",
        "cases_endpoint_version",
        "retrieval_date",
        "gencode_version",
        "rna_filter",
        "dnam_filter",
        "clinical_fields",
        "files",
    }
)
_FILE_FIELDS = frozenset(GdcFileRecord.__dataclass_fields__)
_MD5 = re.compile(r"[0-9a-f]{32}")
_GDC_API_BASE = "https://api.gdc.cancer.gov"
_GDC_ENDPOINT_VERSION = "1"
_APPROVED_RNA_FILTER = (
    ("access", "open"),
    ("analysis.workflow_type", "STAR - Counts"),
    ("cases.project.project_id", "TCGA-SKCM"),
    ("data_type", "Gene Expression Quantification"),
)
_APPROVED_DNAM_FILTER = (
    ("access", "open"),
    ("cases.project.project_id", "TCGA-SKCM"),
    ("data_type", "Methylation Beta Value"),
    ("platform", "Illumina Human Methylation 450"),
)
_REQUIRED_CLINICAL_FIELDS = frozenset(
    {
        "case_id",
        "demographic.days_to_birth",
        "demographic.days_to_death",
        "demographic.vital_status",
        "demographic.sex_at_birth",
        "samples.sample_id",
        "samples.sample_type",
        "samples.days_to_collection",
        "diagnoses.days_to_last_follow_up",
        "follow_ups.days_to_follow_up",
    }
)


def load_tcga_manifest(path: Path) -> TcgaManifest:
    """Load a frozen manifest and reject unknown fields or relationship drift.

    Args:
        path: JSON manifest path. The loader reads metadata only and never
            downloads or mutates raw data.

    Returns:
        TcgaManifest: Immutable validated snapshot.

    Raises:
        ValueError: If JSON keys repeat, the schema or identifiers drift, the
            exact approved queries drift, or RNA/450K sample pairing fails.
    """
    root = _load_json_object(path)
    _require_exact_fields(root, _ROOT_FIELDS, "manifest")

    project_id = root["project_id"]
    if project_id != "TCGA-SKCM":
        raise ValueError("project_id must be 'TCGA-SKCM'")
    gencode_version = root["gencode_version"]
    if gencode_version != "v36":
        raise ValueError("gencode_version must be 'v36'")

    api_base = _nonempty_string(root["gdc_api_base"], "gdc_api_base")
    if api_base != _GDC_API_BASE:
        raise ValueError("gdc_api_base must equal the official GDC origin")
    files_version = _nonempty_string(root["files_endpoint_version"], "files_endpoint_version")
    if files_version != _GDC_ENDPOINT_VERSION:
        raise ValueError("files_endpoint_version must equal the approved GDC version '1'")
    cases_version = _nonempty_string(root["cases_endpoint_version"], "cases_endpoint_version")
    if cases_version != _GDC_ENDPOINT_VERSION:
        raise ValueError("cases_endpoint_version must equal the approved GDC version '1'")
    retrieval_date = _parse_date(root["retrieval_date"])

    rna_filter = _validated_exact_filter(root["rna_filter"], "rna_filter", _APPROVED_RNA_FILTER)
    dnam_filter = _validated_exact_filter(root["dnam_filter"], "dnam_filter", _APPROVED_DNAM_FILTER)

    clinical_fields = _clinical_fields(root["clinical_fields"])
    files = _file_records(root["files"])
    _validate_relationships(files)

    return TcgaManifest(
        project_id="TCGA-SKCM",
        gdc_api_base=api_base,
        files_endpoint_version=files_version,
        cases_endpoint_version=cases_version,
        retrieval_date=retrieval_date,
        gencode_version="v36",
        rna_filter=rna_filter,
        dnam_filter=dnam_filter,
        clinical_fields=clinical_fields,
        files=files,
    )


def _load_json_object(path: Path) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r} found while loading JSON object")
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc.msg}") from exc
    if not isinstance(value, dict) or not value:
        raise ValueError("manifest root must be a non-empty JSON object")
    return value


def _require_exact_fields(
    mapping: Mapping[str, Any], expected: frozenset[str], context: str
) -> None:
    unknown = sorted(set(mapping) - expected)
    if unknown:
        raise ValueError(f"{context} contains unknown field(s): {unknown}")
    missing = sorted(expected - set(mapping))
    if missing:
        raise ValueError(f"{context} is missing required field(s): {missing}")


def _nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _parse_date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError("retrieval_date must be an ISO date string")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("retrieval_date must use YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ValueError("retrieval_date must use YYYY-MM-DD")
    return parsed


def _validated_exact_filter(
    value: object,
    field: str,
    approved: tuple[tuple[str, str], ...],
) -> Mapping[str, object]:
    """Validate and canonicalize one exact approved GDC Boolean query."""
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a GDC filter object")
    typed_root = cast(dict[str, Any], value)
    _require_exact_fields(typed_root, frozenset({"op", "content"}), field)
    if typed_root["op"] != "and":
        raise ValueError(f"{field} must equal exact approved query with root operator 'and'")
    content = typed_root["content"]
    if not isinstance(content, list) or not content:
        raise ValueError(f"{field}.content must be a non-empty filter list")

    clauses: list[tuple[str, str]] = []
    for index, node in enumerate(content):
        context = f"{field}.content[{index}]"
        if not isinstance(node, dict):
            raise ValueError(f"{context} must be a filter object")
        typed_node = cast(dict[str, Any], node)
        _require_exact_fields(typed_node, frozenset({"op", "content"}), context)
        if typed_node["op"] != "in":
            raise ValueError(f"{field} leaf operator must be 'in'")
        leaf = typed_node["content"]
        if not isinstance(leaf, dict):
            raise ValueError(f"{context}.content must be a field/value object")
        typed_leaf = cast(dict[str, Any], leaf)
        _require_exact_fields(typed_leaf, frozenset({"field", "value"}), f"{context}.content")
        leaf_field = _nonempty_string(typed_leaf["field"], f"{context}.content.field")
        leaf_values = typed_leaf["value"]
        if (
            not isinstance(leaf_values, list)
            or len(leaf_values) != 1
            or not isinstance(leaf_values[0], str)
            or not leaf_values[0]
        ):
            raise ValueError(f"{context}.content.value must contain exactly one string")
        clauses.append((leaf_field, leaf_values[0]))

    normalized = tuple(sorted(clauses))
    if normalized != approved:
        raise ValueError(f"{field} must equal exact approved query {approved!r}")
    canonical_content = tuple(
        MappingProxyType(
            {
                "op": "in",
                "content": MappingProxyType({"field": name, "value": (value,)}),
            }
        )
        for name, value in normalized
    )
    return MappingProxyType({"op": "and", "content": canonical_content})


def _clinical_fields(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("clinical_fields must be a non-empty list")
    if any(not isinstance(item, str) or not item for item in value):
        raise ValueError("clinical_fields must contain non-empty strings")
    fields = tuple(item for item in value if isinstance(item, str))
    if len(fields) != len(set(fields)):
        raise ValueError("clinical_fields must be unique")
    missing = sorted(_REQUIRED_CLINICAL_FIELDS - set(fields))
    if missing:
        raise ValueError(f"clinical_fields is missing required field(s): {missing}")
    return fields


def _file_records(value: object) -> tuple[GdcFileRecord, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("files must be a non-empty list")
    records: list[GdcFileRecord] = []
    for index, raw in enumerate(value):
        if not isinstance(raw, dict):
            raise ValueError(f"files[{index}] must be an object")
        typed_raw = cast(dict[str, Any], raw)
        context = f"files[{index}]"
        _require_exact_fields(typed_raw, _FILE_FIELDS, context)
        identifiers: dict[str, str] = {}
        for field in ("file_id", "case_id", "sample_id", "analyte_id", "aliquot_id"):
            identifiers[field] = _uuid_string(typed_raw[field], f"{context}.{field}")
        file_name = _nonempty_string(typed_raw["file_name"], f"{context}.file_name")
        if Path(file_name).name != file_name:
            raise ValueError(f"{context}.file_name must be a basename")
        data_type = typed_raw["data_type"]
        if data_type not in {"Gene Expression Quantification", "Methylation Beta Value"}:
            raise ValueError(f"{context}.data_type is not supported")
        workflow_type = _nonempty_string(typed_raw["workflow_type"], f"{context}.workflow_type")
        platform = typed_raw["platform"]
        if platform is not None and (not isinstance(platform, str) or not platform):
            raise ValueError(f"{context}.platform must be null or a non-empty string")
        if data_type == "Gene Expression Quantification":
            if workflow_type != "STAR - Counts" or platform != "Illumina":
                raise ValueError(f"{context} RNA workflow/platform contract drift")
        elif (
            workflow_type != "SeSAMe Methylation Beta Estimation"
            or platform != "Illumina Human Methylation 450"
        ):
            raise ValueError(f"{context} DNAm workflow/platform contract drift")
        size = typed_raw["size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"{context}.size_bytes must be a positive integer")
        md5 = typed_raw["md5"]
        if not isinstance(md5, str) or _MD5.fullmatch(md5) is None:
            raise ValueError(f"{context}.md5 must be 32 lowercase hexadecimal characters")
        sample_type = _nonempty_string(typed_raw["sample_type"], f"{context}.sample_type")
        records.append(
            GdcFileRecord(
                file_id=identifiers["file_id"],
                file_name=file_name,
                data_type=data_type,
                workflow_type=workflow_type,
                platform=platform,
                size_bytes=size,
                md5=md5,
                case_id=identifiers["case_id"],
                sample_id=identifiers["sample_id"],
                sample_type=sample_type,
                analyte_id=identifiers["analyte_id"],
                aliquot_id=identifiers["aliquot_id"],
            )
        )
    return tuple(records)


def _uuid_string(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a UUID string")
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a UUID string") from exc
    if str(parsed) != value:
        raise ValueError(f"{field} must use canonical lowercase UUID form")
    return value


def _validate_relationships(files: tuple[GdcFileRecord, ...]) -> None:
    for field in ("file_id", "file_name"):
        values = [getattr(record, field) for record in files]
        if len(values) != len(set(values)):
            raise ValueError(f"{field} must be unique across manifest files")

    by_modality: dict[str, dict[str, GdcFileRecord]] = {"rna": {}, "dnam": {}}
    for record in files:
        modality = "rna" if record.data_type == "Gene Expression Quantification" else "dnam"
        if record.sample_id in by_modality[modality]:
            raise ValueError(f"sample UUID must be unique within {modality} manifest records")
        by_modality[modality][record.sample_id] = record

    if not set(by_modality["rna"]) <= set(by_modality["dnam"]):
        raise ValueError("RNA sample UUIDs must all have DNAm matches")
    for sample_id, rna in by_modality["rna"].items():
        dnam = by_modality["dnam"][sample_id]
        if (rna.case_id, rna.sample_type) != (dnam.case_id, dnam.sample_type):
            raise ValueError(f"sample {sample_id} has cross-modality relationship drift")
