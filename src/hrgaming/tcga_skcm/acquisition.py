"""Create-only acquisition of the frozen open-GDC TCGA-SKCM files.

Every assay file of the frozen Release 45 manifest (``config/tcga_skcm_manifest.json``) is fetched
from the GDC data endpoint and checked against GDC's published size and MD5. The expanded clinical
cases response is fetched with the audited query (``config/tcga_skcm_manifest_audit.json``) and
checked against its frozen SHA-256. :func:`hrgaming.acquisition.fetch_create_only` runs both checks
before a file becomes visible, and the dataset's acquisition manifest records every file.

A file already under ``data/raw/TCGA-SKCM/`` is verified locally instead of downloaded again. Its
size, MD5 and SHA-256 must equal the frozen digests and its existing acquisition-manifest record,
which is then kept unchanged. Any difference raises
:class:`~hrgaming.acquisition.AcquisitionDriftError`, and the file is never replaced. Only missing
files are fetched.

Run as ``python -m hrgaming.tcga_skcm.acquisition``. The Snakemake rule ``acquire_tcga_skcm`` calls
it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode

from hrgaming.acquisition import (
    MANIFEST_NAME,
    AcquisitionDriftError,
    AcquisitionRecord,
    DownloadSession,
    _retrieved_utc,
    fetch_create_only,
    read_manifest,
    write_manifest,
)
from hrgaming.rule_logging import add_log_arguments, rule_log
from hrgaming.tcga_skcm.contracts import GdcFileRecord, TcgaManifest
from hrgaming.tcga_skcm.manifest import load_tcga_manifest

_CHUNK_BYTES = 1024 * 1024
CLINICAL_FILE_NAME = "clinical_cases_response.json"


@dataclass(frozen=True)
class RawFileDigest:
    """Verified byte identity for one immutable local raw file."""

    size_bytes: int
    md5: str
    sha256: str


@dataclass(frozen=True)
class ClinicalSnapshotContract:
    """Frozen audit identity for the expanded GDC clinical-cases response."""

    endpoint: str
    endpoint_version: str
    filter: Mapping[str, object]
    fields: str
    expand: str
    size: int
    expected_cases: int
    response_sha256: str


def ensure_raw_file(
    path: Path,
    *,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> RawFileDigest:
    """Verify a pre-existing raw file without modifying any of its bytes.

    Args:
        path: Immutable local source file to verify.
        expected_md5: Optional lowercase MD5 from the GDC file manifest.
        expected_sha256: Optional SHA-256 from the frozen response audit.
        expected_size: Optional exact byte count from the manifest.

    Returns:
        RawFileDigest: Observed size, MD5, and SHA-256.

    Raises:
        FileNotFoundError: If ``path`` is absent or is not a regular file.
        ValueError: If size or either checksum differs from the frozen contract.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"immutable raw input is missing: {path}")
    digest = _digest_file(path)
    _require_digest(
        digest,
        path=path,
        expected_md5=expected_md5,
        expected_sha256=expected_sha256,
        expected_size=expected_size,
    )
    return digest


def load_clinical_snapshot_contract(path: Path) -> ClinicalSnapshotContract:
    """Load the exact clinical request and response identity from the audit JSON."""
    try:
        root = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"clinical audit is not valid JSON: {exc.msg}") from exc
    if not isinstance(root, dict) or not isinstance(root.get("requests"), list):
        raise ValueError("clinical audit must contain a requests list")
    candidates = [
        item
        for item in root["requests"]
        if isinstance(item, dict) and item.get("name") == "clinical_cases"
    ]
    if len(candidates) != 1:
        raise ValueError("clinical audit must contain exactly one clinical_cases request")
    request = cast(dict[str, Any], candidates[0])
    required = {
        "endpoint",
        "endpoint_version",
        "filter",
        "fields",
        "expand",
        "size",
        "pagination_total",
        "response_sha256",
    }
    missing = sorted(required - set(request))
    if missing:
        raise ValueError(f"clinical audit request is missing field(s): {missing}")
    if request["endpoint"] != "/cases" or request["endpoint_version"] != "1":
        raise ValueError("clinical audit endpoint/version drift")
    expected_cases = request["pagination_total"]
    size = request["size"]
    if (
        isinstance(expected_cases, bool)
        or not isinstance(expected_cases, int)
        or expected_cases <= 0
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size < expected_cases
    ):
        raise ValueError("clinical audit pagination must contain the complete response")
    response_sha256 = request["response_sha256"]
    if (
        not isinstance(response_sha256, str)
        or len(response_sha256) != 64
        or any(character not in "0123456789abcdef" for character in response_sha256)
    ):
        raise ValueError("clinical audit response_sha256 must be lowercase hexadecimal")
    filter_value = request["filter"]
    if not isinstance(filter_value, dict):
        raise ValueError("clinical audit filter must be an object")
    fields = request["fields"]
    expand = request["expand"]
    if not isinstance(fields, str) or not fields or not isinstance(expand, str) or not expand:
        raise ValueError("clinical audit fields and expand must be non-empty strings")
    return ClinicalSnapshotContract(
        endpoint="/cases",
        endpoint_version="1",
        filter=cast(Mapping[str, object], filter_value),
        fields=fields,
        expand=expand,
        size=size,
        expected_cases=expected_cases,
        response_sha256=response_sha256,
    )


def validate_clinical_snapshot_contract(
    manifest: TcgaManifest, contract: ClinicalSnapshotContract
) -> None:
    """Require an audit contract to equal the approved expanded cases request."""
    if contract.endpoint != "/cases":
        raise ValueError("clinical endpoint drift from approved /cases request")
    if manifest.cases_endpoint_version != contract.endpoint_version:
        raise ValueError("clinical cases endpoint version drift from manifest")
    approved_filter = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "project.project_id",
                    "value": [manifest.project_id],
                },
            }
        ],
    }
    if contract.filter != approved_filter:
        raise ValueError("clinical filter drift from approved TCGA-SKCM request")
    if contract.fields.split(",") != list(manifest.clinical_fields):
        raise ValueError("clinical fields drift from frozen manifest inventory")
    if contract.expand != "demographic,samples,diagnoses,follow_ups":
        raise ValueError("clinical expansion drift from approved request")
    if contract.size != 1000 or contract.size < contract.expected_cases:
        raise ValueError("clinical pagination size cannot guarantee the frozen complete response")


def load_validated_clinical_snapshot_contract(
    manifest: TcgaManifest, path: Path
) -> ClinicalSnapshotContract:
    """Load a clinical audit contract and validate it against its manifest."""
    contract = load_clinical_snapshot_contract(path)
    validate_clinical_snapshot_contract(manifest, contract)
    return contract


def load_clinical_snapshot(
    path: Path, *, expected_sha256: str, expected_cases: int
) -> list[Mapping[str, object]]:
    """Verify and parse one complete immutable expanded GDC cases response.

    The raw response body is checksum-verified before JSON parsing. Both the response pagination
    total and the number of returned hits must equal the frozen audit count, so a partial or newly
    queried response is rejected.
    """
    snapshot = Path(path)
    if not snapshot.is_file():
        raise FileNotFoundError(
            "complete immutable clinical snapshot is missing at "
            f"{snapshot}; produce and verify it with `make tcga-skcm-download` "
            "from config/tcga_skcm_manifest_audit.json:clinical_cases"
        )
    ensure_raw_file(snapshot, expected_sha256=expected_sha256)
    try:
        root = json.loads(snapshot.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"clinical snapshot is not valid JSON: {exc.msg}") from exc
    if not isinstance(root, dict) or not isinstance(root.get("data"), dict):
        raise ValueError("clinical snapshot must contain the raw GDC data object")
    data = cast(dict[str, Any], root["data"])
    hits = data.get("hits")
    pagination = data.get("pagination")
    if not isinstance(hits, list) or not isinstance(pagination, dict):
        raise ValueError("clinical snapshot must contain hits and pagination")
    if pagination.get("total") != expected_cases or len(hits) != expected_cases:
        raise ValueError(
            "incomplete clinical snapshot: expected "
            f"{expected_cases} cases, found {len(hits)} hits and total={pagination.get('total')}"
        )
    if any(not isinstance(hit, dict) for hit in hits):
        raise ValueError("clinical snapshot hits must be JSON objects")
    typed_hits = [cast(Mapping[str, object], hit) for hit in hits]
    _validate_clinical_records(typed_hits)
    return typed_hits


def _validate_clinical_records(hits: list[Mapping[str, object]]) -> None:
    """Validate case identities and expanded-container shapes before raw freezing."""
    seen_case_ids: set[str] = set()
    for index, hit in enumerate(hits):
        case_id = hit.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"clinical case_id at hit {index} must be a non-empty string")
        if case_id in seen_case_ids:
            raise ValueError(f"clinical case_id values must be unique; duplicate {case_id}")
        seen_case_ids.add(case_id)
        demographic = hit.get("demographic")
        if demographic is not None and not isinstance(demographic, Mapping):
            raise ValueError(f"clinical demographic at hit {index} must be an object or null")
        for field in ("samples", "diagnoses", "follow_ups"):
            value = hit.get(field)
            if value is not None and not isinstance(value, list):
                raise ValueError(f"clinical {field} at hit {index} must be a list or null")


def _digest_file(path: Path) -> RawFileDigest:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_BYTES):
            md5.update(chunk)
            sha256.update(chunk)
            total += len(chunk)
    return RawFileDigest(total, md5.hexdigest(), sha256.hexdigest())


def _require_digest(
    digest: RawFileDigest,
    *,
    path: Path,
    expected_md5: str | None,
    expected_sha256: str | None,
    expected_size: int | None,
) -> None:
    if expected_size is not None and digest.size_bytes != expected_size:
        raise ValueError(
            f"size drift for {path.name}: expected {expected_size}, observed {digest.size_bytes}"
        )
    if expected_md5 is not None and digest.md5 != expected_md5:
        raise ValueError(
            f"checksum drift for {path.name}: expected MD5 {expected_md5}, observed {digest.md5}"
        )
    if expected_sha256 is not None and digest.sha256 != expected_sha256:
        raise ValueError(
            "checksum drift for "
            f"{path.name}: expected SHA-256 {expected_sha256}, observed {digest.sha256}"
        )


def gdc_file_url(manifest: TcgaManifest, record: GdcFileRecord) -> str:
    """Return the GDC data-endpoint URL of one frozen file."""
    return f"{manifest.gdc_api_base}/data/{record.file_id}"


def clinical_snapshot_url(manifest: TcgaManifest, contract: ClinicalSnapshotContract) -> str:
    """Return the exact audited expanded-cases request URL."""
    query = {
        "filters": json.dumps(contract.filter, separators=(",", ":"), sort_keys=True),
        "fields": contract.fields,
        "expand": contract.expand,
        "size": contract.size,
        "format": "JSON",
    }
    return f"{manifest.gdc_api_base}{contract.endpoint}?{urlencode(query)}"


def _verified_existing(
    url: str,
    path: Path,
    prior: AcquisitionRecord | None,
    *,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> AcquisitionRecord:
    """Verify an existing raw file locally and return its unchanged record.

    Raises:
        AcquisitionDriftError: If the bytes differ from the frozen digests, or from
            the file's existing acquisition-manifest record (URL, size, SHA-256, MD5).
    """
    digest = _digest_file(path)
    try:
        _require_digest(
            digest,
            path=path,
            expected_md5=expected_md5,
            expected_sha256=expected_sha256,
            expected_size=expected_size,
        )
    except ValueError as error:
        raise AcquisitionDriftError(
            f"{path}: existing raw file differs from its frozen digest ({error}); "
            "raw files are never replaced"
        ) from None
    if prior is not None and (
        prior.url != url
        or prior.size != digest.size_bytes
        or prior.sha256 != digest.sha256
        or prior.upstream_md5 != expected_md5
    ):
        raise AcquisitionDriftError(
            f"{path}: existing raw file differs from its acquisition manifest record; "
            "raw files are never replaced"
        )
    return AcquisitionRecord(
        url=url,
        path=path.as_posix(),
        size=digest.size_bytes,
        sha256=digest.sha256,
        retrieved_utc=_retrieved_utc(path) if prior is None else prior.retrieved_utc,
        upstream_md5=expected_md5,
    )


def _acquire_file(
    url: str,
    path: Path,
    prior: AcquisitionRecord | None,
    *,
    session: DownloadSession,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    validate: Callable[[Path], None] | None = None,
) -> AcquisitionRecord:
    """Verify an existing raw file locally, or fetch a missing one create-only.

    ``validate`` checks the content of the existing file after its digests match, or of the staged
    download before it becomes visible.
    """
    if not path.exists():
        return fetch_create_only(
            url,
            path,
            session=session,
            expected_md5=expected_md5,
            expected_sha256=expected_sha256,
            expected_size=expected_size,
            validate=validate,
        )
    record = _verified_existing(
        url,
        path,
        prior,
        expected_md5=expected_md5,
        expected_sha256=expected_sha256,
        expected_size=expected_size,
    )
    if validate is not None:
        validate(path)
    return record


def acquire_tcga_skcm(
    manifest: TcgaManifest,
    contract: ClinicalSnapshotContract,
    raw_dir: Path,
    *,
    session: DownloadSession,
) -> Path:
    """Acquire every frozen GDC file and the clinical snapshot, then write the manifest.

    Args:
        manifest: Frozen GDC file snapshot; each file keeps its GDC file name.
        contract: Audited clinical request and its frozen response SHA-256.
        raw_dir: ``data/raw/TCGA-SKCM``.
        session: Streaming client.

    Returns:
        Path: The written acquisition manifest.

    Raises:
        ValueError: If the audit contract drifts from the manifest (before any
            request) or the clinical response is incomplete or malformed (before
            it becomes visible).
        hrgaming.acquisition.AcquisitionIntegrityError: If a file differs from
            GDC's published size or MD5 or the response from its frozen SHA-256; the
            file never becomes visible.
        hrgaming.acquisition.AcquisitionDriftError: If an existing raw file
            differs from its frozen digest or its acquisition-manifest record
            (checked locally, without a request).
    """
    validate_clinical_snapshot_contract(manifest, contract)
    raw_dir = Path(raw_dir)
    destination = raw_dir / MANIFEST_NAME
    prior = read_manifest(destination) if destination.is_file() else {}
    records = [
        _acquire_file(
            gdc_file_url(manifest, record),
            raw_dir / record.file_name,
            prior.get(record.file_name),
            session=session,
            expected_md5=record.md5,
            expected_size=record.size_bytes,
        )
        for record in manifest.files
    ]
    records.append(
        _acquire_file(
            clinical_snapshot_url(manifest, contract),
            raw_dir / CLINICAL_FILE_NAME,
            prior.get(CLINICAL_FILE_NAME),
            session=session,
            expected_sha256=contract.response_sha256,
            validate=lambda path: _validate_clinical_snapshot(path, contract),
        )
    )
    write_manifest(records, destination)
    return destination


def _validate_clinical_snapshot(path: Path, contract: ClinicalSnapshotContract) -> None:
    load_clinical_snapshot(
        path, expected_sha256=contract.response_sha256, expected_cases=contract.expected_cases
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Acquire the frozen TCGA-SKCM files (Snakemake rule ``acquire_tcga_skcm``)."""
    import requests
    from loguru import logger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdc-manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    if args.manifest.name != MANIFEST_NAME:
        raise ValueError(f"manifest must be named {MANIFEST_NAME}")
    with rule_log(args):
        manifest = load_tcga_manifest(args.gdc_manifest)
        contract = load_validated_clinical_snapshot_contract(manifest, args.audit)
        with requests.Session() as session:
            written = acquire_tcga_skcm(manifest, contract, args.manifest.parent, session=session)
        records = read_manifest(written)
        logger.info(
            "TCGA-SKCM: {} files, {} bytes; GDC MD5 verified for {} assay files; "
            "clinical SHA-256 {}",
            len(records),
            sum(record.size for record in records.values()),
            len(manifest.files),
            records[CLINICAL_FILE_NAME].sha256,
        )


__all__ = [
    "CLINICAL_FILE_NAME",
    "ClinicalSnapshotContract",
    "acquire_tcga_skcm",
    "clinical_snapshot_url",
    "ensure_raw_file",
    "gdc_file_url",
    "load_clinical_snapshot",
    "load_clinical_snapshot_contract",
    "load_validated_clinical_snapshot_contract",
    "validate_clinical_snapshot_contract",
]


if __name__ == "__main__":
    main()
