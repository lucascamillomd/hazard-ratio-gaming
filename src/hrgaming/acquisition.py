"""Download public source files into ``data/raw/<dataset>/`` without replacing existing files.

The module streams every file to a temporary file in the same directory. It checks
the file against the upstream MD5 when the source publishes one, or against a
frozen SHA-256 when a snapshot fixes one. It then exposes the file with a hard
link, which cannot replace an existing file. The module never opens an existing
destination for writing. A rerun downloads the source again and either confirms
identical bytes or raises :class:`AcquisitionDriftError`. Each dataset's
acquisition manifest records the URL, retrieval time, size and SHA-256 of every file.

Run ``python -m hrgaming.acquisition`` to acquire one dataset's configured URLs
(``--url``) or downloads pinned by name, size and SHA-256 (``--pinned``) and write
its manifest. The Snakemake ``acquire_*`` rules call this entry point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Protocol
from urllib.parse import unquote, urlsplit

from hrgaming.data_contracts import PinnedDownload
from hrgaming.io import publish_bytes, resolved_destination, sha256_file
from hrgaming.paths import require_not_merge_owned
from hrgaming.rule_logging import add_log_arguments, rule_log

_CHUNK_BYTES = 1024 * 1024
_REQUEST_TIMEOUT = (30.0, 600.0)
MANIFEST_NAME = "acquisition_manifest.json"
# A server may close a pooled keep-alive connection between requests. GDC does
# this partway through its 948 files, so _download retries such a request from
# the start.
_DOWNLOAD_ATTEMPTS = 5
_RETRY_BACKOFF_SECONDS = 5.0


class AcquisitionDriftError(ValueError):
    """Raised when an existing raw file differs from the bytes the source serves."""


class AcquisitionIntegrityError(ValueError):
    """Raised when downloaded bytes differ from the published size or digest."""


class _Response(Protocol):
    """Subset of ``requests.Response`` used for streamed downloads."""

    def raise_for_status(self) -> None:
        """Raise for a non-success response."""

    def iter_content(self, chunk_size: int) -> Iterable[bytes]:
        """Yield response-body chunks."""

    def close(self) -> None:
        """Release the connection."""


class DownloadSession(Protocol):
    """Streaming session interface that ``requests.Session`` satisfies."""

    def get(self, url: str, *, stream: bool, timeout: tuple[float, float]) -> _Response:
        """Issue one streamed GET request."""


@dataclass(frozen=True)
class AcquisitionRecord:
    """Identity of one acquired raw file.

    ``retrieved_utc`` is the destination's modification time. This module
    creates each file once and never rewrites it, so a rerun that confirms
    identical bytes reproduces the same record.
    """

    url: str
    path: str
    size: int
    sha256: str
    retrieved_utc: str
    upstream_md5: str | None


def _validated_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError(f"acquisition URL must be an absolute http(s) URL: {url!r}")
    if parts.username is not None or parts.password is not None:
        raise ValueError("acquisition URL must not contain credentials")
    return url


def url_file_name(url: str) -> str:
    """Return the final path segment of ``url`` as a safe local file name."""
    name = PurePosixPath(unquote(urlsplit(_validated_url(url)).path)).name
    if not name or name in {".", ".."} or "\\" in name:
        raise ValueError(f"acquisition URL has no usable file name: {url!r}")
    return name


def _local_name(name: str) -> str:
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"pinned download name is not a plain file name: {name!r}")
    return name


def _stage(response: _Response, destination: Path) -> tuple[Path, int, str, str]:
    """Stream a response to a temporary file beside ``destination``.

    Returns the temporary path, the byte count, the MD5 and the SHA-256.
    """
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    md5, sha256, size = hashlib.md5(), hashlib.sha256(), 0
    try:
        with os.fdopen(descriptor, "wb") as stream:
            for chunk in response.iter_content(chunk_size=_CHUNK_BYTES):
                if chunk:
                    stream.write(chunk)
                    md5.update(chunk)
                    sha256.update(chunk)
                    size += len(chunk)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary, size, md5.hexdigest(), sha256.hexdigest()


def _download(session: DownloadSession, url: str, destination: Path) -> tuple[Path, int, str, str]:
    """Download and stage ``url``, retrying a dropped connection but not an HTTP error."""
    import requests

    transient = (requests.ConnectionError, requests.exceptions.ChunkedEncodingError)
    for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
        try:
            response = session.get(url, stream=True, timeout=_REQUEST_TIMEOUT)
            try:
                response.raise_for_status()
                return _stage(response, destination)
            finally:
                response.close()
        except transient:
            if attempt == _DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(_RETRY_BACKOFF_SECONDS * attempt)
    raise AssertionError("unreachable")


def _retrieved_utc(path: Path) -> str:
    stamp = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).replace(microsecond=0)
    return stamp.isoformat().replace("+00:00", "Z")


def fetch_create_only(
    url: str,
    destination: Path,
    *,
    session: DownloadSession,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    validate: Callable[[Path], None] | None = None,
) -> AcquisitionRecord:
    """Download ``url`` to ``destination`` without ever replacing existing bytes.

    Every check below runs on the staged file before it becomes visible.

    Args:
        url: Absolute http(s) source URL.
        destination: Raw file path. The function creates its parent if needed.
        session: Streaming client compatible with ``requests.Session``.
        expected_md5: Lowercase MD5 that the upstream source publishes.
        expected_sha256: Lowercase SHA-256 of a frozen snapshot.
        expected_size: Byte count that the upstream source publishes.
        validate: Content check called with the staged file. If it raises, no
            file is left behind.

    Returns:
        AcquisitionRecord: Identity of the new or confirmed existing file.

    Raises:
        AcquisitionIntegrityError: If the bytes differ from ``expected_size``,
            ``expected_md5``, or ``expected_sha256``.
        AcquisitionDriftError: If ``destination`` exists with different bytes.
        requests.HTTPError: If the source answers with an error status.
        requests.ConnectionError: If the connection drops on all
            ``_DOWNLOAD_ATTEMPTS`` attempts.
    """
    _validated_url(url)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged, size, md5, sha256 = _download(session, url, destination)
    try:
        if expected_size is not None and size != expected_size:
            raise AcquisitionIntegrityError(
                f"{destination.name}: upstream size {expected_size} differs from downloaded {size}"
            )
        if expected_md5 is not None and md5 != expected_md5:
            raise AcquisitionIntegrityError(
                f"{destination.name}: upstream MD5 {expected_md5} differs from downloaded {md5}"
            )
        if expected_sha256 is not None and sha256 != expected_sha256:
            raise AcquisitionIntegrityError(
                f"{destination.name}: frozen SHA-256 {expected_sha256} differs from "
                f"downloaded {sha256}"
            )
        if validate is not None:
            validate(staged)
        require_not_merge_owned(destination)
        try:
            os.link(staged, destination)
        except FileExistsError:
            existing = sha256_file(destination)
            if existing != sha256:
                raise AcquisitionDriftError(
                    f"{destination}: existing SHA-256 {existing} differs from the source's "
                    f"current bytes {sha256}; raw files are never replaced"
                ) from None
        else:
            directory = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        staged.unlink(missing_ok=True)
    return AcquisitionRecord(
        url=url,
        path=destination.as_posix(),
        size=size,
        sha256=sha256,
        retrieved_utc=_retrieved_utc(destination),
        upstream_md5=expected_md5,
    )


def write_manifest(records: Sequence[AcquisitionRecord], path: Path) -> None:
    """Publish a dataset's acquisition manifest transactionally.

    Args:
        records: Identities of files stored below the manifest's directory.
        path: Manifest destination, normally ``data/raw/<dataset>/acquisition_manifest.json``.

    Raises:
        ValueError: If a record lies outside the manifest's directory or two
            records name the same file.
    """
    path = resolved_destination(path)
    root = path.parent
    rows: list[Mapping[str, object]] = []
    for record in records:
        resolved = Path(record.path).resolve()
        if not resolved.is_relative_to(root) or resolved == root:
            raise ValueError(f"acquired file {record.path} lies outside {path.parent}")
        rows.append({**asdict(record), "path": resolved.relative_to(root).as_posix()})
    rows.sort(key=lambda row: str(row["path"]))
    names = [row["path"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("acquisition manifest names one file more than once")
    document = {"schema_version": 1, "files": rows}
    payload = (json.dumps(document, indent=2, sort_keys=False) + "\n").encode("utf-8")
    publish_bytes({path: payload})


def read_manifest(path: Path) -> dict[str, AcquisitionRecord]:
    """Return manifest records keyed by file name relative to the manifest."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError(f"{path}: unsupported acquisition manifest")
    return {row["path"]: AcquisitionRecord(**row) for row in document["files"]}


def verified_inputs(manifest: Path, names: Sequence[str]) -> list[Path]:
    """Return raw files listed in the manifest after checking each SHA-256.

    Args:
        manifest: A dataset's acquisition manifest.
        names: File names relative to the manifest's directory.

    Returns:
        list[Path]: The files, in ``names`` order.

    Raises:
        ValueError: If a file is not recorded in the manifest or its bytes differ
            from the recorded SHA-256.
    """
    records = read_manifest(manifest)
    paths = []
    for name in names:
        record = records.get(name)
        path = Path(manifest).parent / name
        if record is None:
            raise ValueError(f"{name} is not recorded in {manifest}")
        if sha256_file(path) != record.sha256:
            raise ValueError(f"{path}: SHA-256 differs from its acquisition manifest")
        paths.append(path)
    return paths


def acquire(urls: Sequence[str], raw_dir: Path, *, session: DownloadSession) -> Path:
    """Acquire every URL into ``raw_dir``, write the manifest and return its path.

    Args:
        urls: Source URLs. Each file takes its name from the final path segment
            of its URL.
        raw_dir: ``data/raw/<dataset>`` directory.
        session: Streaming client.
    """
    if not urls:
        raise ValueError("acquisition requires at least one URL")
    raw_dir = Path(raw_dir)
    records = [
        fetch_create_only(url, raw_dir / url_file_name(url), session=session) for url in urls
    ]
    manifest = raw_dir / MANIFEST_NAME
    write_manifest(records, manifest)
    return manifest


def acquire_pinned(
    downloads: Sequence[PinnedDownload], raw_dir: Path, *, session: DownloadSession
) -> Path:
    """Acquire each pinned download into ``raw_dir`` under its registry name.

    The function checks every file against its pinned size and SHA-256 before the
    file becomes visible, so a mismatch leaves neither that file nor the manifest.
    It returns the path of the written manifest.

    Args:
        downloads: Pinned sources. Each local name must be unique.
        raw_dir: ``data/raw/<dataset>`` directory.
        session: Streaming client.

    Raises:
        ValueError: If no download is given or two share a local name.
        AcquisitionIntegrityError: If a file's size or SHA-256 differs from its pin.
    """
    if not downloads:
        raise ValueError("acquisition requires at least one download")
    names = [download.name for download in downloads]
    if len(set(names)) != len(names):
        raise ValueError("pinned downloads name one file more than once")
    raw_dir = Path(raw_dir)
    records = [
        fetch_create_only(
            download.url,
            raw_dir / _local_name(download.name),
            session=session,
            expected_sha256=download.sha256,
            expected_size=download.size,
        )
        for download in downloads
    ]
    manifest = raw_dir / MANIFEST_NAME
    write_manifest(records, manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    """Acquire one dataset's URLs or pinned downloads for a Snakemake ``acquire_*`` rule."""
    import requests
    from loguru import logger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--url", action="append")
    sources.add_argument(
        "--pinned",
        action="append",
        nargs=4,
        metavar=("NAME", "URL", "SHA256", "SIZE"),
        help="download URL as local NAME, verified against SHA256 and byte SIZE",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    if args.manifest.name != MANIFEST_NAME:
        raise ValueError(f"manifest must be named {MANIFEST_NAME}")
    with rule_log(args):
        with requests.Session() as session:
            if args.pinned:
                pinned = [
                    PinnedDownload(name, url, sha256, int(size))
                    for name, url, sha256, size in args.pinned
                ]
                manifest = acquire_pinned(pinned, args.manifest.parent, session=session)
            else:
                manifest = acquire(args.url, args.manifest.parent, session=session)
        for name, record in read_manifest(manifest).items():
            logger.info("{} {} {} bytes sha256={}", args.dataset, name, record.size, record.sha256)


if __name__ == "__main__":
    main()
