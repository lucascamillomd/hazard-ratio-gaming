"""Create-only acquisition against a local HTTP server."""

from __future__ import annotations

import hashlib
import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
import requests

from hrgaming.acquisition import (
    AcquisitionDriftError,
    AcquisitionIntegrityError,
    fetch_create_only,
)


class _Payloads:
    """Mutable served bytes keyed by URL path."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}


@pytest.fixture
def server() -> Iterator[tuple[str, _Payloads]]:
    """Serve in-memory payloads from a loopback ``http.server``."""
    payloads = _Payloads()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = payloads.files.get(self.path)
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", payloads
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_new_file_is_recorded_with_its_identity(server, tmp_path):
    """The acquirer promotes a first download and records its URL, size, and SHA-256."""
    base, payloads = server
    payloads.files["/GSE1_series_matrix.txt.gz"] = b"matrix bytes"
    destination = tmp_path / "GSE1" / "GSE1_series_matrix.txt.gz"

    with requests.Session() as session:
        record = fetch_create_only(
            f"{base}/GSE1_series_matrix.txt.gz", destination, session=session
        )

    assert destination.read_bytes() == b"matrix bytes"
    assert record.url == f"{base}/GSE1_series_matrix.txt.gz"
    assert record.path == destination.as_posix()
    assert record.size == len(b"matrix bytes")
    assert record.sha256 == hashlib.sha256(b"matrix bytes").hexdigest()
    assert record.upstream_md5 is None
    assert record.retrieved_utc.endswith("Z")
    assert [path.name for path in destination.parent.iterdir()] == [destination.name]


def test_changed_upstream_bytes_raise_drift_and_keep_the_original(server, tmp_path):
    """Different upstream bytes fail and never replace the existing raw file."""
    base, payloads = server
    payloads.files["/a.txt"] = b"original"
    destination = tmp_path / "a.txt"
    with requests.Session() as session:
        fetch_create_only(f"{base}/a.txt", destination, session=session)
        payloads.files["/a.txt"] = b"changed upstream"
        with pytest.raises(AcquisitionDriftError, match=r"a\.txt"):
            fetch_create_only(f"{base}/a.txt", destination, session=session)

    assert destination.read_bytes() == b"original"
    assert [path.name for path in tmp_path.iterdir()] == ["a.txt"]


@pytest.mark.parametrize(
    ("expected", "match"),
    [
        pytest.param({"expected_md5": "0" * 32}, "MD5", id="md5"),
        pytest.param({"expected_sha256": "0" * 64}, "SHA-256", id="sha256"),
        pytest.param({"expected_size": 8}, "size", id="size"),
    ],
)
def test_digest_or_size_mismatch_raises_before_promotion(server, tmp_path, expected, match):
    """A published MD5, frozen SHA-256, or size the bytes do not match leaves no file."""
    base, payloads = server
    payloads.files["/a.txt"] = b"payload"
    with requests.Session() as session, pytest.raises(AcquisitionIntegrityError, match=match):
        fetch_create_only(f"{base}/a.txt", tmp_path / "a.txt", session=session, **expected)

    assert list(tmp_path.iterdir()) == []


def test_content_validation_failure_raises_before_promotion(server, tmp_path):
    """A caller's content check runs on the staged bytes; failing it leaves no file."""
    base, payloads = server
    payloads.files["/a.json"] = b"not json"
    seen: list[bytes] = []

    def reject(staged: Path) -> None:
        seen.append(staged.read_bytes())
        raise ValueError("structurally invalid")

    with requests.Session() as session, pytest.raises(ValueError, match="structurally invalid"):
        fetch_create_only(f"{base}/a.json", tmp_path / "a.json", session=session, validate=reject)

    assert seen == [b"not json"]
    assert list(tmp_path.iterdir()) == []
