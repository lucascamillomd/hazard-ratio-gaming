"""Shared builders for the acquisition, cohort-build, and scoring tests."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path

from hrgaming.acquisition import AcquisitionRecord, write_manifest


def record_acquisition(files: Iterable[Path], manifest: Path) -> Path:
    """Write ``manifest`` recording each file with its real size and SHA-256."""
    records = [
        AcquisitionRecord(
            "https://example.org/" + path.name,
            path.as_posix(),
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "2026-10-16T00:00:00Z",
            None,
        )
        for path in files
    ]
    write_manifest(records, manifest)
    return manifest


def log_arguments(log: Path | str, file_level: str = "DEBUG") -> list[str]:
    """Return the logging options that every rule entry point takes."""
    return ["--log", str(log), "--console-level", "WARNING", "--file-level", file_level]


def hub_snapshot(root: Path, repo_id: str, commit: str, filename: str) -> Path:
    """Return where the Hugging Face cache under ``root`` keeps ``filename`` at ``commit``."""
    owner, name = repo_id.split("/")
    return root / f"models--{owner}--{name}" / "snapshots" / commit / filename


def pin_snapshot(root: Path, repo_id: str, commit: str, filename: str, payload: bytes) -> Path:
    """Write ``payload`` into the fake Hub cache at its pinned commit."""
    path = hub_snapshot(root, repo_id, commit, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


class _GdcResponse:
    """Streamed body for one fake GDC request, delivered in two chunks."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        """Represent a successful response."""

    def iter_content(self, chunk_size: int) -> Sequence[bytes]:
        """Yield the body in two chunks."""
        assert chunk_size > 0
        return [self._body[:5], self._body[5:]]

    def close(self) -> None:
        """Do nothing, because the fake response holds no connection."""


class GdcSession:
    """GDC substitute serving one body per exact URL and recording every request."""

    def __init__(self, bodies: dict[str, bytes]) -> None:
        self.bodies = bodies
        self.urls: list[str] = []

    def get(self, url: str, *, stream: bool, timeout: tuple[float, float]) -> _GdcResponse:
        """Record the request and serve that URL's body."""
        assert stream
        self.urls.append(url)
        return _GdcResponse(self.bodies[url])
