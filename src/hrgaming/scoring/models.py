"""Pin and verify every Hugging Face file pyaging 0.6.2 loads for a clock.

pyaging resolves the files itself. With ``PYAGING_DATA_REVISION`` set to the configured revision,
``pyaging.utils._hf.download_clock_weights`` reads ``<clock>.pt`` from the per-clock repository
``pyaging/<clock>``. When that repository lacks the file, it falls back to
``lucascamillomd/pyaging-data`` at the same revision. A per-clock repository also yields its
``config.json``, and the tAge clocks read ``tage_gene_mapping.csv.gz`` from ``pyaging/tage``. The
files stay in the standard Hugging Face cache, never inside the repository.

``config/pyaging_models.json`` records each resolved repository, commit, file size and SHA-256 for
every pyaging clock (:func:`record_model_pins`).

pyaging model files are pickled ``torch.nn.Module`` objects, so loading one runs code.
:func:`verify_model_pins` therefore fetches every file by its pinned commit (never by tag), checks
its size and SHA-256, and returns the verified local paths. Scoring loads exactly those paths,
re-checks each with :func:`require_verified` immediately before reading it, and runs inside
:func:`hub_offline` so nothing is fetched between the check and the load.

Run as ``python -m hrgaming.scoring.models {record,verify} --analysis DIR --pins PATH``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from hrgaming.io import publish_bytes, resolved_destination, sha256_file
from hrgaming.paths import EXTERNAL

REVISION_VARIABLE = "PYAGING_DATA_REVISION"
# Every pyaging call names this directory because its ``dir`` default ("pyaging_data") is relative
# to the working directory and would write inside the repository. pyaging 0.6.2 keeps model files in
# the Hugging Face cache and uses ``dir`` only for example data. ``data/`` is git-ignored.
PYAGING_DIR = EXTERNAL / "pyaging"
TAGE_CLOCKS = frozenset({"tage", "tagemortality"})
TAGE_GENE_MAPPING = ("pyaging/tage", "tage_gene_mapping.csv.gz")


class ModelPinError(RuntimeError):
    """Raised when a resolved pyaging model file differs from ``config/pyaging_models.json``."""


@dataclass(frozen=True)
class VerifiedFile:
    """A pinned file at ``path``, fetched by its pinned commit and checked."""

    clock: str
    repo_id: str
    commit: str
    filename: str
    size: int
    sha256: str
    path: Path


# Maps each pyaging clock name to its verified files, in pin order.
VerifiedModels = Mapping[str, tuple[VerifiedFile, ...]]


def _hub() -> ModuleType:
    """Return pyaging's Hugging Face module, imported lazily because it is in the scoring extra."""
    return importlib.import_module("pyaging.utils._hf")


@contextmanager
def data_revision(revision: str) -> Generator[None]:
    """Set ``PYAGING_DATA_REVISION`` for the block, restoring the previous value."""
    previous = os.environ.get(REVISION_VARIABLE)
    os.environ[REVISION_VARIABLE] = revision
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(REVISION_VARIABLE, None)
        else:
            os.environ[REVISION_VARIABLE] = previous


def _cache_identity(path: Path) -> tuple[str, str]:
    """Return ``(repo_id, commit)`` from a Hub cache path ``models--o--r/snapshots/<sha>/f``."""
    parts = Path(path).parts
    try:
        position = len(parts) - 1 - parts[::-1].index("snapshots")
        repository, commit = parts[position - 1], parts[position + 1]
    except (ValueError, IndexError):
        raise ModelPinError(f"{path} is not a Hugging Face cache snapshot path") from None
    if not repository.startswith("models--") or len(commit) != 40:
        raise ModelPinError(f"{path} is not a Hugging Face cache snapshot path")
    owner, _, name = repository.removeprefix("models--").partition("--")
    return f"{owner}/{name}", commit


def _resolve_clock_files(clock: str, revision: str) -> list[tuple[str, str, str, Path]]:
    """Download one clock's files as pyaging does and return (repo, commit, name, path) for each."""
    hub = _hub()
    paths: list[Path] = []
    with data_revision(revision):
        weights = Path(hub.download_clock_weights(clock, str(PYAGING_DIR)))
        paths.append(weights)
        repository, _ = _cache_identity(weights)
        if repository == f"{hub.CLOCKS_OWNER}/{clock}":
            # pyaging fetches the per-clock config.json alongside the weights and
            # ignores its absence; it is pinned whenever pyaging would read it.
            try:
                paths.append(
                    Path(hub.download_hf_file("config.json", str(PYAGING_DIR), repo_id=repository))
                )
            except hub.PyAgingHubError:
                pass
        if clock in TAGE_CLOCKS:
            repo_id, filename = TAGE_GENE_MAPPING
            paths.append(Path(hub.download_hf_file(filename, str(PYAGING_DIR), repo_id=repo_id)))
    return [(*_cache_identity(path), path.name, path) for path in paths]


def _download_pinned(repo_id: str, filename: str, commit: str) -> Path:
    """Return the Hub cache path of ``filename`` at the immutable ``commit``."""
    hub = importlib.import_module("huggingface_hub")
    return Path(hub.hf_hub_download(repo_id=repo_id, filename=filename, revision=commit))


def _check_bytes(repo_id: str, filename: str, path: Path, size: int, sha256: str) -> None:
    observed_size = path.stat().st_size
    digest = sha256_file(path)
    if observed_size != size or digest != sha256:
        raise ModelPinError(
            f"{repo_id}/{filename}: size {observed_size} sha256 {digest}, "
            f"pinned size {size} sha256 {sha256}"
        )


def require_verified(file: VerifiedFile) -> Path:
    """Re-check a verified file's size and SHA-256 and return its path for loading.

    Raises:
        ModelPinError: If the file changed since verification. The message names the file.
    """
    _check_bytes(file.repo_id, file.filename, file.path, file.size, file.sha256)
    return file.path


def verified_file(models: VerifiedModels | None, clock: str, filename: str) -> VerifiedFile:
    """Return the verified ``filename`` of ``clock``.

    Raises:
        ModelPinError: If no verified pins were supplied or the file is not among them.
    """
    if models is None:
        raise ModelPinError(f"{clock}/{filename}: model files must be verified before loading")
    for file in models.get(clock, ()):
        if file.filename == filename:
            return file
    raise ModelPinError(f"{clock}/{filename} is not a verified pinned file")


@contextmanager
def hub_offline() -> Generator[None]:
    """Block every Hugging Face request inside the ``with`` block (``HF_HUB_OFFLINE``).

    ``huggingface_hub`` reads ``constants.HF_HUB_OFFLINE`` at import, so the function sets the
    module flag as well as the environment variable and restores both afterwards.
    """
    # Typed as Any because the scoring extra (huggingface_hub) is absent from the dev-only CI
    # environment.
    constants: Any = importlib.import_module("huggingface_hub.constants")
    previous_flag = constants.HF_HUB_OFFLINE
    previous_env = os.environ.get("HF_HUB_OFFLINE")
    constants.HF_HUB_OFFLINE = True
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        constants.HF_HUB_OFFLINE = previous_flag
        if previous_env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous_env


def record_model_pins(clock_names: Sequence[str], revision: str) -> dict:
    """Resolve and hash every file pyaging downloads for ``clock_names``.

    Args:
        clock_names: pyaging model names (``tage``, ``grimage2timp1``, ...).
        revision: ``PYAGING_DATA_REVISION`` value (``v0.5.7``).

    Returns:
        dict: ``{"pyaging_data_revision": revision, "clocks": {clock: [file]}}``
        where each file records ``repo_id``, ``commit``, ``filename``, ``size``,
        and ``sha256``.
    """
    clocks: dict[str, list[dict[str, Any]]] = {}
    for clock in dict.fromkeys(clock_names):
        clocks[clock] = [
            {
                "repo_id": repo_id,
                "commit": commit,
                "filename": filename,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for repo_id, commit, filename, path in _resolve_clock_files(clock, revision)
        ]
    return {"pyaging_data_revision": revision, "clocks": clocks}


def verify_model_pins(
    pins_path: Path, revision: str, *, clocks: Sequence[str] | None = None
) -> dict[str, tuple[VerifiedFile, ...]]:
    """Fetch every pinned file by its pinned commit and require identical bytes.

    Args:
        pins_path: ``config/pyaging_models.json``.
        revision: The configured ``PYAGING_DATA_REVISION``.
        clocks: pyaging model names to verify (every pinned clock when omitted).

    Returns:
        dict: The verified files of each pyaging clock, keyed by clock name. Load only these paths.

    Raises:
        ModelPinError: If the pins name another revision, a requested clock is not pinned, or a
            file's cache location, size, or SHA-256 differs. The message names the file.
    """
    pins = json.loads(Path(pins_path).read_text(encoding="utf-8"))
    if pins.get("pyaging_data_revision") != revision:
        raise ModelPinError(
            f"{pins_path} pins revision {pins.get('pyaging_data_revision')!r}, "
            f"scoring uses {revision!r}"
        )
    pinned: Mapping[str, list[dict[str, Any]]] = pins["clocks"]
    selected = tuple(pinned) if clocks is None else tuple(dict.fromkeys(clocks))
    unpinned = sorted(set(selected) - set(pinned))
    if unpinned:
        raise ModelPinError(f"pyaging clocks not pinned in {pins_path}: {unpinned}")
    return {
        clock: tuple(
            fetch_pinned(
                clock, row["repo_id"], row["commit"], row["filename"], row["size"], row["sha256"]
            )
            for row in pinned[clock]
        )
        for clock in selected
    }


def fetch_pinned(
    owner: str, repo_id: str, commit: str, filename: str, size: int, sha256: str
) -> VerifiedFile:
    """Fetch ``repo_id/filename`` at the immutable ``commit`` and require identical bytes.

    Args:
        owner: What the file belongs to (a pyaging clock, or ``cpgpt``).
        repo_id: Hugging Face repository.
        commit: Pinned 40-character commit, never a tag or branch.
        filename: Path inside the repository.
        size: Pinned size in bytes.
        sha256: Pinned SHA-256.

    Returns:
        VerifiedFile: The checked snapshot file. Load only this path.

    Raises:
        ModelPinError: If the cache location, size, or SHA-256 differs. The message names the file.
    """
    path = _download_pinned(repo_id, filename, commit)
    if _cache_identity(path) != (repo_id, commit) or not path.as_posix().endswith(
        f"/{commit}/{filename}"
    ):
        raise ModelPinError(f"{repo_id}/{filename}: resolved to {path}, not commit {commit}")
    _check_bytes(repo_id, filename, path, size, sha256)
    return VerifiedFile(owner, repo_id, commit, filename, size, sha256, path)


def write_model_pins(pins: Mapping[str, Any], path: Path) -> None:
    """Publish the pins as indented JSON in one transaction."""
    payload = (json.dumps(pins, indent=2) + "\n").encode("utf-8")
    publish_bytes({resolved_destination(path): payload})


def main(argv: Sequence[str] | None = None) -> None:
    """Record or verify the pins of every model the declared clocks need."""
    from hrgaming.configuration import load_analysis
    from hrgaming.scoring.pyaging import required_model_names

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify"))
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--pins", type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_analysis(args.analysis).pyaging
    names = required_model_names(config.scored_clocks, config)
    if args.action == "record":
        write_model_pins(record_model_pins(names, config.revision), args.pins)
    else:
        verify_model_pins(args.pins, config.revision, clocks=names)


if __name__ == "__main__":
    main()
