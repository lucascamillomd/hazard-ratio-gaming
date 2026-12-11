"""Build stage producers' provenance contexts, output records and manifest paths."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from hrgaming.configuration import EffectiveAnalysisConfig
from hrgaming.paths import ROOT
from hrgaming.processed_checkpoint import resolve_adopted_analysis_inputs
from hrgaming.stage_provenance import (
    InputIdentity,
    OutputPayload,
    StageBoundary,
    StageContext,
    analysis_config_input_identity,
    canonical_config_sha256,
    environment_identity,
    file_input_identity,
    repository_commit,
    validate_context_input_metadata,
)

_MEDIA_TYPES = {
    ".arrow": "application/vnd.apache.arrow.file",
    ".csv": "text/csv",
    ".feather": "application/vnd.apache.arrow.file",
    ".json": "application/json",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".tiff": "image/tiff",
}


def adopted_analysis_input_identities(root: Path = ROOT) -> tuple[InputIdentity, ...]:
    """Return the authenticated identities of the processed files adopted for frame readers."""
    repository = Path(root).resolve(strict=True)
    adoption = repository / "results/reports/processed_checkpoint_adoption.json"
    return resolve_adopted_analysis_inputs(repository, adoption)


def _regular_files(paths: Iterable[Path]) -> tuple[Path, ...]:
    """Expand the declared files and directories into a sorted set of regular files."""
    expanded: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_file():
            expanded.add(path)
            continue
        if path.is_dir():
            expanded.update(candidate for candidate in path.rglob("*") if candidate.is_file())
            continue
        raise ValueError(f"declared producer input does not exist: {path}")
    return tuple(sorted(expanded, key=lambda item: item.as_posix()))


def _loaded_repository_sources(root: Path) -> tuple[Path, ...]:
    """Return loaded ``hrgaming`` Python sources owned by this repository."""
    package_root = (root / "src/hrgaming").resolve()
    sources: set[Path] = set()
    for name, module in tuple(sys.modules.items()):
        if name != "hrgaming" and not name.startswith("hrgaming."):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            continue
        source = Path(module_file).resolve()
        if source.suffix == ".py" and source.is_relative_to(package_root):
            sources.add(source)
    return tuple(sorted(sources, key=lambda item: item.as_posix()))


def build_producer_context(
    stage_identifier: str,
    analysis: EffectiveAnalysisConfig,
    *,
    inputs: Iterable[Path],
    input_identities: Iterable[InputIdentity] = (),
    implementation_sources: Iterable[Path],
    package_names: Iterable[str] = ("hrgaming",),
    seed: int | None = None,
    randomness_scope: str = "deterministic",
    boundaries: Iterable[StageBoundary] = (),
    root: Path = ROOT,
) -> StageContext:
    """Build and authenticate a producer's stage context before it computes anything.

    The context records the identity of every declared input, implementation source,
    loaded ``hrgaming`` module and analysis configuration file.
    """
    supplied = tuple(input_identities)
    if any(not isinstance(identity, InputIdentity) for identity in supplied):
        raise TypeError("producer input identities must contain only InputIdentity records")
    paths = _regular_files(
        (
            *inputs,
            *implementation_sources,
            *_loaded_repository_sources(Path(root)),
        )
    )
    identities: dict[str, InputIdentity] = {identity.identifier: identity for identity in supplied}
    if len(identities) != len(supplied):
        raise ValueError("producer input identities contain a duplicate identifier")
    for config_identifier, config_sha256 in analysis.source_files.items():
        analysis_path = Path(root) / config_identifier
        existing_config = identities.get(config_identifier)
        if existing_config is None:
            config_identity = analysis_config_input_identity(analysis_path, analysis, root)
            identities[config_identity.identifier] = config_identity
            continue
        source = existing_config._authenticated_source
        if (
            source is None
            or source.path != analysis_path.absolute()
            or existing_config.sha256 != config_sha256
        ):
            raise ValueError("producer analysis configuration identity conflicts with preflight")
    resolved_root = Path(root).resolve()
    for path in paths:
        try:
            known_identifier = path.relative_to(resolved_root).as_posix()
        except ValueError:
            known_identifier = None
        if known_identifier in identities:
            continue
        identity = file_input_identity(path, root=root)
        existing = identities.get(identity.identifier)
        if existing is not None and existing != identity:
            raise ValueError(f"producer input identity conflicts with path: {path}")
        identities[identity.identifier] = identity
    context = StageContext(
        stage_identifier=stage_identifier,
        producing_git_commit=repository_commit(root),
        canonical_config_sha256=canonical_config_sha256(analysis),
        effective_config_sha256=analysis.effective_sha256,
        override_ledger=analysis.overrides,
        seed=seed,
        randomness_scope=randomness_scope,
        inputs=tuple(identities.values()),
        environment_identity=environment_identity(
            package_names,
            lockfile=Path(root) / "uv.lock",
            root=root,
        ),
        container_identity=None,
        boundaries=tuple(boundaries),
        repository_root=Path(root).resolve(strict=True),
    )
    if supplied:
        validate_context_input_metadata(context)
    return context


def output_payload(
    destination: Path,
    payload: bytes,
    *,
    schema_identifier: str | None = None,
) -> OutputPayload:
    """Build one output record whose media type and reopen check follow the file suffix."""
    destination = Path(os.path.abspath(destination))
    if type(payload) is not bytes:
        raise TypeError("producer output payload must be exact bytes")
    suffix = destination.suffix.lower()
    try:
        media_type = _MEDIA_TYPES[suffix]
    except KeyError as error:
        raise ValueError(f"producer output has unsupported suffix: {destination}") from error

    def validate(candidate: bytes) -> None:
        if type(candidate) is not bytes or not candidate:
            raise ValueError("producer output must reopen as nonempty exact bytes")
        if suffix == ".json":
            json.loads(candidate.decode("utf-8"))
        elif suffix == ".md" and not candidate.decode("utf-8").strip():
            raise ValueError("Markdown output must contain text")
        elif suffix == ".svg" and b"<svg" not in candidate[:2048]:
            raise ValueError("SVG output signature drift")
        elif suffix == ".pdf" and not candidate.startswith(b"%PDF"):
            raise ValueError("PDF output signature drift")
        elif suffix == ".png" and not candidate.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("PNG output signature drift")
        elif suffix == ".tiff" and not candidate.startswith((b"II*\x00", b"MM\x00*")):
            raise ValueError("TIFF output signature drift")

    return OutputPayload(
        destination,
        payload,
        media_type,
        schema_identifier=schema_identifier,
        validator=validate,
    )


def output_payloads(
    payloads: Mapping[Path, bytes],
    *,
    schema_identifiers: Mapping[Path, str] | None = None,
) -> tuple[OutputPayload, ...]:
    """Build an output record for each destination and its payload."""
    schemas = schema_identifiers or {}
    return tuple(
        output_payload(path, payload, schema_identifier=schemas.get(path))
        for path, payload in payloads.items()
    )


def scoped_manifest_path(
    canonical_manifest: Path,
    *,
    output_root: Path,
    canonical_output_root: Path,
    output_is_file: bool = False,
) -> Path:
    """Return the path where a producer writes its manifest.

    A run that writes to the canonical output root uses ``canonical_manifest``. A run
    redirected elsewhere writes the manifest beside its outputs.
    """
    canonical_manifest = Path(os.path.abspath(canonical_manifest))
    output_root = Path(os.path.abspath(output_root))
    canonical_output_root = Path(os.path.abspath(canonical_output_root))
    if not output_is_file and output_root.is_file():
        raise ValueError(f"producer output root must be a directory: {output_root}")
    if output_root == canonical_output_root:
        return canonical_manifest
    if output_is_file:
        return output_root.with_name(f"{output_root.stem}.{canonical_manifest.name}")
    return output_root / canonical_manifest.name


__all__ = [
    "adopted_analysis_input_identities",
    "build_producer_context",
    "output_payload",
    "output_payloads",
    "scoped_manifest_path",
]
