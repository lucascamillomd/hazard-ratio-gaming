"""Deterministic provenance envelopes for transactional stage publication."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import stat
import subprocess
from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias, cast

from hrgaming.credential_safety import is_sensitive_key_name
from hrgaming.io import publish_bytes, sha256_file
from hrgaming.paths import ROOT, require_not_merge_owned

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
_STAGE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*")
_TIMESTAMP_PATTERN = re.compile(
    r"(?<!\d)(?:19|20)\d{2}(?:(?:[-_.]\d{2}){2}|\d{4})"
    r"(?:[T_ -]\d{2}(?::|-)?\d{2}(?:(?::|-)?\d{2})?)?(?!\d)"
)
_ACCESSION_STEM_PATTERN = re.compile(
    r"(?:GSE|GSM|GPL|SRR|SRX|SRS|SRP|ERR|ERX|ERS|ERP|DRR|DRX|DRS|DRP|"
    r"SAMN|SAMEA|SAMD|PRJNA|PRJEB|PRJDB)\d+"
)
_URL_USERINFO_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^/@\s]+@")
_BEARER_PATTERN = re.compile(r"(?i)^bearer\s+\S")
_BASIC_PATTERN = re.compile(r"(?i)^basic\s+([A-Za-z0-9+/]+={0,2})$")
_SECRET_PREFIX_PATTERN = re.compile(
    r"(?i)^(?:sk[-_](?:live[-_]|test[-_])?[A-Za-z0-9_-]{8,}|"
    r"[pr]k_live_[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{12,}|"
    r"github_pat_[A-Za-z0-9_]{8,}|glpat-[A-Za-z0-9_-]{8,}|"
    r"hf_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{8,}|"
    r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})"
)
_BOUNDARY_KINDS = frozenset({"manual", "nondeterministic", "external", "unavailable"})
_RANDOMNESS_SCOPES = frozenset({"deterministic", "seeded", "nondeterministic"})
_OVERRIDE_FIELDS = frozenset({"section", "field", "configured_value", "effective_value", "source"})

JsonScalar: TypeAlias = str | int | float | bool | None
FrozenJson: TypeAlias = JsonScalar | tuple["FrozenJson", ...] | Mapping[str, "FrozenJson"]


class EffectiveConfiguration(Protocol):
    """Interface of the immutable analysis configuration that a stage envelope needs."""

    @property
    def effective_sha256(self) -> str:
        """Return the effective scientific-value hash."""

    @property
    def overrides(self) -> tuple[Mapping[str, object], ...]:
        """Return the immutable override ledger."""

    def canonical_json(self) -> str:
        """Return deterministic JSON for the effective scientific values."""


class SourceConfiguration(Protocol):
    """The loader provenance needed to authenticate the configuration's source files."""

    @property
    def source_files(self) -> Mapping[str, str]:
        """Return each concern file's SHA-256 recorded when the configuration was loaded."""


def sha256_bytes(payload: bytes) -> str:
    """Return the lowercase hex SHA-256 of ``payload``, which must be exactly ``bytes``."""
    if type(payload) is not bytes:
        raise TypeError("SHA-256 payload must be exact bytes")
    return hashlib.sha256(payload).hexdigest()


def canonical_config_sha256(analysis: EffectiveConfiguration) -> str:
    """Recover the configured scientific-value hash from an effective ledger."""
    try:
        values = json.loads(analysis.canonical_json())
        for entry in analysis.overrides:
            section = cast(str, entry["section"])
            field = cast(str, entry["field"])
            values[section][field] = entry["configured_value"]
        payload = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except Exception as error:
        raise ValueError("effective configuration cannot reconstruct canonical identity") from error
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def repository_commit(root: Path = ROOT) -> str:
    """Return the full 40-character Git commit at ``root``."""
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    commit = completed.stdout.strip()
    if len(commit) != 40:
        raise ValueError("scoring provenance could not resolve an exact Git commit")
    return commit


def recorded_path(path: Path, root: Path) -> str:
    """Return the repository-relative or absolute recorded path."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(root.resolve()))
    except ValueError:
        return str(resolved)


def mapping_sha256(values: Mapping[str, str]) -> str:
    """Return the canonical identity of a string mapping."""
    payload = json.dumps(dict(values), sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(payload)


def environment_identity(
    package_names: Iterable[str], *, lockfile: Path | None = None, root: Path = ROOT
) -> Mapping[str, FrozenJson]:
    """Build a frozen identity of the Python version, package versions and optional lock file."""
    packages = {name: importlib.metadata.version(name) for name in sorted(set(package_names))}
    identity: dict[str, object] = {
        "python_version": platform.python_version(),
        "package_versions": packages,
    }
    if lockfile is not None:
        identity["lockfile"] = {
            "path": recorded_path(lockfile, root),
            "sha256": sha256_file(lockfile),
        }
    return cast(Mapping[str, FrozenJson], _freeze_json(identity, field="environment identity"))


@dataclass(frozen=True)
class _AuthenticatedFileSource:
    """Private filesystem binding for a file-backed input identity."""

    path: Path
    device: int
    inode: int
    mode: int
    size_bytes: int
    mtime_ns: int
    ctime_ns: int
    sha256: str
    identifier: str | None = None


def _measure_file_source(path: Path) -> _AuthenticatedFileSource:
    """Authenticate one path through one no-follow descriptor and one hash pass."""
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    descriptor: int | None = None
    try:
        descriptor = os.open(path, flags)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("stage input must be a regular file")
        digest = hashlib.sha256()
        while chunk := os.read(descriptor, 1024 * 1024):
            digest.update(chunk)
        after = os.fstat(descriptor)
        measured = (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        if measured != (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError("stage input changed while its identity was measured")
        path_status = path.stat(follow_symlinks=False)
        if (path_status.st_dev, path_status.st_ino, path_status.st_mode) != measured[:3]:
            raise ValueError("stage input path changed while its identity was measured")
    except (OSError, ValueError) as error:
        raise ValueError(f"stage input cannot be authenticated: {path}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return _AuthenticatedFileSource(
        path=path,
        device=before.st_dev,
        inode=before.st_ino,
        mode=before.st_mode,
        size_bytes=before.st_size,
        mtime_ns=before.st_mtime_ns,
        ctime_ns=before.st_ctime_ns,
        sha256=digest.hexdigest(),
    )


def file_input_identity(
    path: Path,
    *,
    root: Path = ROOT,
    role: str | None = None,
    media_type: str | None = None,
) -> InputIdentity:
    """Measure one required regular-file input as a logical stage identity.

    Args:
        path: Existing regular file consumed by the stage.
        root: Repository root used to form a canonical logical identifier.
        role: Optional scientific or implementation role.
        media_type: Optional durable media-type declaration.

    Returns:
        The input's path, digest and size in bytes.

    Raises:
        ValueError: If the file is absent or is not a regular file.
    """
    try:
        logical_root = Path(root).resolve(strict=True)
        raw = Path(path)
        lexical_root = Path(root).absolute()
        lexical = raw.absolute()
        source = _measure_file_source(lexical)
        try:
            identifier = lexical.relative_to(lexical_root).as_posix()
        except ValueError:
            alias_relative: Path | None = None
            for parent in lexical.parents:
                if parent.resolve(strict=True) == logical_root:
                    alias_relative = lexical.relative_to(parent)
                    break
            if alias_relative is not None:
                identifier = alias_relative.as_posix()
            else:
                logical = raw.parent.resolve(strict=True) / raw.name
                try:
                    identifier = logical.relative_to(logical_root).as_posix()
                except ValueError:
                    identifier = f"external-input/{source.sha256}/{logical.name}"
        source = replace(source, identifier=identifier)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"stage input cannot be resolved: {path}") from error
    return InputIdentity(
        identifier,
        source.sha256,
        source.size_bytes,
        role,
        media_type,
        _authenticated_source=source,
    )


def analysis_config_input_identity(
    path: Path, analysis: SourceConfiguration, root: Path = ROOT
) -> InputIdentity:
    """Bind one analysis concern file to the SHA-256 the configuration loader recorded."""
    identity = file_input_identity(path, root=root)
    try:
        source_sha256 = _sha256(
            analysis.source_files[identity.identifier],
            field="analysis configuration source SHA-256",
        )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"analysis configuration has no valid source SHA-256 for {identity.identifier}"
        ) from error
    if identity.sha256 != source_sha256:
        raise ValueError(
            f"analysis configuration file {identity.identifier} differs from loader source SHA-256"
        )
    return identity


def _nonblank(value: object, *, field: str) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a nonblank trimmed string")
    return value


def _sha256(value: object, *, field: str) -> str:
    if type(value) is not str or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be an exact lowercase SHA-256")
    return value


def _freeze_json(value: object, *, field: str) -> FrozenJson:
    if type(value) is str:
        if (
            _URL_USERINFO_PATTERN.search(value)
            or _contains_authorization_value(value)
            or _SECRET_PREFIX_PATTERN.search(value)
        ):
            raise ValueError(f"{field} contains credential-like material")
        return value
    if value is None or type(value) is bool:
        return cast(JsonScalar, value)
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{field} must not contain nonfinite numbers")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, FrozenJson] = {}
        try:
            items = list(value.items())
        except Exception as error:
            raise ValueError(f"{field} mapping could not be read safely") from error
        if any(type(key) is not str or not key for key, _ in items):
            raise ValueError(f"{field} mapping keys must be nonempty strings")
        for raw_key, item in sorted(items, key=lambda pair: cast(str, pair[0])):
            key = cast(str, raw_key)
            item_field = f"{field}.{key}"
            if is_sensitive_key_name(key):
                raise ValueError(f"{item_field} is a prohibited credential field")
            frozen[key] = _freeze_json(item, field=item_field)
        return MappingProxyType(frozen)
    if isinstance(value, (tuple, list)):
        return tuple(
            _freeze_json(item, field=f"{field}[{index}]") for index, item in enumerate(value)
        )
    raise ValueError(f"{field} contains a non-JSON value of type {type(value).__name__}")


def _contains_authorization_value(value: str) -> bool:
    """Recognize a Bearer token or a valid Basic user/password credential in ``value``."""
    comparison = value.strip()
    if _BEARER_PATTERN.search(comparison):
        return True
    matched = _BASIC_PATTERN.fullmatch(comparison)
    if matched is None:
        return False
    try:
        decoded = b64decode(matched.group(1), validate=True)
    except (Base64Error, ValueError):
        return False
    return b":" in decoded


def _plain_json(value: FrozenJson) -> object:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[str, FrozenJson], value)
        return {key: _plain_json(item) for key, item in mapping.items()}
    if isinstance(value, tuple):
        return [_plain_json(item) for item in value]
    return value


@dataclass(frozen=True)
class StageBoundary:
    """One declared manual, external, unavailable, or nondeterministic stage boundary."""

    kind: str
    description: str
    limits_reproduction: bool

    def __post_init__(self) -> None:
        """Validate the boundary kind against the closed vocabulary and require a description."""
        if type(self.kind) is not str or self.kind not in _BOUNDARY_KINDS:
            raise ValueError(f"stage boundary kind must be one of {tuple(sorted(_BOUNDARY_KINDS))}")
        _nonblank(self.description, field=f"{self.kind} boundary description")
        if type(self.limits_reproduction) is not bool:
            raise TypeError("stage boundary limits_reproduction must be an exact bool")
        if self.kind == "nondeterministic" and not self.limits_reproduction:
            raise ValueError("nondeterministic boundary limits_reproduction must be True")


@dataclass(frozen=True)
class InputIdentity:
    """Identity (identifier, digest and size) of one declared stage input."""

    identifier: str
    sha256: str
    size_bytes: int
    role: str | None = None
    media_type: str | None = None
    _authenticated_source: _AuthenticatedFileSource | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate logical naming, digest, size, and optional declarations."""
        identifier = _nonblank(self.identifier, field="input identifier")
        if Path(identifier).is_absolute():
            raise ValueError(f"input {identifier!r} identifier must be repository-relative/logical")
        parts = identifier.split("/")
        if "\\" in identifier or any(part in {"", ".", ".."} for part in parts):
            raise ValueError(
                f"input {identifier!r} identifier must use canonical POSIX logical syntax"
            )
        _sha256(self.sha256, field=f"input {identifier!r} SHA-256")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ValueError(f"input {identifier!r} size_bytes must be an exact nonnegative int")
        if self.role is not None:
            _nonblank(self.role, field=f"input {identifier!r} role")
        if self.media_type is not None:
            _nonblank(self.media_type, field=f"input {identifier!r} media type")
        if self._authenticated_source is not None and not isinstance(
            self._authenticated_source, _AuthenticatedFileSource
        ):
            raise TypeError(f"input {identifier!r} authenticated source is invalid")
        if self._authenticated_source is not None and (
            self._authenticated_source.identifier != identifier
            or self._authenticated_source.sha256 != self.sha256
            or self._authenticated_source.size_bytes != self.size_bytes
        ):
            raise ValueError(f"input {identifier!r} authenticated binding differs from fields")

    @property
    def source_kind(self) -> Literal["file", "logical"]:
        """Distinguish authenticated files from explicit logical non-file inputs."""
        return "file" if self._authenticated_source is not None else "logical"


@dataclass(frozen=True)
class OutputPayload:
    """Serialized bytes of one output and the contract they must meet before publication."""

    destination: Path
    payload: bytes
    media_type: str
    schema_identifier: str | None = None
    validator: Callable[[bytes], object] | None = None

    def __post_init__(self) -> None:
        """Reject mutable bytes, invalid paths, and non-callable validators."""
        if not isinstance(self.destination, Path):
            raise TypeError("output destination must be pathlib.Path")
        if type(self.payload) is not bytes:
            raise TypeError(f"output {self.destination} payload must be exact bytes")
        _nonblank(self.media_type, field=f"output {self.destination} media type")
        if self.schema_identifier is not None:
            _nonblank(self.schema_identifier, field=f"output {self.destination} schema identifier")
        if self.validator is not None and not callable(self.validator):
            raise TypeError(f"output {self.destination} validator must be callable")


@dataclass(frozen=True)
class PublishedOutput:
    """Identity of one output a stage has already published (measured from disk)."""

    destination: Path
    sha256: str
    size_bytes: int
    media_type: str
    schema_identifier: str | None = None

    def __post_init__(self) -> None:
        """Validate the destination, digest, size, and declarations."""
        if not isinstance(self.destination, Path) or not self.destination.is_absolute():
            raise TypeError("published output destination must be an absolute pathlib.Path")
        _sha256(self.sha256, field=f"output {self.destination} SHA-256")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ValueError(f"output {self.destination} size_bytes must be a nonnegative int")
        _nonblank(self.media_type, field=f"output {self.destination} media type")
        if self.schema_identifier is not None:
            _nonblank(self.schema_identifier, field=f"output {self.destination} schema identifier")


def published_output(path: Path, media_type: str) -> PublishedOutput:
    """Measure one published regular file (streamed, no-follow) as an output identity."""
    destination = Path(os.path.abspath(path))
    source = _measure_file_source(destination)
    return PublishedOutput(destination, source.sha256, source.size_bytes, media_type)


@dataclass(frozen=True)
class StageContext:
    """Validated immutable context bound to every output in one stage transaction."""

    stage_identifier: str
    producing_git_commit: str
    canonical_config_sha256: str
    effective_config_sha256: str
    override_ledger: tuple[Mapping[str, object], ...]
    seed: int | None
    randomness_scope: str
    inputs: tuple[InputIdentity, ...]
    environment_identity: Mapping[str, object]
    container_identity: Mapping[str, object] | None
    boundaries: tuple[StageBoundary, ...]
    repository_root: Path | None = None
    configuration_snapshot: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        """Validate exact types and freeze every nested caller-owned alias."""
        stage = _nonblank(self.stage_identifier, field="stage identifier")
        if _STAGE_PATTERN.fullmatch(stage) is None:
            raise ValueError("stage identifier contains unsupported characters")
        if (
            type(self.producing_git_commit) is not str
            or _COMMIT_PATTERN.fullmatch(self.producing_git_commit) is None
        ):
            raise ValueError(f"stage {stage} producing commit must be exact lowercase 40-hex")
        _sha256(self.canonical_config_sha256, field=f"stage {stage} canonical config hash")
        _sha256(self.effective_config_sha256, field=f"stage {stage} effective config hash")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError(f"stage {stage} seed must be an exact nonnegative int or None")
        if (
            type(self.randomness_scope) is not str
            or self.randomness_scope not in _RANDOMNESS_SCOPES
        ):
            raise ValueError(
                f"stage {stage} randomness scope must be one of {tuple(sorted(_RANDOMNESS_SCOPES))}"
            )
        if self.randomness_scope == "seeded" and self.seed is None:
            raise ValueError(f"stage {stage} seeded randomness requires a seed")

        if self.repository_root is not None:
            if not isinstance(self.repository_root, Path):
                raise TypeError(f"stage {stage} repository root must be pathlib.Path or None")
            try:
                repository_root = self.repository_root.resolve(strict=True)
            except (OSError, RuntimeError, ValueError) as error:
                raise ValueError(f"stage {stage} repository root must exist") from error
            if repository_root != self.repository_root or not repository_root.is_dir():
                raise ValueError(
                    f"stage {stage} repository root must be a canonical absolute directory"
                )
            object.__setattr__(self, "repository_root", repository_root)

        if not isinstance(self.inputs, (tuple, list)) or any(
            not isinstance(item, InputIdentity) for item in self.inputs
        ):
            raise TypeError(f"stage {stage} inputs must contain only InputIdentity records")
        inputs = tuple(sorted(self.inputs, key=lambda item: item.identifier))
        identifiers = [item.identifier for item in inputs]
        duplicates = sorted({item for item in identifiers if identifiers.count(item) > 1})
        if duplicates:
            raise ValueError(f"stage {stage} duplicate input identifier: {duplicates[0]}")
        object.__setattr__(self, "inputs", inputs)

        if not isinstance(self.boundaries, (tuple, list)) or any(
            not isinstance(item, StageBoundary) for item in self.boundaries
        ):
            raise TypeError(f"stage {stage} boundaries must contain only StageBoundary records")
        boundaries = tuple(sorted(self.boundaries, key=lambda item: (item.kind, item.description)))
        object.__setattr__(self, "boundaries", boundaries)
        has_nondeterministic = any(item.kind == "nondeterministic" for item in boundaries)
        if any(
            item.kind == "nondeterministic" and not item.limits_reproduction for item in boundaries
        ):
            raise ValueError(
                f"stage {stage} nondeterministic boundary limits_reproduction must be True"
            )
        if self.randomness_scope == "nondeterministic" and not has_nondeterministic:
            raise ValueError(
                f"stage {stage} nondeterministic randomness requires an explanatory boundary"
            )
        if has_nondeterministic and self.randomness_scope != "nondeterministic":
            raise ValueError(
                f"stage {stage} nondeterministic boundary requires an explicit randomness scope"
            )

        frozen_ledger = _freeze_override_ledger(self.override_ledger, stage=stage)
        object.__setattr__(self, "override_ledger", frozen_ledger)
        environment = _freeze_json(
            self.environment_identity, field=f"stage {stage} environment identity"
        )
        if not isinstance(environment, Mapping) or not environment:
            raise ValueError(f"stage {stage} environment identity must be a nonempty mapping")
        object.__setattr__(self, "environment_identity", environment)
        if self.configuration_snapshot is not None:
            snapshot = _freeze_json(
                self.configuration_snapshot, field=f"stage {stage} configuration snapshot"
            )
            if not isinstance(snapshot, Mapping) or not snapshot:
                raise ValueError("configuration snapshot must be a nonempty mapping")
            object.__setattr__(self, "configuration_snapshot", snapshot)
        if self.container_identity is not None:
            container = _freeze_json(
                self.container_identity, field=f"stage {stage} container identity"
            )
            if not isinstance(container, Mapping) or not container:
                raise ValueError(
                    f"stage {stage} container identity must be a nonempty mapping or None"
                )
            object.__setattr__(self, "container_identity", container)


def _freeze_override_ledger(ledger: object, *, stage: str) -> tuple[Mapping[str, FrozenJson], ...]:
    if not isinstance(ledger, (tuple, list)):
        raise TypeError(f"stage {stage} override ledger must be a sequence")
    entries: list[Mapping[str, FrozenJson]] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(ledger):
        if not isinstance(raw, Mapping) or set(raw) != _OVERRIDE_FIELDS:
            raise ValueError(f"stage {stage} override must contain the exact ledger fields")
        entry_mapping = cast(Mapping[str, object], raw)
        section = _nonblank(entry_mapping["section"], field=f"stage {stage} override section")
        field = _nonblank(entry_mapping["field"], field=f"stage {stage} override field")
        source = _nonblank(entry_mapping["source"], field=f"stage {stage} override source")
        for label, name in (("section", section), ("field", field)):
            if is_sensitive_key_name(name):
                raise ValueError(
                    f"stage {stage} override[{index}].{label} is a prohibited "
                    f"credential field name: {name}"
                )
        key = (section, field)
        if key in seen:
            raise ValueError(f"stage {stage} duplicate override: {section}.{field}")
        seen.add(key)
        entry = {
            "section": section,
            "field": field,
            "configured_value": _freeze_json(
                entry_mapping["configured_value"],
                field=f"stage {stage} override.configured_value",
            ),
            "effective_value": _freeze_json(
                entry_mapping["effective_value"],
                field=f"stage {stage} override.effective_value",
            ),
            "source": source,
        }
        if entry["configured_value"] == entry["effective_value"]:
            raise ValueError(f"stage {stage} override must change {section}.{field}")
        entries.append(MappingProxyType(entry))
    return tuple(
        sorted(entries, key=lambda item: (cast(str, item["section"]), cast(str, item["field"])))
    )


def _canonical_destination(path: Path, *, stage: str, role: str) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise ValueError(f"stage {stage} {role} destination must be absolute: {path}")
    try:
        parent = path.parent.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"stage {stage} {role} parent does not exist: {path.parent}") from error
    if path.parent != parent:
        raise ValueError(f"stage {stage} {role} destination must be canonical: {path}")
    if not parent.is_dir():
        raise ValueError(f"stage {stage} {role} parent must be a directory: {parent}")
    if path.is_symlink():
        raise ValueError(f"stage {stage} {role} destination must not be a symlink: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"stage {stage} {role} destination must be a regular file: {path}")
    if (
        _TIMESTAMP_PATTERN.search(path.name)
        and _ACCESSION_STEM_PATTERN.fullmatch(path.stem) is None
    ):
        raise ValueError(f"stage {stage} {role} artifact name contains a timestamp: {path.name}")
    return parent / path.name


def _output_identity(item: OutputPayload | PublishedOutput) -> tuple[str, int]:
    """Return an output's SHA-256 and size from its bytes or its measured identity."""
    if isinstance(item, PublishedOutput):
        return item.sha256, item.size_bytes
    return sha256_bytes(item.payload), len(item.payload)


def _manifest_document(
    outputs: tuple[OutputPayload | PublishedOutput, ...],
    context: StageContext,
) -> dict[str, object]:
    def recorded_destination(destination: Path) -> str:
        if context.repository_root is None:
            return str(destination)
        try:
            return destination.relative_to(context.repository_root).as_posix()
        except ValueError:
            return str(destination)

    document = {
        "schema_version": 1,
        "stage_identifier": context.stage_identifier,
        "producing_git_commit": context.producing_git_commit,
        "canonical_config_sha256": context.canonical_config_sha256,
        "effective_config_sha256": context.effective_config_sha256,
        "override_ledger": [
            _plain_json(cast(FrozenJson, item)) for item in context.override_ledger
        ],
        "seed": context.seed,
        "randomness_scope": context.randomness_scope,
        "inputs": [
            {
                "identifier": item.identifier,
                "sha256": item.sha256,
                "size_bytes": item.size_bytes,
                "role": item.role,
                "media_type": item.media_type,
            }
            for item in context.inputs
        ],
        "environment_identity": _plain_json(cast(FrozenJson, context.environment_identity)),
        "container_identity": (
            None
            if context.container_identity is None
            else _plain_json(cast(FrozenJson, context.container_identity))
        ),
        "boundaries": [
            {
                "kind": item.kind,
                "description": item.description,
                "limits_reproduction": item.limits_reproduction,
            }
            for item in context.boundaries
        ],
        "outputs": [
            {
                "destination": recorded_destination(item.destination),
                "sha256": _output_identity(item)[0],
                "size_bytes": _output_identity(item)[1],
                "media_type": item.media_type,
                "schema_identifier": item.schema_identifier,
            }
            for item in outputs
        ],
    }
    if context.configuration_snapshot is not None:
        document["configuration_snapshot"] = _plain_json(
            cast(FrozenJson, context.configuration_snapshot)
        )
    return document


def _assert_authenticated_binding(identity: InputIdentity) -> _AuthenticatedFileSource | None:
    """Require the private file binding to agree with the public identity fields."""
    expected = identity._authenticated_source
    if expected is not None and (
        expected.identifier != identity.identifier
        or expected.sha256 != identity.sha256
        or expected.size_bytes != identity.size_bytes
    ):
        raise ValueError(f"input {identity.identifier!r} authenticated binding drift")
    return expected


def _check_file_input_metadata(context: StageContext) -> None:
    """Reject a change in path, inode or metadata without rereading the file contents."""
    for identity in context.inputs:
        expected = _assert_authenticated_binding(identity)
        if expected is None:
            continue
        descriptor: int | None = None
        try:
            descriptor = os.open(expected.path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
            observed = os.fstat(descriptor)
            path_status = expected.path.stat(follow_symlinks=False)
            metadata = (
                observed.st_dev,
                observed.st_ino,
                observed.st_mode,
                observed.st_size,
                observed.st_mtime_ns,
                observed.st_ctime_ns,
            )
            if (
                metadata
                != (
                    expected.device,
                    expected.inode,
                    expected.mode,
                    expected.size_bytes,
                    expected.mtime_ns,
                    expected.ctime_ns,
                )
                or (path_status.st_dev, path_status.st_ino, path_status.st_mode) != metadata[:3]
            ):
                raise ValueError("metadata drift")
        except (OSError, ValueError) as error:
            raise ValueError(
                f"stage {context.stage_identifier} input {identity.identifier} changed "
                "before publication"
            ) from error
        finally:
            if descriptor is not None:
                os.close(descriptor)


def validate_context_input_metadata(context: StageContext) -> None:
    """Reject metadata changes in a context's inputs without hashing their contents again."""
    if not isinstance(context, StageContext):
        raise TypeError("input metadata validation requires a StageContext")
    _check_file_input_metadata(context)


def _revalidate_file_inputs(context: StageContext) -> None:
    """Reject drift in every file-backed input while ignoring logical identities."""
    for identity in context.inputs:
        expected = _assert_authenticated_binding(identity)
        if expected is None:
            continue
        try:
            observed = replace(_measure_file_source(expected.path), identifier=identity.identifier)
        except ValueError as error:
            raise ValueError(
                f"stage {context.stage_identifier} input {identity.identifier} changed before "
                "publication"
            ) from error
        if observed != expected:
            raise ValueError(
                f"stage {context.stage_identifier} input {identity.identifier} changed before "
                "publication"
            )


def render_stage_manifest(
    outputs: Iterable[OutputPayload],
    context: StageContext,
) -> bytes:
    """Render one deterministic standard envelope without publishing it."""
    if not isinstance(context, StageContext):
        raise TypeError("stage manifest context must be StageContext")
    records = tuple(outputs)
    invalid_records = any(not isinstance(item, OutputPayload) for item in records)
    if not records or invalid_records:
        raise TypeError("stage manifest outputs must contain OutputPayload records")
    ordered = tuple(sorted(records, key=lambda item: str(item.destination)))
    if len({item.destination for item in ordered}) != len(ordered):
        raise ValueError("stage manifest has a duplicate output destination")
    document = _manifest_document(ordered, context)
    try:
        rendered = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
            "utf-8"
        )
        if json.loads(rendered) != document:
            raise ValueError("manifest reopen differs from source document")
    except Exception as error:
        raise ValueError(
            f"stage {context.stage_identifier} manifest serialize/reopen failed"
        ) from error
    return rendered


def publish_stage(
    outputs: Iterable[OutputPayload],
    manifest_path: Path,
    context: StageContext,
) -> tuple[Path, ...]:
    """Validate and publish stage outputs plus their manifest in one transaction.

    Args:
        outputs: Serialized output records in any order (at least one).
        manifest_path: Absolute canonical destination for the provenance manifest.
        context: Frozen provenance identity shared by the complete output group.

    Returns:
        Canonically sorted output paths followed by ``manifest_path``.

    Raises:
        TypeError: If a record or container has the wrong type.
        ValueError: If validation or deterministic manifest serialization fails.
        RuntimeError: If the grouped publication fails after validation.
    """
    if not isinstance(context, StageContext):
        raise TypeError("publish_stage context must be StageContext")
    try:
        records = tuple(outputs)
    except Exception as error:
        raise TypeError(f"stage {context.stage_identifier} outputs must be iterable") from error
    if any(not isinstance(item, OutputPayload) for item in records):
        raise TypeError(
            f"stage {context.stage_identifier} outputs must contain OutputPayload records"
        )
    if not records:
        raise TypeError(f"stage {context.stage_identifier} requires published outputs")
    _check_file_input_metadata(context)

    manifest = _canonical_destination(
        manifest_path, stage=context.stage_identifier, role="manifest"
    )
    for item in records:
        destination = _canonical_destination(
            item.destination, stage=context.stage_identifier, role="output"
        )
        if destination != item.destination:
            raise ValueError(
                f"stage {context.stage_identifier} output destination is not canonical"
            )
    ordered = tuple(sorted(records, key=lambda item: str(item.destination)))
    destinations = [item.destination for item in ordered]
    if len(set(destinations)) != len(destinations):
        raise ValueError(f"stage {context.stage_identifier} has a duplicate output destination")
    if manifest in destinations:
        raise ValueError(f"stage {context.stage_identifier} manifest/output collision: {manifest}")
    for path in destinations:
        require_not_merge_owned(path, stage=context.stage_identifier)
    require_not_merge_owned(manifest, stage=context.stage_identifier, role="manifest")

    parent_identities: dict[Path, tuple[int, int]] = {}
    for parent in {path.parent for path in (*destinations, manifest)}:
        try:
            parent_status = parent.stat(follow_symlinks=False)
        except (OSError, ValueError) as error:
            raise ValueError(
                f"stage {context.stage_identifier} parent identity cannot be captured: {parent}"
            ) from error
        parent_identities[parent] = (parent_status.st_dev, parent_status.st_ino)

    for item in ordered:
        if item.validator is None:
            continue
        try:
            item.validator(item.payload)
        except Exception as error:
            raise ValueError(
                f"stage {context.stage_identifier} output {item.destination} validator failed"
            ) from error

    manifest_bytes = render_stage_manifest(ordered, context)

    payloads = {item.destination: item.payload for item in ordered}
    payloads[manifest] = manifest_bytes
    _revalidate_file_inputs(context)
    try:
        publish_bytes(
            payloads,
            _expected_parent_identities=parent_identities,
            _publishing_stage=context.stage_identifier,
        )
    except Exception as error:
        raise RuntimeError(
            f"stage {context.stage_identifier} grouped publication failed"
        ) from error
    return (*destinations, manifest)


def publish_record(
    outputs: Iterable[PublishedOutput],
    manifest_path: Path,
    context: StageContext,
) -> Path:
    """Publish the standard envelope of outputs a stage step has already published.

    When a producer publishes its own outputs (a heavy Snakemake rule), the rule's next step writes
    the envelope. That step re-measures every output, which must still match its recorded identity,
    re-hashes every file input, and publishes only the envelope.

    Args:
        outputs: Measured identities of the published outputs (:func:`published_output`).
        manifest_path: Absolute canonical destination for the provenance envelope.
        context: Provenance identity of the step that produced the outputs.

    Returns:
        ``manifest_path``.
    """
    if not isinstance(context, StageContext):
        raise TypeError("publish_record context must be StageContext")
    records = tuple(outputs)
    if not records or any(not isinstance(item, PublishedOutput) for item in records):
        raise TypeError(f"stage {context.stage_identifier} requires PublishedOutput records")
    _check_file_input_metadata(context)
    manifest = _canonical_destination(
        manifest_path, stage=context.stage_identifier, role="manifest"
    )
    ordered = tuple(sorted(records, key=lambda item: str(item.destination)))
    destinations = [item.destination for item in ordered]
    if len(set(destinations)) != len(destinations) or manifest in destinations:
        raise ValueError(f"stage {context.stage_identifier} record outputs are not unique")
    for item in ordered:
        current = published_output(item.destination, item.media_type)
        if (current.sha256, current.size_bytes) != (item.sha256, item.size_bytes):
            raise ValueError(
                f"stage {context.stage_identifier} output {item.destination} changed before "
                "its record was published"
            )
    document = _manifest_document(ordered, context)
    rendered = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    if json.loads(rendered) != document:
        raise ValueError(f"stage {context.stage_identifier} record serialize/reopen failed")
    _revalidate_file_inputs(context)
    publish_bytes({manifest: rendered})
    return manifest


__all__ = [
    "InputIdentity",
    "OutputPayload",
    "PublishedOutput",
    "StageBoundary",
    "StageContext",
    "analysis_config_input_identity",
    "canonical_config_sha256",
    "environment_identity",
    "file_input_identity",
    "mapping_sha256",
    "publish_record",
    "publish_stage",
    "published_output",
    "recorded_path",
    "render_stage_manifest",
    "repository_commit",
    "sha256_bytes",
    "validate_context_input_metadata",
]
