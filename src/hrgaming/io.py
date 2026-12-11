"""Stage output bytes durably and publish them as one crash-recoverable group."""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from hrgaming.paths import require_not_merge_owned


def dataframe_csv_bytes(
    frame: pd.DataFrame,
    *,
    index: bool,
    expected_columns: Sequence[str],
    unique_keys: Sequence[str] = (),
    lineterminator: str | None = None,
) -> bytes:
    """Serialize and reopen one CSV payload before it can be published.

    Args:
        frame: Table to serialize without modification.
        index: Whether to include the dataframe index in the CSV.
        expected_columns: Exact columns expected after reopening the CSV.
        unique_keys: Optional columns that must be nonmissing and jointly unique.
        lineterminator: Optional explicit line terminator passed to pandas.

    Returns:
        Exact UTF-8 bytes produced by pandas using the explicit formatting options.

    Raises:
        ValueError: If the reopened row count, columns, or keys violate the contract.
        UnicodeError: If pandas emits text that cannot be encoded as UTF-8.

    The function writes nothing to disk.
    """
    payload = frame.to_csv(index=index, lineterminator=lineterminator).encode("utf-8")
    reopened = pd.read_csv(io.BytesIO(payload))
    expected = list(expected_columns)
    if list(reopened.columns) != expected:
        raise ValueError(
            f"serialized CSV columns must equal {expected}, found {list(reopened.columns)}"
        )
    if len(reopened) != len(frame):
        raise ValueError(f"serialized CSV row count must equal {len(frame)}, found {len(reopened)}")
    keys = list(unique_keys)
    if keys:
        missing = sorted(set(keys).difference(reopened.columns))
        if missing or reopened[keys].isna().any(axis=None) or reopened.duplicated(keys).any():
            raise ValueError(f"serialized CSV keys must be present, nonmissing, and unique: {keys}")
    return payload


def sha256_file(path: Path) -> str:
    """Return the 64-character lowercase hexadecimal SHA-256 digest of a file's bytes.

    Raises:
        OSError: If the file cannot be opened or read completely.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_bytes(path: Path, payload: bytes) -> Path:
    """Durably write bytes to a temporary file beside their destination."""
    if type(payload) is not bytes:
        raise TypeError("staged payload must be exact built-in bytes")
    path = require_not_merge_owned(Path(path))
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    raw_descriptor_owned = True
    try:
        stream = os.fdopen(descriptor, "wb")
        raw_descriptor_owned = False
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if raw_descriptor_owned:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _backup_path(path: Path) -> Path:
    """Return the fixed backup path beside one destination."""
    return path.with_name(f".{path.name}.backup")


def _canonical_path(path: Path) -> Path:
    """Return an absolute destination without following a final-component symlink."""
    if not path.is_absolute():
        raise ValueError(f"payload destination must be absolute: {path}")
    parent = path.parent.resolve(strict=True)
    if path.parent != parent:
        raise ValueError(f"payload destination parent must be canonical: {path.parent}")
    if path.is_symlink():
        raise ValueError(f"payload destination must not be a symlink: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"payload destination must be a regular file: {path}")
    return parent / path.name


@dataclass(frozen=True)
class _DirectoryBinding:
    """Descriptor, device and inode of a parent directory opened without following symlinks."""

    path: Path
    descriptor: int
    device: int
    inode: int


@dataclass(frozen=True)
class _StagedPayload:
    """A staged temporary file, still open, with the size and SHA-256 of its intended bytes."""

    path: Path
    descriptor: int
    device: int
    inode: int
    size_bytes: int
    sha256: str


def _transaction_id(finals: Sequence[Path]) -> str:
    """Return a hash that identifies a set of destinations regardless of their order."""
    payload = json.dumps(sorted(str(path) for path in finals), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _journal_path(finals: Sequence[Path]) -> Path:
    """Return the journal path, which sits beside the lexicographically first destination."""
    transaction_id = _transaction_id(finals)
    first = min(finals, key=str)
    return first.parent / f".{transaction_id[:24]}.publish-journal"


def _open_directory_binding(path: Path) -> _DirectoryBinding:
    """Open a canonical directory without following symlinks and check its identity."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        before = os.stat(path, follow_symlinks=False)
        descriptor = os.open(path, flags)
        opened = os.fstat(descriptor)
        observed = os.stat(path, follow_symlinks=False)
    except (OSError, ValueError) as error:
        if "descriptor" in locals():
            os.close(descriptor)
        raise ValueError(f"publication parent directory is unsafe or changed: {path}") from error
    if (
        not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(before.st_mode)
        or not stat.S_ISDIR(observed.st_mode)
        or (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino)
        or (opened.st_dev, opened.st_ino) != (observed.st_dev, observed.st_ino)
    ):
        os.close(descriptor)
        raise ValueError(f"publication parent directory is unsafe or changed: {path}")
    return _DirectoryBinding(path, descriptor, opened.st_dev, opened.st_ino)


def _assert_directory_binding(binding: _DirectoryBinding) -> None:
    """Raise if a directory path no longer names the inode that was opened."""
    try:
        opened = os.fstat(binding.descriptor)
        observed = os.stat(binding.path, follow_symlinks=False)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"publication parent directory identity changed: {binding.path}"
        ) from error
    if (
        not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(observed.st_mode)
        or (opened.st_dev, opened.st_ino) != (binding.device, binding.inode)
        or (observed.st_dev, observed.st_ino) != (binding.device, binding.inode)
    ):
        raise RuntimeError(f"publication parent directory identity changed: {binding.path}")


def _binding_for(path: Path, bindings: Mapping[Path, _DirectoryBinding]) -> _DirectoryBinding:
    """Return the bound parent directory of one canonical path."""
    return bindings[path.parent]


def _entry_kind(path: Path, bindings: Mapping[Path, _DirectoryBinding]) -> str | None:
    """Return ``"file"`` for a regular file or None if absent; raise for any other entry."""
    binding = _binding_for(path, bindings)
    try:
        observed = os.stat(path.name, dir_fd=binding.descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise RuntimeError(f"publication entry cannot be inspected safely: {path}") from error
    if stat.S_ISLNK(observed.st_mode):
        raise RuntimeError(f"publication entry must not be a symlink: {path}")
    if not stat.S_ISREG(observed.st_mode):
        raise RuntimeError(f"publication entry must be a regular file: {path}")
    return "file"


def _assert_transaction_paths(
    finals: Sequence[Path], journal: Path, bindings: Mapping[Path, _DirectoryBinding]
) -> None:
    """Recheck every parent directory and reject transaction entries that are not regular files."""
    for binding in bindings.values():
        _assert_directory_binding(binding)
    for path in (*finals, *(_backup_path(final) for final in finals), journal):
        _entry_kind(path, bindings)


def _sync_binding(binding: _DirectoryBinding) -> None:
    """Fsync a bound directory so its entry changes reach the disk."""
    os.fsync(binding.descriptor)


def _unlink_bound(
    path: Path, bindings: Mapping[Path, _DirectoryBinding], *, missing_ok: bool
) -> None:
    """Unlink one entry through its bound parent directory."""
    binding = _binding_for(path, bindings)
    try:
        os.unlink(path.name, dir_fd=binding.descriptor)
    except FileNotFoundError:
        if not missing_ok:
            raise
    else:
        _sync_binding(binding)


def _replace_bound(
    source: Path, destination: Path, bindings: Mapping[Path, _DirectoryBinding]
) -> None:
    """Rename one entry over another through their bound parent directories."""
    source_binding = _binding_for(source, bindings)
    destination_binding = _binding_for(destination, bindings)
    os.replace(
        source.name,
        destination.name,
        src_dir_fd=source_binding.descriptor,
        dst_dir_fd=destination_binding.descriptor,
    )
    _sync_binding(source_binding)
    if destination_binding is not source_binding:
        _sync_binding(destination_binding)


def _stage_bound_bytes(
    path: Path, payload: bytes, bindings: Mapping[Path, _DirectoryBinding]
) -> _StagedPayload:
    """Write and fsync bytes to a new temporary file in the bound parent directory."""
    binding = _binding_for(path, bindings)
    _assert_directory_binding(binding)
    descriptor = -1
    temporary: Path | None = None
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        for _attempt in range(128):
            candidate = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
            try:
                descriptor = os.open(candidate.name, flags, 0o600, dir_fd=binding.descriptor)
            except FileExistsError:
                continue
            temporary = candidate
            break
        if temporary is None:
            raise RuntimeError(f"could not allocate a unique staged file for {path}")
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("staged payload write made no progress")
            offset += written
        os.fsync(descriptor)
        observed = os.fstat(descriptor)
        if not stat.S_ISREG(observed.st_mode):
            raise RuntimeError(f"staged payload must be a regular file: {temporary}")
        _assert_directory_binding(binding)
        return _StagedPayload(
            path=temporary,
            descriptor=descriptor,
            device=observed.st_dev,
            inode=observed.st_ino,
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            if temporary is not None:
                _unlink_bound(temporary, bindings, missing_ok=True)
        except OSError:
            pass
        raise


def _descriptor_size_sha256(descriptor: int) -> tuple[int, str]:
    """Return the size and SHA-256 of an open file without moving its file offset."""
    observed = os.fstat(descriptor)
    if not stat.S_ISREG(observed.st_mode):
        raise RuntimeError("staged payload descriptor is not a regular file")
    digest = hashlib.sha256()
    offset = 0
    while offset < observed.st_size:
        chunk = os.pread(descriptor, min(1 << 20, observed.st_size - offset), offset)
        if not chunk:
            raise RuntimeError("staged payload descriptor could not be read completely")
        digest.update(chunk)
        offset += len(chunk)
    return observed.st_size, digest.hexdigest()


def _verify_staged_payload(
    staged: _StagedPayload,
    location: Path,
    bindings: Mapping[Path, _DirectoryBinding],
) -> None:
    """Require the name and the retained descriptor to point at the staged inode and bytes."""
    binding = _binding_for(location, bindings)
    try:
        descriptor_stat = os.fstat(staged.descriptor)
        named_stat = os.stat(location.name, dir_fd=binding.descriptor, follow_symlinks=False)
        named_descriptor = os.open(
            location.name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=binding.descriptor,
        )
        try:
            opened_stat = os.fstat(named_descriptor)
            named_size, named_sha256 = _descriptor_size_sha256(named_descriptor)
        finally:
            os.close(named_descriptor)
        descriptor_size, descriptor_sha256 = _descriptor_size_sha256(staged.descriptor)
    except (OSError, RuntimeError) as error:
        raise RuntimeError(f"staged payload ownership or content changed: {location}") from error
    expected_identity = (staged.device, staged.inode)
    if (
        not stat.S_ISREG(named_stat.st_mode)
        or not stat.S_ISREG(opened_stat.st_mode)
        or (descriptor_stat.st_dev, descriptor_stat.st_ino) != expected_identity
        or (named_stat.st_dev, named_stat.st_ino) != expected_identity
        or (opened_stat.st_dev, opened_stat.st_ino) != expected_identity
        or descriptor_size != staged.size_bytes
        or named_size != staged.size_bytes
        or descriptor_sha256 != staged.sha256
        or named_sha256 != staged.sha256
    ):
        raise RuntimeError(f"staged payload ownership or content changed: {location}")


def _unlink_staged_payload(
    staged: _StagedPayload, bindings: Mapping[Path, _DirectoryBinding]
) -> None:
    """Remove a temporary name only while it still identifies the staged inode."""
    binding = _binding_for(staged.path, bindings)
    try:
        observed = os.stat(staged.path.name, dir_fd=binding.descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (observed.st_dev, observed.st_ino) == (staged.device, staged.inode):
        _unlink_bound(staged.path, bindings, missing_ok=True)


def _bound_file_identity(path: Path, bindings: Mapping[Path, _DirectoryBinding]) -> tuple[int, str]:
    """Return the size and SHA-256 of a regular file, raising if it changes during the read."""
    binding = _binding_for(path, bindings)
    if _entry_kind(path, bindings) != "file":
        raise FileNotFoundError(path)
    descriptor = os.open(
        path.name,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=binding.descriptor,
    )
    try:
        opened = os.fstat(descriptor)
        size_bytes, sha256 = _descriptor_size_sha256(descriptor)
        observed = os.stat(path.name, dir_fd=binding.descriptor, follow_symlinks=False)
    finally:
        os.close(descriptor)
    if (
        not stat.S_ISREG(opened.st_mode)
        or not stat.S_ISREG(observed.st_mode)
        or (opened.st_dev, opened.st_ino) != (observed.st_dev, observed.st_ino)
        or opened.st_size != size_bytes
        or observed.st_size != size_bytes
    ):
        raise RuntimeError(f"publication entry identity changed while reading: {path}")
    return size_bytes, sha256


def _journal_document(
    finals: Sequence[Path],
    staged: Sequence[tuple[_StagedPayload, Path]],
    *,
    state: str,
    bindings: Mapping[Path, _DirectoryBinding],
) -> dict[str, object]:
    """Build the journal document that describes how to recover the destination group."""
    staged_by_final = {final: payload for payload, final in staged}
    entries: list[dict[str, object]] = []
    for final in finals:
        had_original = _entry_kind(final, bindings) == "file"
        original_size: int | None = None
        original_sha256: str | None = None
        if had_original:
            original_size, original_sha256 = _bound_file_identity(final, bindings)
        expected = staged_by_final[final]
        entries.append(
            {
                "destination": str(final),
                "backup": str(_backup_path(final)),
                "had_original": had_original,
                "expected_size_bytes": expected.size_bytes,
                "expected_sha256": expected.sha256,
                "original_size_bytes": original_size,
                "original_sha256": original_sha256,
            }
        )
    return {
        "schema_version": 2,
        "transaction_id": _transaction_id(finals),
        "state": state,
        "entries": entries,
    }


def _write_journal(
    path: Path,
    document: Mapping[str, object],
    bindings: Mapping[Path, _DirectoryBinding],
) -> None:
    """Atomically replace the journal through its bound parent directory."""
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    staged = _stage_bound_bytes(path, payload, bindings)
    try:
        _verify_staged_payload(staged, staged.path, bindings)
        _replace_bound(staged.path, path, bindings)
        _verify_staged_payload(staged, path, bindings)
    finally:
        try:
            _unlink_staged_payload(staged, bindings)
        finally:
            os.close(staged.descriptor)


def _read_bound_bytes(path: Path, bindings: Mapping[Path, _DirectoryBinding]) -> bytes:
    """Read a regular file through its bound parent directory without following symlinks."""
    if _entry_kind(path, bindings) != "file":
        raise FileNotFoundError(path)
    binding = _binding_for(path, bindings)
    descriptor = os.open(
        path.name,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=binding.descriptor,
    )
    with os.fdopen(descriptor, "rb") as stream:
        return stream.read()


def _load_journal(
    path: Path, finals: Sequence[Path], bindings: Mapping[Path, _DirectoryBinding]
) -> dict[str, object]:
    """Load a journal and require it to describe exactly this destination group."""
    try:
        document = json.loads(_read_bound_bytes(path, bindings))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"publication transaction journal is invalid: {path}") from error
    expected_id = _transaction_id(finals)
    entries = document.get("entries") if isinstance(document, dict) else None
    schema_version = document.get("schema_version") if isinstance(document, dict) else None
    if (
        not isinstance(document, dict)
        or set(document) != {"schema_version", "transaction_id", "state", "entries"}
        or type(schema_version) is not int
        or schema_version not in {1, 2}
        or document.get("transaction_id") != expected_id
        or document.get("state") not in {"precommit", "committed"}
        or not isinstance(entries, list)
        or len(entries) != len(finals)
    ):
        raise RuntimeError(f"publication transaction journal schema/group drift: {path}")
    expected_paths = {str(final): str(_backup_path(final)) for final in finals}
    observed_paths: dict[str, str] = {}
    schema_version = cast(int, schema_version)
    v1_fields = {"destination", "backup", "had_original"}
    v2_fields = v1_fields | {
        "expected_size_bytes",
        "expected_sha256",
        "original_size_bytes",
        "original_sha256",
    }
    for entry in entries:
        entry_fields = v1_fields if schema_version == 1 else v2_fields
        if (
            not isinstance(entry, dict)
            or set(entry) != entry_fields
            or not isinstance(entry.get("destination"), str)
            or not isinstance(entry.get("backup"), str)
            or not isinstance(entry.get("had_original"), bool)
        ):
            raise RuntimeError(f"publication transaction journal entry drift: {path}")
        if schema_version == 2:
            had_original = cast(bool, entry["had_original"])
            expected_size = entry.get("expected_size_bytes")
            expected_sha256 = entry.get("expected_sha256")
            original_size = entry.get("original_size_bytes")
            original_sha256 = entry.get("original_sha256")
            if (
                type(expected_size) is not int
                or cast(int, expected_size) < 0
                or not _is_sha256(expected_sha256)
                or (
                    had_original
                    and (
                        type(original_size) is not int
                        or cast(int, original_size) < 0
                        or not _is_sha256(original_sha256)
                    )
                )
                or (not had_original and (original_size is not None or original_sha256 is not None))
            ):
                raise RuntimeError(f"publication transaction journal identity drift: {path}")
        observed_paths[cast(str, entry["destination"])] = cast(str, entry["backup"])
    if observed_paths != expected_paths or len(observed_paths) != len(entries):
        raise RuntimeError(f"publication transaction journal path drift: {path}")
    return cast(dict[str, object], document)


def _is_sha256(value: object) -> bool:
    """Return whether a journal value is an exact lowercase SHA-256 string."""
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _entry_matches(
    path: Path,
    size_bytes: object,
    sha256: object,
    bindings: Mapping[Path, _DirectoryBinding],
) -> bool:
    """Return whether a file has the size and SHA-256 recorded in the journal."""
    try:
        observed_size, observed_sha256 = _bound_file_identity(path, bindings)
    except (OSError, RuntimeError):
        return False
    return observed_size == size_bytes and observed_sha256 == sha256


def _committed_group_matches(
    entries: Sequence[Mapping[str, object]], bindings: Mapping[Path, _DirectoryBinding]
) -> bool:
    """Return whether every destination still holds its committed new bytes."""
    return all(
        _entry_matches(
            Path(cast(str, entry["destination"])),
            entry["expected_size_bytes"],
            entry["expected_sha256"],
            bindings,
        )
        for entry in entries
    )


def _restore_v2_prior_group(
    path: Path,
    finals: Sequence[Path],
    entries: Sequence[Mapping[str, object]],
    bindings: Mapping[Path, _DirectoryBinding],
    *,
    enforce_binding: bool,
) -> None:
    """Restore every destination's prior bytes from a version 2 journal and verify them."""
    for entry in entries:
        backup = Path(cast(str, entry["backup"]))
        if cast(bool, entry["had_original"]):
            if not _entry_matches(
                backup,
                entry["original_size_bytes"],
                entry["original_sha256"],
                bindings,
            ):
                raise RuntimeError(
                    f"committed publication prior backup cannot be authenticated: {backup}"
                )
        elif _entry_kind(backup, bindings) is not None:
            raise RuntimeError(f"committed publication has an unexpected prior backup: {backup}")
    try:
        for index, entry in enumerate(entries):
            final = Path(cast(str, entry["destination"]))
            backup = Path(cast(str, entry["backup"]))
            if cast(bool, entry["had_original"]):
                _unlink_bound(final, bindings, missing_ok=True)
                _replace_bound(backup, final, bindings)
            else:
                _unlink_bound(final, bindings, missing_ok=True)
            if enforce_binding:
                _transaction_checkpoint("during_recovery", index)
                _assert_transaction_paths(finals, path, bindings)
    except OSError as error:
        raise RuntimeError(
            f"committed publication prior-group restoration failed; journal retained at {path}"
        ) from error
    for entry in entries:
        final = Path(cast(str, entry["destination"]))
        if cast(bool, entry["had_original"]):
            if not _entry_matches(
                final,
                entry["original_size_bytes"],
                entry["original_sha256"],
                bindings,
            ):
                raise RuntimeError(
                    f"committed publication prior destination cannot be authenticated: {final}"
                )
        elif _entry_kind(final, bindings) is not None:
            raise RuntimeError(f"committed publication created destination remains: {final}")
    if not _remove_journal(path, bindings):
        raise RuntimeError(f"restored publication journal could not be removed: {path}")
    for entry in entries:
        final = Path(cast(str, entry["destination"]))
        if cast(bool, entry["had_original"]):
            if not _entry_matches(
                final,
                entry["original_size_bytes"],
                entry["original_sha256"],
                bindings,
            ):
                raise RuntimeError(
                    f"restored publication destination changed after cleanup: {final}"
                )
        elif _entry_kind(final, bindings) is not None:
            raise RuntimeError(f"restored publication created destination reappeared: {final}")
    if enforce_binding:
        _assert_transaction_paths(finals, path, bindings)


def _remove_journal(path: Path, bindings: Mapping[Path, _DirectoryBinding]) -> bool:
    """Try to remove a resolved journal and return whether removal succeeded."""
    try:
        _unlink_bound(path, bindings, missing_ok=True)
    except OSError:
        return False
    return True


def _recover_transaction(
    path: Path,
    finals: Sequence[Path],
    bindings: Mapping[Path, _DirectoryBinding],
    *,
    enforce_binding: bool = True,
) -> bool:
    """Return a journaled group to entirely old or entirely new contents."""
    document = _load_journal(path, finals, bindings)
    entries = cast(list[dict[str, object]], document["entries"])
    state = cast(str, document["state"])
    if state == "committed":
        if document["schema_version"] == 1:
            raise RuntimeError(
                f"legacy committed publication requires manual recovery; journal retained at {path}"
            )
        if not _committed_group_matches(entries, bindings):
            _restore_v2_prior_group(
                path, finals, entries, bindings, enforce_binding=enforce_binding
            )
            return False
        for index, entry in enumerate(entries):
            if not _committed_group_matches(entries, bindings):
                _restore_v2_prior_group(
                    path, finals, entries, bindings, enforce_binding=enforce_binding
                )
                return False
            backup = Path(cast(str, entry["backup"]))
            try:
                _unlink_bound(backup, bindings, missing_ok=True)
            except OSError:
                return False
            if enforce_binding:
                _transaction_checkpoint("during_recovery", index)
                _assert_transaction_paths(finals, path, bindings)
            if not _committed_group_matches(entries, bindings):
                _restore_v2_prior_group(
                    path, finals, entries, bindings, enforce_binding=enforce_binding
                )
                return False
        if not _committed_group_matches(entries, bindings):
            _restore_v2_prior_group(
                path, finals, entries, bindings, enforce_binding=enforce_binding
            )
            return False
        removed = _remove_journal(path, bindings)
        if removed and not _committed_group_matches(entries, bindings):
            raise RuntimeError("committed publication changed after journal cleanup")
        if removed and enforce_binding:
            _assert_transaction_paths(finals, path, bindings)
        return removed

    if document["schema_version"] == 2:
        for entry in entries:
            final = Path(cast(str, entry["destination"]))
            backup = Path(cast(str, entry["backup"]))
            had_original = cast(bool, entry["had_original"])
            if had_original and not (
                _entry_matches(
                    final,
                    entry["original_size_bytes"],
                    entry["original_sha256"],
                    bindings,
                )
                or _entry_matches(
                    backup,
                    entry["original_size_bytes"],
                    entry["original_sha256"],
                    bindings,
                )
            ):
                raise RuntimeError(
                    f"precommit recovery cannot authenticate prior bytes for destination: {final}"
                )
            if not had_original and _entry_kind(backup, bindings) is not None:
                raise RuntimeError(f"precommit journal has an unexpected prior backup: {backup}")

    for entry in entries:
        final = Path(cast(str, entry["destination"]))
        backup = Path(cast(str, entry["backup"]))
        had_original = cast(bool, entry["had_original"])
        if (
            had_original
            and _entry_kind(final, bindings) is None
            and _entry_kind(backup, bindings) is None
        ):
            raise RuntimeError(f"precommit recovery lost prior bytes for destination: {final}")
        if not had_original and _entry_kind(backup, bindings) is not None:
            raise RuntimeError(f"precommit journal has an unexpected prior backup: {backup}")
    try:
        for index, entry in enumerate(entries):
            final = Path(cast(str, entry["destination"]))
            backup = Path(cast(str, entry["backup"]))
            if cast(bool, entry["had_original"]):
                if _entry_kind(backup, bindings) == "file":
                    _unlink_bound(final, bindings, missing_ok=True)
                    _replace_bound(backup, final, bindings)
            else:
                _unlink_bound(final, bindings, missing_ok=True)
            if enforce_binding:
                _transaction_checkpoint("during_recovery", index)
                _assert_transaction_paths(finals, path, bindings)
    except OSError as error:
        raise RuntimeError(
            f"precommit publication recovery failed; journal retained at {path}"
        ) from error
    if document["schema_version"] == 2:
        for entry in entries:
            final = Path(cast(str, entry["destination"]))
            if cast(bool, entry["had_original"]):
                if not _entry_matches(
                    final,
                    entry["original_size_bytes"],
                    entry["original_sha256"],
                    bindings,
                ):
                    raise RuntimeError(
                        f"precommit publication prior destination cannot be authenticated: {final}"
                    )
            elif _entry_kind(final, bindings) is not None:
                raise RuntimeError(f"precommit publication created destination remains: {final}")
    if not _remove_journal(path, bindings):
        raise RuntimeError(f"recovered publication journal could not be removed: {path}")
    if enforce_binding:
        _assert_transaction_paths(finals, path, bindings)
    return True


def _transaction_checkpoint(_phase: str, _index: int | None = None) -> None:
    """Do nothing; fault-injection tests can replace this hook to interrupt at a named phase."""


def resolved_destination(path: Path | str) -> Path:
    """Return ``path`` with its parent resolved, as :func:`publish_bytes` requires.

    Relative paths (as Snakemake passes them) become absolute, and symlinks in the
    parent are resolved. The final component stays as given, so the publisher still
    refuses a symlinked destination.
    """
    path = Path(path)
    return path.parent.resolve() / path.name


def publish_bytes(
    payloads: Mapping[Path, bytes],
    *,
    _expected_parent_identities: Mapping[Path, tuple[int, int]] | None = None,
    _publishing_stage: str | None = None,
) -> tuple[Path, ...]:
    """Publish byte payloads under one crash-recoverable group transaction.

    No destination may be, by any spelling, a merged publication table or the ED8 PH
    source unless ``_publishing_stage`` is the Stage 05 merge
    (:func:`hrgaming.paths.require_not_merge_owned`).

    One journal records the state of the group and, for each destination, its
    absolute path, its backup path, whether it existed before, and the size and
    SHA-256 of its old and new bytes. Recovery from a ``precommit`` journal restores
    the whole old group. Recovery from a ``committed`` journal keeps the whole new
    group if every destination still holds its new bytes; otherwise it restores the
    prior group from backups whose bytes match the journal. The journal sits beside
    the lexicographically first destination, and destinations may span several
    directories.

    Args:
        payloads: Destination paths mapped to exact bytes. Parent directories
            must exist; paths must resolve uniquely.

    Returns:
        Destination paths in the mapping's insertion order.

    Raises:
        ValueError: If the mapping, paths, payloads, or parents are invalid.
        RuntimeError: If an earlier transaction cannot be safely resolved or an
            in-process failure cannot restore the complete prior group.
    """
    if not isinstance(payloads, Mapping) or not payloads:
        raise ValueError("payloads must be a nonempty mapping of destination to bytes")
    finals: list[Path] = []
    for destination, payload in payloads.items():
        if not isinstance(destination, Path):
            raise ValueError("payload destinations must be pathlib.Path values")
        if type(payload) is not bytes:
            raise ValueError("payload contents must be bytes")
        if not destination.parent.is_dir():
            raise ValueError(f"payload parent directory does not exist: {destination.parent}")
        finals.append(destination)
    for destination in finals:
        require_not_merge_owned(destination, stage=_publishing_stage)
    canonical = tuple(_canonical_path(path) for path in finals)
    if len(set(canonical)) != len(canonical):
        raise ValueError("payload destinations must be unique")
    backups = tuple(_backup_path(path) for path in canonical)
    journal = _canonical_path(_journal_path(canonical))
    transaction_paths = (*canonical, *backups, journal)
    if len(set(transaction_paths)) != len(transaction_paths):
        raise ValueError("publication control and destination paths must be disjoint")

    bindings: dict[Path, _DirectoryBinding] = {}
    try:
        for parent in sorted({path.parent for path in (*canonical, journal)}, key=str):
            binding = _open_directory_binding(parent)
            bindings[parent] = binding
            if _expected_parent_identities is not None:
                expected = _expected_parent_identities.get(parent)
                if expected is None or expected != (binding.device, binding.inode):
                    raise RuntimeError(f"publication parent directory identity changed: {parent}")
        _assert_transaction_paths(canonical, journal, bindings)

        if _entry_kind(journal, bindings) == "file" and not _recover_transaction(
            journal, canonical, bindings
        ):
            raise RuntimeError(f"committed publication cleanup remains incomplete: {journal}")
        for final in canonical:
            backup = _backup_path(final)
            if _entry_kind(backup, bindings) is not None:
                raise RuntimeError(
                    f"publication backup exists without a transaction journal: {backup}"
                )
        _transaction_checkpoint("after_recovery")
        _assert_transaction_paths(canonical, journal, bindings)

        staged: list[tuple[_StagedPayload, Path]] = []
        marker_written = False
        try:
            for index, (source, final) in enumerate(zip(finals, canonical, strict=True)):
                staged.append((_stage_bound_bytes(final, payloads[source], bindings), final))
                _transaction_checkpoint("after_staging", index)
                for staged_payload, _ in staged:
                    _verify_staged_payload(staged_payload, staged_payload.path, bindings)
                _assert_transaction_paths(canonical, journal, bindings)
            precommit = _journal_document(canonical, staged, state="precommit", bindings=bindings)
            _write_journal(journal, precommit, bindings)
            marker_written = True
            _transaction_checkpoint("after_precommit_marker")
            _assert_transaction_paths(canonical, journal, bindings)
            entries = cast(list[dict[str, object]], precommit["entries"])
            for index, entry in enumerate(entries):
                if cast(bool, entry["had_original"]):
                    final = Path(cast(str, entry["destination"]))
                    _replace_bound(final, Path(cast(str, entry["backup"])), bindings)
                _transaction_checkpoint("after_backup", index)
                _assert_transaction_paths(canonical, journal, bindings)
            for index, (staged_payload, final) in enumerate(staged):
                _verify_staged_payload(staged_payload, staged_payload.path, bindings)
                _replace_bound(staged_payload.path, final, bindings)
                _transaction_checkpoint("after_promotion", index)
                for promoted_payload, promoted_final in staged[: index + 1]:
                    _verify_staged_payload(promoted_payload, promoted_final, bindings)
                _assert_transaction_paths(canonical, journal, bindings)
            _transaction_checkpoint("before_commit_marker")
            _assert_transaction_paths(canonical, journal, bindings)
            for staged_payload, final in staged:
                _verify_staged_payload(staged_payload, final, bindings)
            committed = {**precommit, "state": "committed"}
            _write_journal(journal, committed, bindings)
            for staged_payload, final in staged:
                _verify_staged_payload(staged_payload, final, bindings)
            _transaction_checkpoint("after_commit_marker")
            _assert_transaction_paths(canonical, journal, bindings)
            for staged_payload, final in staged:
                _verify_staged_payload(staged_payload, final, bindings)
        except Exception:
            if marker_written:
                try:
                    _recover_transaction(journal, canonical, bindings, enforce_binding=False)
                except Exception as recovery_error:
                    raise RuntimeError(
                        f"output rollback failed; transaction journal retained at {journal}"
                    ) from recovery_error
            raise
        finally:
            for staged_payload, _ in staged:
                try:
                    _unlink_staged_payload(staged_payload, bindings)
                except OSError:
                    pass
                finally:
                    os.close(staged_payload.descriptor)

        # Writing the committed journal is the commit point. A False return from this
        # cleanup is not an error, because the next publication of the group recovers
        # from the retained journal.
        _recover_transaction(journal, canonical, bindings)
    finally:
        for binding in bindings.values():
            os.close(binding.descriptor)
    return tuple(finals)


__all__ = ["dataframe_csv_bytes", "publish_bytes", "sha256_file", "stage_bytes"]
