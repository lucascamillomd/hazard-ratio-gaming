"""Delete generated files that their producers declare, refusing anything undeclared."""

from __future__ import annotations

import ctypes
import os
import secrets
import stat
import sys
from enum import StrEnum
from pathlib import Path

from hrgaming.figures.common.registry import publication_part_registry


class CleanupError(RuntimeError):
    """Raised when a filesystem operation during cleanup fails."""


class _AttachmentChanged(RuntimeError):
    """Raised when a checked directory moved after an unlink had already completed."""


class CleanupScope(StrEnum):
    """Public cleanup scopes."""

    FIGURES = "figures"
    REPORTS = "reports"


_FIGURE_FORMATS = {"pdf": ".pdf", "png": ".png", "svg": ".svg", "tiff": ".tiff"}

# Exact outputs that report producers and standard-envelope publication declare.
# Cleanup leaves any file not named here in place, even one with a report suffix.
DECLARED_REPORT_NAMES = frozenset(
    {
        "analysis_population_golden.json",
        "configuration_manifest.json",
        "figure_qa.json",
        "figure_visual_observations.json",
        "output_manifest.md",
        "processed_checkpoint_adoption.json",
        "processed_checkpoint_drift.json",
        "tcga_skcm_provenance.json",
        "tcga_skcm_verification.json",
        "stage_03_publish_cpgpt_repeatability.json",
        "stage_04_calculate_forest_hr_ci.json",
        "stage_04_calculate_gaming.json",
        "stage_04_calculate_gaming_sweeps.json",
        "stage_04_calculate_ph_tests.json",
        "stage_04_calculate_r2d_results.json",
        "stage_05_calculate_derived_tables.json",
        "stage_05_calculate_frame_diagnostics.json",
        "stage_05_calculate_known_hr_simulation.json",
        "stage_05_calculate_robust_validation.json",
        "stage_05_merge_external_frames.json",
        "stage_06_calculate_figure_source_data.json",
        "stage_06_calculate_martingale_source_data.json",
        "stage_07_export_extended_data_parts.json",
        "stage_07_export_all_figure_parts.json",
        "stage_07_export_main_figure_1_parts.json",
        "stage_07_export_main_figure_2_parts.json",
        "stage_08_adopt_analysis_population.json",
        "stage_08_build_figure_visual_evidence.json",
        "stage_08_inspect_tcga_skcm.json",
        "stage_08_report_processed_checkpoint_drift.json",
    }
)


def _lstat_optional(path: Path) -> os.stat_result | None:
    """Return lstat metadata, ``None`` for a missing path, or raise CleanupError."""
    try:
        return path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise CleanupError("cleanup discovery failed") from exc


def _require_concrete_directory(path: Path) -> None:
    """Require ``path`` to be an existing directory that is not a symlink."""
    metadata = _lstat_optional(path)
    if metadata is None:
        raise ValueError(f"declared cleanup directory is missing: {path}")
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError(f"cleanup path contains a symlink: {path}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"declared cleanup directory is not a directory: {path}")


def _repository_root(root: Path) -> Path:
    """Resolve ``root`` and check that it is the repository root, without searching upward."""
    candidate = Path(root)
    if ".." in candidate.parts:
        raise ValueError(f"repository root must not contain traversal: {candidate}")
    try:
        repository = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"repository root could not resolve: {candidate}") from exc
    _require_concrete_directory(repository)
    if not (repository / "Makefile").is_file() or not (repository / "pyproject.toml").is_file():
        raise ValueError(f"repository root is missing required sentinels: {repository}")
    if repository.name in {"data", "raw"}:
        raise ValueError(
            f"cleanup root cannot be raw or an ancestor selected as root: {repository}"
        )
    return repository


def _assert_no_symlink_chain(path: Path, repository: Path) -> None:
    """Reject symlinks from the repository boundary through ``path``."""
    try:
        relative = path.relative_to(repository)
    except ValueError as exc:
        raise ValueError("cleanup path escapes repository") from exc
    current = repository
    for part in relative.parts:
        current = current / part
        metadata = _lstat_optional(current)
        if metadata is not None and stat.S_ISLNK(metadata.st_mode):
            raise ValueError(f"cleanup path contains a symlink: {current}")


def _figure_declarations(repository: Path) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Return every declared figure file and its group and format directories."""
    base = repository / "results" / "figures"
    _require_concrete_directory(repository / "results")
    _require_concrete_directory(base)
    targets: list[Path] = []
    directories: set[Path] = set()
    for key, value in publication_part_registry().items():
        group = getattr(value, "group", None)
        spec_key = getattr(value, "key", None)
        if spec_key != key or not isinstance(group, str):
            raise RuntimeError("publication registry cleanup declaration is invalid")
        group_path = base / group
        directories.add(group_path)
        for format_name, suffix in _FIGURE_FORMATS.items():
            format_path = group_path / format_name
            directories.add(format_path)
            targets.append(format_path / f"{key}{suffix}")
    return tuple(sorted(targets)), tuple(sorted(directories))


def _declared_existing_targets(
    declared: tuple[Path, ...], directories: tuple[Path, ...], repository: Path
) -> tuple[Path, ...]:
    """Check every existing declared directory and return the declared files that exist."""
    for directory in directories:
        metadata = _lstat_optional(directory)
        if metadata is None:
            continue
        _assert_no_symlink_chain(directory, repository)
        if not stat.S_ISDIR(metadata.st_mode):
            raise ValueError(f"declared cleanup ancestor is not a directory: {directory}")
    existing: list[Path] = []
    for target in declared:
        metadata = _lstat_optional(target)
        if metadata is None:
            continue
        _assert_no_symlink_chain(target, repository)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"cleanup target must be a regular file: {target}")
        existing.append(target)
    return tuple(existing)


def _scope_declarations(
    scope: CleanupScope, repository: Path
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Return a scope's declared files and the directories that cleanup may remove."""
    if scope is CleanupScope.FIGURES:
        return _figure_declarations(repository)
    if scope is CleanupScope.REPORTS:
        base = repository / "results" / "reports"
        _require_concrete_directory(repository / "results")
        _require_concrete_directory(base)
        contact_directory = base / "figure_qa_contact_sheets"
        contact_count = (len(publication_part_registry()) + 8) // 9
        contacts = tuple(
            contact_directory / f"sheet_{index:02d}.png" for index in range(1, contact_count + 1)
        )
        return (
            tuple(sorted((*contacts, *(base / name for name in DECLARED_REPORT_NAMES)))),
            (contact_directory,),
        )
    raise ValueError(f"unsupported cleanup scope: {scope}")


def _managed_inventory(
    scope: CleanupScope,
    repository: Path,
    declared: tuple[Path, ...],
    directories: tuple[Path, ...],
) -> None:
    """Raise if a managed directory holds any entry that the scope does not declare."""
    sentinel: Path | None
    if scope is CleanupScope.FIGURES:
        base = repository / "results" / "figures"
        sentinel = None
        allowed: dict[Path, set[str]] = {base: set()}
    else:
        base = repository / "results" / "reports"
        sentinel = base / ".gitkeep"
        allowed = {base: {sentinel.name}}
    for directory in directories:
        allowed.setdefault(directory, set())
        allowed.setdefault(directory.parent, set()).add(directory.name)
    for target in declared:
        allowed.setdefault(target.parent, set()).add(target.name)

    for managed in sorted(allowed):
        metadata = _lstat_optional(managed)
        if metadata is None:
            continue
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise ValueError(f"declared cleanup ancestor is unsafe: {managed}")
        try:
            entries = tuple(sorted(managed.iterdir(), key=lambda path: path.name))
        except OSError as exc:
            raise CleanupError("cleanup discovery failed") from exc
        for entry in entries:
            if entry.name not in allowed[managed]:
                relative = entry.relative_to(repository).as_posix()
                raise ValueError(f"undeclared {scope.value} cleanup entry: {relative}")

    if sentinel is not None:
        metadata = _lstat_optional(sentinel)
        if metadata is not None and not stat.S_ISREG(metadata.st_mode):
            raise ValueError("documented cleanup sentinel must be regular")


def resolve_cleanup_targets(scope: CleanupScope, root: Path) -> tuple[Path, ...]:
    """Return the existing declared files for one scope after every safety check."""
    if type(scope) is not CleanupScope:
        raise TypeError("scope must be an exact CleanupScope")
    repository = _repository_root(root)
    declared, directories = _scope_declarations(scope, repository)
    targets = _declared_existing_targets(declared, directories, repository)
    _managed_inventory(scope, repository, declared, directories)
    _validated_identities(targets, repository)
    return targets


def _validated_identities(
    targets: tuple[Path, ...], repository: Path
) -> dict[Path, tuple[int, int]]:
    """Check every target and record its device and inode before the first unlink."""
    identities: dict[Path, tuple[int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for target in targets:
        _assert_no_symlink_chain(target, repository)
        metadata = _lstat_optional(target)
        if metadata is None or not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"cleanup target must be a regular file: {target}")
        identity = (metadata.st_dev, metadata.st_ino)
        if identity in seen:
            raise ValueError(f"duplicate filesystem identity in cleanup set: {target}")
        seen.add(identity)
        identities[target] = identity
    return identities


def _directory_identities(
    repository: Path, targets: tuple[Path, ...], directories: tuple[Path, ...]
) -> dict[Path, tuple[int, int]]:
    """Record the device and inode of every existing directory that cleanup touches."""
    paths = {repository}
    for path in (*targets, *directories):
        parent = path if path in directories else path.parent
        while parent != repository:
            paths.add(parent)
            parent = parent.parent
    identities: dict[Path, tuple[int, int]] = {}
    for path in sorted(paths):
        metadata = _lstat_optional(path)
        if metadata is None:
            continue
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise ValueError(f"declared cleanup ancestor is unsafe: {path}")
        identities[path] = (metadata.st_dev, metadata.st_ino)
    return identities


def _directory_flags() -> int:
    """Return the no-follow flags for opening directories, or raise if unsupported."""
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise CleanupError("descriptor-relative cleanup is unavailable")
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)


def _open_authenticated_parent(
    target: Path,
    repository: Path,
    identities: dict[Path, tuple[int, int]],
) -> int:
    """Open the target's parent without following symlinks, checking each component's inode."""
    flags = _directory_flags()
    descriptor = os.open(repository, flags)
    try:
        root_metadata = os.fstat(descriptor)
        if (root_metadata.st_dev, root_metadata.st_ino) != identities[repository]:
            raise CleanupError("cleanup directory attachment changed")
        current = repository
        for part in target.parent.relative_to(repository).parts:
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
            current = current / part
            metadata = os.fstat(descriptor)
            if (metadata.st_dev, metadata.st_ino) != identities.get(current):
                raise CleanupError("cleanup directory attachment changed")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _attachment_matches(path: Path, identity: tuple[int, int]) -> bool:
    """Return whether ``path`` still names the directory inode recorded for it."""
    metadata = _lstat_optional(path)
    return (
        metadata is not None
        and not stat.S_ISLNK(metadata.st_mode)
        and (metadata.st_dev, metadata.st_ino) == identity
    )


def _unlink_authenticated(
    target: Path,
    repository: Path,
    target_identity: tuple[int, int],
    directory_identities: dict[Path, tuple[int, int]],
) -> None:
    """Unlink the recorded inode and raise if the entry was swapped just before removal."""
    descriptor = _open_authenticated_parent(target, repository, directory_identities)
    target_descriptor = -1
    try:
        target_flags = (
            os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        target_descriptor = os.open(target.name, target_flags, dir_fd=descriptor)
        metadata = os.fstat(target_descriptor)
        observed_identity = (metadata.st_dev, metadata.st_ino)
        if not stat.S_ISREG(metadata.st_mode) or observed_identity != target_identity:
            raise CleanupError("cleanup target identity changed")
        parent_identity = directory_identities[target.parent]
        if not _attachment_matches(target.parent, parent_identity):
            raise CleanupError("cleanup directory attachment changed")
        os.unlink(target.name, dir_fd=descriptor)
        remaining = os.fstat(target_descriptor)
        try:
            os.stat(target.name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            entry_missing = True
        else:
            entry_missing = False
        if remaining.st_nlink != metadata.st_nlink - 1 or not entry_missing:
            raise CleanupError("authenticated cleanup target was not removed")
        if not _attachment_matches(target.parent, parent_identity):
            raise _AttachmentChanged
    finally:
        if target_descriptor >= 0:
            os.close(target_descriptor)
        os.close(descriptor)


def _rename_no_replace(source: str, destination: str, source_fd: int, destination_fd: int) -> None:
    """Rename one entry relative to directory descriptors, failing if the destination exists."""
    try:
        library = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "darwin":
            rename = library.renameatx_np
            flags = 0x00000004  # RENAME_EXCL
        elif sys.platform.startswith("linux"):
            rename = library.renameat2
            flags = 0x00000001  # RENAME_NOREPLACE
        else:
            raise CleanupError("no-replace directory quarantine is unavailable")
    except (AttributeError, OSError) as exc:
        raise CleanupError("no-replace directory quarantine is unavailable") from exc
    rename.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    rename.restype = ctypes.c_int
    result = rename(
        source_fd,
        os.fsencode(source),
        destination_fd,
        os.fsencode(destination),
        flags,
    )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _rmdir_authenticated(
    directory: Path,
    repository: Path,
    identities: dict[Path, tuple[int, int]],
) -> None:
    """Move one checked empty directory into a quarantine directory, then remove it.

    A directory that is not empty is left in place.
    """
    descriptor = _open_authenticated_parent(directory, repository, identities)
    child = -1
    quarantine = f".hrgaming-cleanup-{secrets.token_hex(16)}"
    quarantine_descriptor = -1
    quarantine_identity: tuple[int, int] | None = None
    primary: BaseException | None = None
    recovery_failure: CleanupError | None = None
    try:
        metadata = os.stat(directory.name, dir_fd=descriptor, follow_symlinks=False)
        identity = identities[directory]
        if not stat.S_ISDIR(metadata.st_mode) or (metadata.st_dev, metadata.st_ino) != identity:
            raise CleanupError("cleanup directory attachment changed")
        child = os.open(directory.name, _directory_flags(), dir_fd=descriptor)
        if os.listdir(child):
            os.close(child)
            child = -1
            os.close(descriptor)
            return
        if not _attachment_matches(
            directory.parent, identities[directory.parent]
        ) or not _attachment_matches(directory, identity):
            raise CleanupError("cleanup directory attachment changed")

        os.mkdir(quarantine, mode=0o700, dir_fd=descriptor)
        reserved = os.stat(quarantine, dir_fd=descriptor, follow_symlinks=False)
        if not stat.S_ISDIR(reserved.st_mode):
            raise CleanupError("cleanup quarantine reservation changed")
        quarantine_identity = (reserved.st_dev, reserved.st_ino)
        quarantine_descriptor = os.open(quarantine, _directory_flags(), dir_fd=descriptor)
        opened = os.fstat(quarantine_descriptor)
        if (opened.st_dev, opened.st_ino) != quarantine_identity or os.listdir(
            quarantine_descriptor
        ):
            raise CleanupError("cleanup quarantine reservation changed")

        current = os.stat(directory.name, dir_fd=descriptor, follow_symlinks=False)
        if not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != identity:
            raise CleanupError("cleanup directory attachment changed")
        _rename_no_replace(
            directory.name,
            "target",
            descriptor,
            quarantine_descriptor,
        )
        quarantined = os.stat("target", dir_fd=quarantine_descriptor, follow_symlinks=False)
        if (
            not stat.S_ISDIR(quarantined.st_mode)
            or (quarantined.st_dev, quarantined.st_ino) != identity
        ):
            raise CleanupError("authenticated cleanup directory was not quarantined")
        try:
            os.stat(directory.name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            source_missing = True
        else:
            source_missing = False
        if not source_missing:
            raise CleanupError("cleanup directory source remained after quarantine")
        if not _attachment_matches(directory.parent, identities[directory.parent]):
            raise CleanupError("cleanup directory attachment changed")

        os.rmdir("target", dir_fd=quarantine_descriptor)
        try:
            os.stat("target", dir_fd=quarantine_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            target_missing = True
        else:
            target_missing = False
        if not target_missing:
            raise CleanupError("authenticated cleanup directory was not removed")
        if not _attachment_matches(directory.parent, identities[directory.parent]):
            raise CleanupError("cleanup directory attachment changed")
    except BaseException as exc:
        primary = exc
    try:
        if quarantine_descriptor >= 0:
            entries = os.listdir(quarantine_descriptor)
            if primary is not None and entries == ["target"]:
                try:
                    os.stat(directory.name, dir_fd=descriptor, follow_symlinks=False)
                except FileNotFoundError:
                    _rename_no_replace(
                        "target",
                        directory.name,
                        quarantine_descriptor,
                        descriptor,
                    )
                    entries = os.listdir(quarantine_descriptor)
            if entries:
                raise CleanupError("cleanup quarantine recovery failed")
        if quarantine_identity is not None:
            attached = os.stat(quarantine, dir_fd=descriptor, follow_symlinks=False)
            if (
                not stat.S_ISDIR(attached.st_mode)
                or (attached.st_dev, attached.st_ino) != quarantine_identity
            ):
                raise CleanupError("cleanup quarantine attachment changed")
            os.rmdir(quarantine, dir_fd=descriptor)
    except (CleanupError, OSError) as exc:
        recovery_failure = CleanupError("cleanup quarantine recovery failed")
        recovery_failure.__cause__ = exc
    finally:
        if quarantine_descriptor >= 0:
            os.close(quarantine_descriptor)
        if child >= 0:
            os.close(child)
        os.close(descriptor)
    if primary is not None:
        if recovery_failure is not None:
            raise primary.with_traceback(primary.__traceback__) from recovery_failure
        raise primary.with_traceback(primary.__traceback__)
    if recovery_failure is not None:
        raise recovery_failure


def _prune_declared_figure_directories(
    repository: Path,
    directories: tuple[Path, ...],
    identities: dict[Path, tuple[int, int]],
    *,
    deleted: int,
    total: int,
) -> None:
    """Remove the declared directories that are empty, deepest first.

    These are the figure format and group directories, or the report contact-sheet
    directory.
    """
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        if directory not in identities or _lstat_optional(directory) is None:
            continue
        try:
            _rmdir_authenticated(directory, repository, identities)
        except (CleanupError, OSError) as exc:
            raise CleanupError(
                f"cleanup pruning failed after deleting {deleted} of {total} targets"
            ) from exc


def clean_generated(scope: CleanupScope, root: Path) -> tuple[Path, ...]:
    """Delete one scope's checked files and return them.

    If a deletion fails, the error states how many targets were already deleted.
    """
    repository = _repository_root(root)
    declared, directories = _scope_declarations(scope, repository)
    targets = _declared_existing_targets(declared, directories, repository)
    _managed_inventory(scope, repository, declared, directories)
    identities = _validated_identities(targets, repository)
    directory_identities = _directory_identities(repository, targets, directories)
    deleted = 0
    for target in targets:
        try:
            _unlink_authenticated(target, repository, identities[target], directory_identities)
        except _AttachmentChanged as exc:
            deleted += 1
            raise CleanupError(
                f"cleanup deletion failed after {deleted} of {len(targets)} targets"
            ) from exc
        except (CleanupError, OSError) as exc:
            raise CleanupError(
                f"cleanup deletion failed after {deleted} of {len(targets)} targets"
            ) from exc
        deleted += 1
    if directories:
        _prune_declared_figure_directories(
            repository,
            directories,
            directory_identities,
            deleted=deleted,
            total=len(targets),
        )
    return targets
