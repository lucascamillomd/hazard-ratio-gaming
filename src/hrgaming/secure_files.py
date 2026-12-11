"""Descriptor-bound no-follow reads for publication verification."""

from __future__ import annotations

import os
import stat
from pathlib import Path, PurePosixPath

_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK


def _identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    """Return the fields that must remain stable for one verified entry."""
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _relative_parts(relative: str | Path) -> tuple[str, ...]:
    """Return the parts of an exact repository-relative POSIX path, rejecting any traversal."""
    text = relative.as_posix() if isinstance(relative, Path) else str(relative)
    path = PurePosixPath(text)
    if (
        path.is_absolute()
        or not path.parts
        or "\\" in text
        or path.as_posix() != text
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError("publication filesystem path must be exact and repository-relative")
    return path.parts


def _open_root(root: Path) -> tuple[int, os.stat_result]:
    """Open a real directory root without following its final component."""
    expected = os.lstat(root)
    if not stat.S_ISDIR(expected.st_mode):
        raise ValueError("publication filesystem root must be a regular directory")
    descriptor = os.open(root, _DIRECTORY_FLAGS)
    observed = os.fstat(descriptor)
    if _identity(observed) != _identity(expected):
        os.close(descriptor)
        raise ValueError("publication filesystem root changed during verification")
    return descriptor, expected


def read_regular_bytes(root: Path, relative: str | Path) -> bytes:
    """Read one stable regular file through a no-follow descriptor chain."""
    parts = _relative_parts(relative)
    descriptors: list[int] = []
    attachments: list[tuple[int, str, tuple[int, int, int, int, int, int]]] = []
    file_descriptor: int | None = None
    try:
        root_path = Path(root)
        root_descriptor, root_identity = _open_root(root_path)
        descriptors.append(root_descriptor)
        current = root_descriptor
        for component in parts[:-1]:
            expected = os.stat(component, dir_fd=current, follow_symlinks=False)
            if not stat.S_ISDIR(expected.st_mode):
                raise ValueError("publication filesystem parent must be a real directory")
            child = os.open(component, _DIRECTORY_FLAGS, dir_fd=current)
            if _identity(os.fstat(child)) != _identity(expected):
                os.close(child)
                raise ValueError("publication filesystem parent changed during verification")
            attachments.append((current, component, _identity(expected)))
            descriptors.append(child)
            current = child

        name = parts[-1]
        expected_file = os.stat(name, dir_fd=current, follow_symlinks=False)
        if not stat.S_ISREG(expected_file.st_mode):
            raise ValueError("publication filesystem payload must be a regular file")
        file_descriptor = os.open(name, _FILE_FLAGS, dir_fd=current)
        before = os.fstat(file_descriptor)
        if _identity(before) != _identity(expected_file):
            raise ValueError("publication filesystem payload changed before reading")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(file_descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(file_descriptor)
        attached_file = os.stat(name, dir_fd=current, follow_symlinks=False)
        if _identity(after) != _identity(before) or _identity(attached_file) != _identity(before):
            raise ValueError("publication filesystem payload changed while reading")
        for parent, component, identity in attachments:
            if _identity(os.stat(component, dir_fd=parent, follow_symlinks=False)) != identity:
                raise ValueError("publication filesystem parent changed while reading")
        data = b"".join(chunks)
        if len(data) != before.st_size:
            raise ValueError("publication filesystem payload size changed while reading")
        if _identity(os.lstat(root_path)) != _identity(root_identity):
            raise ValueError("publication filesystem root changed while reading")
        return data
    except OSError as exc:
        raise ValueError("publication filesystem entry is missing, linked, or unreadable") from exc
    finally:
        if file_descriptor is not None:
            os.close(file_descriptor)
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def regular_file_inventory(root: Path, relative_directory: str | Path) -> tuple[str, ...]:
    """List regular files recursively while rejecting links and special entries."""
    directory_parts = _relative_parts(relative_directory)
    descriptors: list[int] = []
    attachments: list[tuple[int, str, tuple[int, int, int, int, int, int]]] = []
    try:
        root_path = Path(root)
        root_descriptor, root_identity = _open_root(root_path)
        descriptors.append(root_descriptor)
        current = root_descriptor
        for component in directory_parts:
            expected = os.stat(component, dir_fd=current, follow_symlinks=False)
            if not stat.S_ISDIR(expected.st_mode):
                raise ValueError("publication filesystem subtree must be a real directory")
            child = os.open(component, _DIRECTORY_FLAGS, dir_fd=current)
            if _identity(os.fstat(child)) != _identity(expected):
                os.close(child)
                raise ValueError("publication filesystem subtree changed during inventory")
            attachments.append((current, component, _identity(expected)))
            descriptors.append(child)
            current = child

        files: list[str] = []

        def walk(directory_fd: int, prefix: tuple[str, ...]) -> None:
            for name in sorted(os.listdir(directory_fd)):
                entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                relative_parts = (*prefix, name)
                if stat.S_ISREG(entry.st_mode):
                    files.append(PurePosixPath(*relative_parts).as_posix())
                    continue
                if not stat.S_ISDIR(entry.st_mode):
                    raise ValueError(
                        "publication filesystem entries must be regular files or real directories"
                    )
                child = os.open(name, _DIRECTORY_FLAGS, dir_fd=directory_fd)
                try:
                    if _identity(os.fstat(child)) != _identity(entry):
                        raise ValueError(
                            "publication filesystem directory changed during inventory"
                        )
                    walk(child, relative_parts)
                    if _identity(
                        os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                    ) != _identity(entry):
                        raise ValueError(
                            "publication filesystem directory changed during inventory"
                        )
                finally:
                    os.close(child)

        walk(current, directory_parts)
        for parent, component, identity in attachments:
            if _identity(os.stat(component, dir_fd=parent, follow_symlinks=False)) != identity:
                raise ValueError("publication filesystem subtree changed during inventory")
        if _identity(os.lstat(root_path)) != _identity(root_identity):
            raise ValueError("publication filesystem root changed during inventory")
        return tuple(files)
    except OSError as exc:
        raise ValueError(
            "publication filesystem subtree is missing, linked, or unreadable"
        ) from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)
