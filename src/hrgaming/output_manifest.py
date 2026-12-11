"""List, hash and render the publication outputs under ``results/`` as a Markdown manifest.

The manifest covers ``results/figures``, ``results/tables`` and ``results/figure_data``.
It leaves out ``results/reports``, where the manifest itself is written.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterable
from pathlib import Path

from hrgaming.secure_files import read_regular_bytes, regular_file_inventory
from hrgaming.source_data_contracts import canonical_source_readme_paths

OUTPUT_FAMILIES = ("figures", "tables", "figure_data")


def publication_output_paths(root: Path) -> tuple[str, ...]:
    """Return the sorted repository-relative paths of the regular files under the publication roots.

    The roots are :data:`OUTPUT_FAMILIES` below ``root/results``. The function skips the
    canonical source-data README files, only reads the directories, and does not create
    a missing root.

    Raises:
        OSError: If a result root cannot be read.
    """
    readmes = canonical_source_readme_paths()
    paths = {
        path
        for family in OUTPUT_FAMILIES
        for path in regular_file_inventory(root, f"results/{family}")
        if path not in readmes
    }
    return tuple(sorted(paths))


def render_output_manifest(root: Path, relative_paths: Iterable[str]) -> str:
    """Hash the given publication outputs and render the manifest as Markdown.

    ``relative_paths`` are relative to ``root``. The function reads each file to hash it
    and writes nothing. The Markdown is deterministic and ends in one newline.

    Raises:
        ValueError: If a path is repeated or lies outside the publication roots.
        OSError: If an output cannot be read.
    """
    normalized = tuple(Path(path).as_posix() for path in relative_paths)
    if len(normalized) != len(set(normalized)):
        raise ValueError("publication output paths must be unique")
    sections: list[tuple[str, list[tuple[str, str]]]] = []
    included: set[str] = set()
    for family in OUTPUT_FAMILIES:
        prefix = f"results/{family}/"
        paths = sorted(path for path in normalized if path.startswith(prefix))
        entries = [
            (path, hashlib.sha256(read_regular_bytes(root, path)).hexdigest()) for path in paths
        ]
        sections.append((f"results/{family}", entries))
        included.update(paths)
    if included != set(normalized):
        raise ValueError("publication output paths must stay within declared result roots")

    lines = ["# Output manifest", "", f"Total files: {len(normalized)}", ""]
    for label, entries in sections:
        lines.append(f"## {label} ({len(entries)} file{'' if len(entries) == 1 else 's'})")
        lines.append("")
        if entries:
            lines.append("| path | sha256 |")
            lines.append("| --- | --- |")
            lines.extend(f"| {path} | {digest} |" for path, digest in entries)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def validate_output_manifest(
    root: Path, relative_paths: Collection[str], manifest_path: Path
) -> None:
    """Check that a manifest lists exactly the current publication outputs and their hashes.

    The function checks the manifest's path rows first, so a malformed, duplicate or
    missing row fails before any file is hashed. It then renders the expected manifest
    and compares it byte for byte with ``manifest_path``, which covers every SHA-256,
    section count, header, row order and the trailing newline. It never rewrites the
    manifest or the outputs.

    Raises:
        ValueError: If the manifest cannot be read or its rows, counts or hashes differ
            from the current outputs.
    """
    expected_paths = tuple(sorted(Path(path).as_posix() for path in relative_paths))
    if len(expected_paths) != len(set(expected_paths)):
        raise ValueError("deterministic output manifest input paths are duplicated")
    try:
        text = read_regular_bytes(manifest_path.parent, manifest_path.name).decode("utf-8")
    except (UnicodeError, ValueError) as exc:
        raise ValueError("deterministic output manifest is missing or unreadable") from exc
    rows = [line for line in text.splitlines() if line.startswith("| results/")]
    parsed_paths: list[str] = []
    for row in rows:
        fields = row.split("|")
        if len(fields) != 4 or fields[0] or fields[3]:
            raise ValueError("deterministic output manifest contains a malformed row")
        parsed_paths.append(fields[1].strip())
    if (
        len(parsed_paths) != len(expected_paths)
        or len(parsed_paths) != len(set(parsed_paths))
        or set(parsed_paths) != set(expected_paths)
    ):
        raise ValueError("deterministic output manifest path rows are not exact")
    try:
        expected = render_output_manifest(root, expected_paths)
    except (OSError, ValueError) as exc:
        raise ValueError("deterministic output manifest cannot inventory current outputs") from exc
    if text != expected:
        raise ValueError("deterministic output manifest contents or SHA-256 values are stale")
