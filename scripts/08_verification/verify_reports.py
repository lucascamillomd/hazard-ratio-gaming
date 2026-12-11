"""Write the manifest of publication paths and SHA-256 digests, with no timestamps."""

from __future__ import annotations

import argparse
from pathlib import Path

from hrgaming.io import publish_bytes, resolved_destination
from hrgaming.output_manifest import publication_output_paths, render_output_manifest
from hrgaming.paths import ROOT


def main() -> int:
    """Build the output manifest and write it in one transaction.

    Returns exit code 0. I/O errors propagate to the caller.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="results/reports",
        help="Directory to write the manifest into (relative to the repo root unless absolute).",
    )
    args = parser.parse_args()

    out_arg = Path(args.out)
    out_dir = out_arg if out_arg.is_absolute() else ROOT / out_arg
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "output_manifest.md"

    paths = publication_output_paths(ROOT)
    manifest = render_output_manifest(ROOT, paths)

    publish_bytes({resolved_destination(destination): manifest.encode("utf-8")})

    label = destination.relative_to(ROOT) if destination.is_relative_to(ROOT) else destination
    print(f"OK: wrote {label} ({len(paths)} files across 3 roots).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
