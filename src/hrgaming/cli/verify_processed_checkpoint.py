#!/usr/bin/env python3
"""Check the processed checkpoint against its adoption record, or write a new record."""

from __future__ import annotations

import argparse
from pathlib import Path

from hrgaming.io import publish_bytes, resolved_destination
from hrgaming.paths import REPORTS, ROOT
from hrgaming.processed_checkpoint import render_adoption_report, require_current_adoption


def verify_checkpoint(root: Path, destination: Path) -> None:
    """Raise if the current processed inputs differ from the adoption record.

    An adoption record in schema 2 (written before pyaging) is refused first, and the
    error names the step that replaces it.
    """
    if destination.is_file():
        require_current_adoption(destination)
    expected = render_adoption_report(root)
    if not destination.is_file() or destination.read_bytes() != expected:
        raise ValueError(
            "processed checkpoint differs from the user-adopted identity; "
            "do not rewrite the adoption report without renewed authorization"
        )


def main() -> int:
    """Check the committed adoption record, or write a new one when given ``--write``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="adopt the current exact bytes")
    args = parser.parse_args()
    destination = REPORTS / "processed_checkpoint_adoption.json"
    if args.write:
        publish_bytes({resolved_destination(destination): render_adoption_report(ROOT)})
        print(f"OK: wrote {destination.relative_to(ROOT)}")
        return 0
    verify_checkpoint(ROOT, destination)
    print("OK: processed checkpoint matches the explicit adopted identity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
