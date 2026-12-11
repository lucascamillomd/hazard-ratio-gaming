"""Delete generated artifacts, touching only those the cleanup scopes declare."""

from __future__ import annotations

import argparse

from hrgaming.cleanup import CleanupScope, clean_generated
from hrgaming.paths import ROOT


def main() -> None:
    """Parse one cleanup scope and delete its declared artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=tuple(scope.value for scope in CleanupScope))
    args = parser.parse_args()
    removed = clean_generated(CleanupScope(args.scope), ROOT)
    print(f"Removed {len(removed)} declared {args.scope} files.")


if __name__ == "__main__":
    main()
