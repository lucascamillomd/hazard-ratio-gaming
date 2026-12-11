"""Rebuild and verify figures in a disposable detached Git worktree."""

from __future__ import annotations

import sys
from pathlib import Path

from hrgaming.paths import ROOT
from hrgaming.verification_cleanroom import verify_figures_in_disposable_worktree


def main() -> None:
    """Run the figure verification in a fresh worktree with the current interpreter."""
    verify_figures_in_disposable_worktree(ROOT, Path(sys.executable))


if __name__ == "__main__":
    main()
