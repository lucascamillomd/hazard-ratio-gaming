"""Verify the frozen TCGA-NORMAL bundle without downloading data or predicting clocks."""

import argparse
import json
from pathlib import Path

from hrgaming.tcga_normal.verification import verify_tcga_normal_bundle


def main(arguments: list[str] | None = None) -> None:
    """Verify the bundle under the given repository root and print its report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(arguments)
    print(json.dumps(verify_tcga_normal_bundle(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
