"""Freeze GDC assay identities and case submitter barcodes for TCGA-NORMAL."""

import argparse
from pathlib import Path

import requests

from hrgaming.configuration import load_analysis
from hrgaming.tcga_normal.manifest import (
    DEFAULT_AUDIT_PATH,
    DEFAULT_MANIFEST_PATH,
    freeze_tcga_normal_manifest,
)


def main() -> None:
    """Query the configured GDC release, then publish the validated manifest and audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_PATH)
    args = parser.parse_args()
    with requests.Session() as session:
        freeze_tcga_normal_manifest(
            args.manifest, args.audit, cfg=load_analysis().tcga_normal, session=session
        )
    print(f"Frozen {args.manifest} and {args.audit}")


if __name__ == "__main__":
    main()
