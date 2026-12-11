"""Metered, create-only acquisition of frozen normal-tissue RNA and TCGA-CDR."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import cast

import requests

from hrgaming.acquisition import (
    MANIFEST_NAME,
    DownloadSession,
    fetch_create_only,
    read_manifest,
    write_manifest,
)
from hrgaming.configuration import TcgaNormalAnalysisConfig
from hrgaming.tcga_normal.contracts import TcgaNormalManifest
from hrgaming.tcga_skcm.acquisition import _verified_existing, gdc_file_url
from hrgaming.tcga_skcm.contracts import GdcFileRecord, TcgaManifest

CDR_FILE_NAME = "TCGA-CDR-SupplementalTableS1.xlsx"


def _acquire(
    downloads: Sequence[tuple[str, str, str | None, int | None, str | None]],
    raw_dir: Path,
    session: DownloadSession | None,
) -> Path:
    destination = Path(raw_dir) / MANIFEST_NAME
    prior = read_manifest(destination) if destination.is_file() else {}
    records = {
        name: replace(record, path=(destination.parent / name).as_posix())
        for name, record in prior.items()
    }
    with nullcontext(session) if session is not None else requests.Session() as client:
        for name, url, md5, size, sha256 in downloads:
            path = destination.parent / name
            records[name] = (
                _verified_existing(
                    url,
                    path,
                    prior.get(name),
                    expected_md5=md5,
                    expected_size=size,
                    expected_sha256=sha256,
                )
                if path.exists()
                else fetch_create_only(
                    url,
                    path,
                    session=client,
                    expected_md5=md5,
                    expected_size=size,
                    expected_sha256=sha256,
                )
            )
    write_manifest(list(records.values()), destination)
    return destination


def acquire_tcga_normal(
    *, manifest: TcgaNormalManifest, raw_dir: Path, session: DownloadSession | None = None
) -> Path:
    """Verify or fetch each unique STAR file, then publish its acquisition record."""
    unique = {record.file_id: record for record in manifest.records}
    downloads = [
        (
            record.file_name,
            # The shared URL builder reads only gdc_api_base and file_id.
            gdc_file_url(cast(TcgaManifest, manifest), cast(GdcFileRecord, record)),
            record.md5sum,
            record.file_size,
            None,
        )
        for record in unique.values()
    ]
    return _acquire(downloads, raw_dir, session)


def acquire_tcga_cdr(
    *, cfg: TcgaNormalAnalysisConfig, raw_dir: Path, session: DownloadSession | None = None
) -> Path:
    """Acquire the SHA-256-pinned workbook and retain both CDR and RNA provenance."""
    _acquire([(CDR_FILE_NAME, cfg.cdr_url, None, None, cfg.cdr_sha256)], raw_dir, session)
    return Path(raw_dir) / CDR_FILE_NAME


def verified_normal_inputs(acquisition_manifest: Path, manifest: TcgaNormalManifest) -> None:
    """Authenticate all frozen assays against the acquired hashes before building."""
    from hrgaming.acquisition import verified_inputs

    records = read_manifest(acquisition_manifest)
    unique = {record.file_name: record for record in manifest.records}
    for name, frozen in unique.items():
        acquired = records.get(name)
        if acquired is None or (acquired.upstream_md5, acquired.size) != (
            frozen.md5sum,
            frozen.file_size,
        ):
            raise ValueError(f"TCGA-NORMAL acquisition differs from frozen file: {name}")
    verified_inputs(acquisition_manifest, [*unique, CDR_FILE_NAME])


def main(argv: Sequence[str] | None = None) -> None:
    """Acquire the frozen RNA inventory and pinned CDR workbook create-only."""
    import argparse

    from hrgaming.configuration import load_analysis
    from hrgaming.rule_logging import add_log_arguments, rule_log
    from hrgaming.tcga_normal.manifest import load_tcga_normal_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdc-manifest", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    if args.manifest.name != MANIFEST_NAME:
        parser.error(f"--manifest must be named {MANIFEST_NAME}")
    with rule_log(args):
        cfg = load_analysis(args.analysis).tcga_normal
        manifest = load_tcga_normal_manifest(args.gdc_manifest)
        acquire_tcga_normal(manifest=manifest, raw_dir=args.manifest.parent)
        acquire_tcga_cdr(cfg=cfg, raw_dir=args.manifest.parent)


if __name__ == "__main__":
    main()
