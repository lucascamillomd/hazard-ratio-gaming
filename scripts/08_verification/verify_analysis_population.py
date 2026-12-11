#!/usr/bin/env python3
"""Check the population of the declared analysis frames against the accepted golden contract."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from hrgaming.analysis_frames import iter_analysis_frames
from hrgaming.analysis_population_contract import (
    build_population_contract,
    render_population_contract,
    verify_population_contract,
)
from hrgaming.configuration import EffectiveAnalysisConfig, load_analysis
from hrgaming.io import publish_bytes
from hrgaming.paths import PROCESSED, REPORTS, ROOT
from hrgaming.producer_provenance import (
    build_producer_context,
    output_payload,
    scoped_manifest_path,
)
from hrgaming.stage_provenance import publish_stage

DEFAULT_GOLDEN = REPORTS / "analysis_population_golden.json"
STANDARD_ADOPTION = ROOT / "results/reports/stage_08_adopt_analysis_population.json"


def _parser() -> argparse.ArgumentParser:
    """Build the parser for the verify (default) and adopt modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN,
        help="accepted contract path (default: results/reports/analysis_population_golden.json)",
    )
    parser.add_argument(
        "--adopt",
        action="store_true",
        help="explicitly publish the current contract as the accepted golden",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build the current population contract, then verify it or adopt it as the golden."""
    args = _parser().parse_args(argv)
    analysis = load_analysis()
    context = (
        build_producer_context(
            "08.adopt_analysis_population",
            analysis,
            inputs=(PROCESSED, REPORTS / "processed_checkpoint_adoption.json"),
            implementation_sources=(
                Path(__file__),
                ROOT / "src/hrgaming/analysis_population_contract.py",
                ROOT / "src/hrgaming/analysis_frames.py",
            ),
            package_names=("hrgaming", "numpy", "pandas", "lifelines"),
        )
        if args.adopt and isinstance(analysis, EffectiveAnalysisConfig)
        else None
    )
    frames = list(iter_analysis_frames(analysis.tcga_skcm, analysis.pyaging, analysis.tcga_normal))
    contract = build_population_contract(frames, repository_mode=True)
    if args.adopt:
        payload = render_population_contract(contract)
        if context is None:
            publish_bytes({args.golden: payload})
        else:
            adoption_manifest = scoped_manifest_path(
                STANDARD_ADOPTION,
                output_root=args.golden,
                canonical_output_root=DEFAULT_GOLDEN,
                output_is_file=True,
            )
            adoption_manifest.parent.mkdir(parents=True, exist_ok=True)
            publish_stage(
                (output_payload(args.golden, payload),),
                adoption_manifest,
                context,
            )
        print(f"ADOPTED: {args.golden}")
    else:
        verify_population_contract(contract, args.golden)
        print(f"OK: analysis population matches {args.golden}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
