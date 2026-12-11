"""Verify the paired TCGA-SKCM selection and DNAm products, and optionally write reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import hrgaming.tcga_skcm.verification as verification
from hrgaming.configuration import EffectiveAnalysisConfig, analysis_config_paths, load_analysis
from hrgaming.producer_provenance import build_producer_context, output_payloads
from hrgaming.stage_logging import run_stage
from hrgaming.stage_provenance import StageContext, publish_stage

_STANDARD_INSPECTION_RELATIVE = "results/reports/stage_08_inspect_tcga_skcm.json"


def _parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse the repository root and the flag that publishes inspection reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="publish deterministic lightweight provenance and verification reports",
    )
    return parser.parse_args(arguments)


def _run(
    root: Path,
    analysis: EffectiveAnalysisConfig,
    inspect: bool,
    context: StageContext | None = None,
    inventory: verification.TcgaVerificationInputInventory | None = None,
) -> None:
    """Verify the bundle, optionally publish reports, and print a summary line."""
    report = (
        verification.verify_tcga_bundle(root, analysis)
        if inventory is None
        else verification.verify_tcga_bundle(root, analysis, inventory)
    )
    if inspect:
        if context is None:
            verification.publish_inspection_reports(root, report)
        else:
            publish_stage(
                output_payloads(verification.serialize_inspection_reports(root, report)),
                root / _STANDARD_INSPECTION_RELATIVE,
                context,
            )
    print(
        "TCGA-SKCM verified: "
        f"selected={report.selected_count}, complete={report.complete_case_count}, "
        f"events={report.event_count}, frames={len(report.frame_vectors)}"
    )


def main(arguments: list[str] | None = None) -> None:
    """Run the verification under stage logging of its declared inputs and outputs."""
    args = _parse_args(arguments)
    root = args.root.resolve()
    analysis = load_analysis(root / "config/analysis")
    reports = root / "results/reports"
    inventory: verification.TcgaVerificationInputInventory | None = None
    outputs: tuple[Path, ...] = ()
    context: StageContext | None = None
    if args.inspect:
        inventory = verification.resolve_verification_input_inventory(root, analysis)
        outputs = (
            reports / "tcga_skcm_provenance.json",
            reports / "tcga_skcm_verification.json",
        )
        context = build_producer_context(
            "08.inspect_tcga_skcm",
            analysis,
            inputs=inventory.inputs,
            input_identities=(
                *inventory.manifest_input_identities,
                *inventory.model_pin_identities,
            ),
            implementation_sources=(Path(__file__), *inventory.implementation_sources),
            package_names=(
                "hrgaming",
                "numpy",
                "pandas",
                "lifelines",
                "pyarrow",
                "huggingface_hub",
                "cpgpt",
                "pyaging",
            ),
            root=root,
        )
    run_stage(
        "08-verify-tcga-skcm",
        lambda: _run(root, analysis, args.inspect, context, inventory),
        log_dir=root / "logs",
        config_paths=(
            *analysis_config_paths(root),
            root / "config/tcga_skcm_manifest.json",
            root / "config/tcga_skcm_manifest_audit.json",
            root / "config/pyaging_models.json",
            root / "config/cpgpt_artifacts.json",
        ),
        inputs=(
            inventory.inputs
            if inventory is not None
            else (
                root / "data/raw/TCGA-SKCM",
                root / "data/interim/TCGA-SKCM",
                root / "data/processed/TCGA-SKCM",
                reports,
            )
        ),
        outputs=outputs,
        effective_config_hash=analysis.effective_sha256,
        overrides=analysis.overrides,
        logging_config=analysis.run,
    )


if __name__ == "__main__":
    main()
