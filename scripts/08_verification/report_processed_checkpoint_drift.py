#!/usr/bin/env python3
"""Report how the processed checkpoint differs from its adoption record."""

from __future__ import annotations

import json
from pathlib import Path

from hrgaming.checkpoint_drift import build_checkpoint_drift_report, render_drift_report
from hrgaming.configuration import load_analysis
from hrgaming.producer_provenance import build_producer_context, output_payload
from hrgaming.stage_provenance import publish_stage

ROOT = Path(__file__).resolve().parents[2]
ADOPTION = ROOT / "results" / "reports" / "processed_checkpoint_adoption.json"
DESTINATION = ROOT / "results" / "reports" / "processed_checkpoint_drift.json"
STANDARD_DESTINATION = ROOT / "results/reports/stage_08_report_processed_checkpoint_drift.json"


def main() -> int:
    """Publish the drift report without changing the checkpoint data or its adoption record."""
    analysis = load_analysis()
    context = build_producer_context(
        "08.report_processed_checkpoint_drift",
        analysis,
        inputs=(ADOPTION, ROOT / "data/processed"),
        implementation_sources=(Path(__file__), ROOT / "src/hrgaming/checkpoint_drift.py"),
        package_names=("hrgaming", "numpy", "pandas"),
    )
    adopted = json.loads(ADOPTION.read_text(encoding="utf-8"))
    report = build_checkpoint_drift_report(ROOT, adopted)
    mismatches = report.get("mismatches")
    if not isinstance(mismatches, list):
        raise ValueError("processed-checkpoint drift report mismatch inventory is invalid")
    publish_stage(
        (output_payload(DESTINATION, render_drift_report(report)),),
        STANDARD_DESTINATION,
        context,
    )
    print(f"OK: wrote {DESTINATION.relative_to(ROOT)} ({len(mismatches)} unresolved mismatch(es))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
