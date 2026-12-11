"""Build the QA report for all publication figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hrgaming.figures.common.qa_report import build_figure_qa, render_figure_qa
from hrgaming.io import publish_bytes, resolved_destination
from hrgaming.paths import REPORTS, ROOT


def main() -> int:
    """Validate the supplied audit evidence, then publish the figure QA report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--visual-observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPORTS / "figure_qa.json")
    args = parser.parse_args()
    source_audit = json.loads(args.source_audit.read_text(encoding="utf-8"))
    visual = json.loads(args.visual_observations.read_text(encoding="utf-8"))
    report = build_figure_qa(
        ROOT,
        source_audit=source_audit,
        visual_evidence=visual,
        visual_evidence_path=args.visual_observations.resolve(),
    )
    if report["overall_status"] != "pass":
        raise RuntimeError("figure QA cannot publish until every automated and visual check passes")
    publish_bytes({resolved_destination(args.output): render_figure_qa(report)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
