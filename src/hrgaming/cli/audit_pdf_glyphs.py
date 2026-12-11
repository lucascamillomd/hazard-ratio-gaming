"""Audit the rendered text runs in every canonical PDF declared in the figure mapping."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from hrgaming.figures.common.part_contract import load_figure_identifier_mapping
from hrgaming.figures.common.registry import expected_publication_assets
from hrgaming.figures.common.rendered_qa import audit_pdf_bytes
from hrgaming.io import publish_bytes, resolved_destination
from hrgaming.paths import ROOT


def audit_all_pdfs(root: Path) -> dict[str, object]:
    """Audit every canonical PDF and fail if any input is missing or unreadable."""
    mapping = load_figure_identifier_mapping()
    records: list[dict[str, object]] = []
    for asset in mapping.assets:
        relative = asset.format_paths["pdf"]
        path = root / relative
        try:
            audit = audit_pdf_bytes(path.read_bytes())
        except (OSError, ValueError) as exc:
            records.append({"path": relative, "status": "fail", "error": str(exc)})
            continue
        records.append(
            {
                "path": relative,
                "status": (
                    "pass"
                    if audit.auditable and not audit.warnings and audit.below_minimum_count == 0
                    else "fail"
                ),
                **asdict(audit),
            }
        )
    return {
        "minimum_pt": 5.5,
        "expected_pdfs": expected_publication_assets(),
        "audited_pdfs": len(records),
        "status": "pass"
        if len(records) == expected_publication_assets()
        and all(record["status"] == "pass" for record in records)
        else "fail",
        "records": records,
    }


def _reject_constant(constant: str) -> object:
    raise ValueError(f"staged audit report contains non-JSON constant {constant}")


def write_report(output: Path, report: Mapping[str, object]) -> None:
    """Check one strict-JSON audit report, then publish it through the guarded publisher.

    ``hrgaming.io.publish_bytes`` refuses a merged publication table (by any spelling) as
    the destination, so an audit cannot overwrite one when given it as ``--output``.
    """
    payload = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    json.loads(payload, parse_constant=_reject_constant)
    output.parent.mkdir(parents=True, exist_ok=True)
    publish_bytes({resolved_destination(output): payload})


def main() -> int:
    """Write or print the PDF audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_all_pdfs(args.root)
    if args.output is None:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        write_report(args.output, report)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
