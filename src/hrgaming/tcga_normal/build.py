"""Build and transactionally publish the pinned diagnosis-origin normal cohort."""

import hashlib
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

from hrgaming.configuration import TcgaNormalAnalysisConfig
from hrgaming.io import dataframe_csv_bytes, publish_bytes, sha256_file
from hrgaming.paths import tcga_normal_path
from hrgaming.tcga_normal.audits import normal_tissue_audits
from hrgaming.tcga_normal.cdr import read_cdr
from hrgaming.tcga_normal.clinical import (
    PHENOTYPE_COLUMNS,
    clinical_missingness,
    resolve_cdr_endpoints,
)
from hrgaming.tcga_normal.contracts import TcgaNormalManifest
from hrgaming.tcga_normal.selection import select_one_normal_per_case


@dataclass(frozen=True)
class CohortArtifacts:
    """Six reviewable cohort tables, each published under its field name."""

    selected_samples: pd.DataFrame
    phenotype: pd.DataFrame
    clinical_exclusions: pd.DataFrame
    missingness: pd.DataFrame
    attrition: pd.DataFrame
    audits: pd.DataFrame


def build_cohort(
    cfg: TcgaNormalAnalysisConfig, manifest: TcgaNormalManifest, cdr_path: Path
) -> CohortArtifacts:
    """Match the selected cases to the pinned workbook and reject any population change."""
    if sha256_file(cdr_path) != cfg.cdr_sha256:
        raise ValueError("cdr_sha256 differs from configured workbook identity")
    cdr = read_cdr(cdr_path)
    if len(cdr) != cfg.cdr_rows:
        raise ValueError(f"cdr_rows differs: {len(cdr)} != {cfg.cdr_rows}")
    selected, selection_audit = select_one_normal_per_case(manifest)
    missingness = clinical_missingness(selected, cdr)
    phenotype, exclusions = resolve_cdr_endpoints(selected, cdr)
    counts = {
        "rna_cases": len({r.case_id for r in manifest.records}),
        "ambiguous_samples": int(selection_audit.rule_code.eq("ambiguous_rna_files").sum()),
        "selected_cases": len(selected),
        "cdr_matches": int(selected.barcode.isin(cdr.bcr_patient_barcode).sum()),
        "scoring_cases": len(phenotype),
        "scoring_events": int(phenotype.event.sum()),
        "projects": phenotype.project_id.nunique(),
    }
    for metric, observed in counts.items():
        key = "expected_" + metric
        if observed != getattr(cfg, key):
            raise ValueError(f"{key} differs: {observed} != {getattr(cfg, key)}")
    sample_bytes = ("\n".join(sorted(phenotype.sample_id)) + "\n").encode("utf-8")
    if hashlib.sha256(sample_bytes).hexdigest() != cfg.screen_sample_ids_sha256:
        raise ValueError("screen_sample_ids_sha256 differs from eligible sample IDs")
    audits = normal_tissue_audits(manifest, selected, phenotype, cdr, cfg)
    if not selection_audit.empty:
        selection_rows = (
            selection_audit[["project_id", "rule_code"]].value_counts().reset_index(name="count")
        )
        selection_rows = selection_rows.rename(columns={"rule_code": "metric"})
        selection_rows["cdr_os_recommendation"] = ""
        selection_rows["field_present"] = True
        audits = pd.concat([audits, selection_rows], ignore_index=True)
    return CohortArtifacts(
        selected,
        phenotype,
        exclusions,
        missingness,
        pd.DataFrame([{"metric": key, "count": value} for key, value in counts.items()]),
        audits,
    )


def write_cohort(artifacts: CohortArtifacts, out_dir: Path | None = None) -> None:
    """Validate all CSV payloads before a crash-recoverable group publication."""
    destination = (
        tcga_normal_path("processed", "phenotype.csv").parent
        if out_dir is None
        else Path(out_dir).resolve()
    )
    payloads = {}
    for field in fields(artifacts):
        frame = getattr(artifacts, field.name)
        if field.name == "phenotype" and list(frame.columns) != list(PHENOTYPE_COLUMNS):
            raise ValueError(f"phenotype columns must equal {PHENOTYPE_COLUMNS}")
        keys = ("sample_id",) if field.name in {"selected_samples", "phenotype"} else ()
        payloads[destination / f"{field.name}.csv"] = dataframe_csv_bytes(
            frame,
            index=False,
            expected_columns=list(frame.columns),
            unique_keys=keys,
        )
    destination.mkdir(parents=True, exist_ok=True)
    publish_bytes(payloads)


def main(argv: list[str] | None = None) -> None:
    """Build the normal cohort using the heavy workflow's explicit paths."""
    import argparse

    from hrgaming.configuration import load_analysis
    from hrgaming.rule_logging import add_log_arguments, rule_log
    from hrgaming.tcga_normal.acquisition import CDR_FILE_NAME, verified_normal_inputs
    from hrgaming.tcga_normal.manifest import load_tcga_normal_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("cohort",))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gdc-manifest", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    add_log_arguments(parser)
    args = parser.parse_args(argv)
    with rule_log(args):
        cfg = load_analysis(args.analysis).tcga_normal
        manifest = load_tcga_normal_manifest(args.gdc_manifest)
        verified_normal_inputs(args.manifest, manifest)
        artifacts = build_cohort(cfg, manifest, args.manifest.parent / CDR_FILE_NAME)
        write_cohort(artifacts, args.output_dir)


if __name__ == "__main__":
    main()
