"""Descriptive normal-tissue audits with no role in model or cohort eligibility."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from hrgaming.configuration import TcgaNormalAnalysisConfig
from hrgaming.tcga_normal.clinical import join_cdr
from hrgaming.tcga_normal.contracts import TcgaNormalManifest


def normal_tissue_audits(
    manifest: TcgaNormalManifest,
    selected: pd.DataFrame,
    phenotype: pd.DataFrame,
    cdr: pd.DataFrame,
    cfg: TcgaNormalAnalysisConfig,
) -> pd.DataFrame:
    """Audit stage, repeated samples, project identity, OS use and date availability.

    Date counts refer only to fields present in the frozen inputs. field_present
    distinguishes an uncollected field from one observed with no valid values.
    No collection or surgery date is substituted for diagnosis time.
    """
    rows = []

    def add(project, metric, count, recommendation="", field_present=True):
        rows.append(
            dict(
                project_id=project,
                metric=metric,
                count=pd.NA if pd.isna(count) else int(count),
                cdr_os_recommendation=recommendation,
                field_present=field_present,
            )
        )

    records = pd.DataFrame([asdict(r) for r in manifest.records])
    samples = records.drop_duplicates(["case_id", "sample_id"])
    add("ALL", "cases_with_multiple_normal_samples", samples.groupby("case_id").size().gt(1).sum())
    add("ALL", "cases_in_two_projects", records.groupby("case_id").project_id.nunique().gt(1).sum())
    joined = join_cdr(selected, cdr)
    eligible = joined.loc[joined.sample_id.isin(phenotype.sample_id)]
    flagged = []
    for project in sorted(selected.project_id.unique()):
        if project not in cfg.cdr_os_recommendation:
            raise ValueError(f"cdr_os_recommendation missing project {project}")
        recommendation = cfg.cdr_os_recommendation[project]
        ph = phenotype.loc[phenotype.project_id.eq(project)]
        clinical = eligible.loc[eligible.project_id.eq(project)]
        is_flagged = recommendation != "recommended"
        flagged.append((len(ph), int(ph.event.sum())) if is_flagged else (0, 0))
        add(project, "eligible_patients", len(ph), recommendation)
        add(project, "os_deaths", ph.event.sum(), recommendation)
        add(
            project,
            "stage_available",
            clinical.ajcc_pathologic_tumor_stage.notna().sum(),
            recommendation,
        )
        add(project, "os_flagged_patients", len(ph) if is_flagged else 0, recommendation)
        add(project, "os_flagged_deaths", ph.event.sum() if is_flagged else 0, recommendation)
    add("ALL", "os_flagged_patients", sum(n for n, _ in flagged))
    add("ALL", "os_flagged_deaths", sum(d for _, d in flagged))
    fields = sorted(
        {"days_to_collection"}
        | {
            col
            for col in eligible.columns
            if "procurement" in col.lower() or "surgery" in col.lower()
        }
    )
    for field in fields:
        present = field in eligible.columns
        if present:
            numeric = pd.to_numeric(eligible[field], errors="coerce")
            available = (
                numeric.notna() & np.isfinite(numeric)
                if field == "days_to_collection"
                else eligible[field].notna()
            )
        else:
            add("ALL", field + "_available", pd.NA, field_present=False)
            add("ALL", field + "_missing", pd.NA, field_present=False)
            continue
        add("ALL", field + "_available", available.sum(), field_present=present)
        add("ALL", field + "_missing", (~available).sum(), field_present=present)
    add("ALL", "procurement_or_surgery_fields_present", len(fields) - 1)
    return pd.DataFrame(rows)
