"""Pinned cohort artifacts, descriptive audits and transactional publication."""

import hashlib
from dataclasses import replace

import pandas as pd
import pytest
from _tcga_normal_support import manifest_rows, write_cdr

from hrgaming.configuration import load_analysis


def small_build(tmp_path, **changes):
    """Build a real two-case workbook with one clinically excluded case."""
    from hrgaming.tcga_normal.build import build_cohort

    path = write_cdr(tmp_path / "cdr.xlsx")
    cfg = replace(
        load_analysis().tcga_normal,
        cdr_rows=2,
        cdr_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        expected_rna_cases=2,
        expected_selected_cases=2,
        expected_cdr_matches=2,
        expected_scoring_cases=1,
        expected_scoring_events=1,
        expected_projects=1,
        screen_sample_ids_sha256=hashlib.sha256(
            b"00000000-0000-0000-0000-000000000065\n"
        ).hexdigest(),
    )
    return build_cohort(replace(cfg, **changes), manifest_rows(), path)


def test_build_reports_missingness_before_exclusion_and_writes_six_artifacts(tmp_path):
    """Complete-case filtering must retain denominator and diagnostic provenance."""
    from hrgaming.tcga_normal.build import write_cohort

    artifacts = small_build(tmp_path)
    assert len(artifacts.selected_samples) == 2
    assert artifacts.phenotype[["age_years", "female", "time_days", "event"]].values.tolist() == [
        [0, 1, 10, 1]
    ]
    missing = artifacts.missingness.set_index("field")
    assert missing.loc["gender", "total"] == 2
    assert missing.loc["gender", "missing"] == 1
    assert artifacts.clinical_exclusions.rule_code.tolist() == ["sex_missing"]
    attr = artifacts.attrition.set_index("metric")["count"]
    assert attr["cdr_matches"] == 2 and attr["scoring_cases"] == 1
    out = tmp_path / "processed"
    write_cohort(artifacts, out_dir=out)
    assert {p.name for p in out.iterdir()} == {
        f"{name}.csv"
        for name in (
            "selected_samples",
            "phenotype",
            "clinical_exclusions",
            "missingness",
            "attrition",
            "audits",
        )
    }
    assert (
        pd.read_csv(out / "phenotype.csv").sample_id.tolist()
        == artifacts.phenotype.sample_id.tolist()
    )


def test_audits_include_stage_flags_and_unavailable_procurement_fields(tmp_path):
    """An audit distinguishes absent date fields and reports eligible flagged deaths."""
    artifacts = small_build(tmp_path)
    audit = artifacts.audits.set_index(["project_id", "metric"])
    assert audit.loc[("TCGA-BRCA", "os_flagged_patients"), "count"] == 1
    assert audit.loc[("TCGA-BRCA", "os_flagged_deaths"), "count"] == 1
    assert audit.loc[("TCGA-BRCA", "stage_available"), "count"] == 1
    assert pd.isna(audit.loc[("ALL", "days_to_collection_available"), "count"])
    assert pd.isna(audit.loc[("ALL", "days_to_collection_missing"), "count"])
    assert not audit.loc[("ALL", "days_to_collection_missing"), "field_present"]
    assert not audit.loc[("ALL", "days_to_collection_available"), "field_present"]


def test_write_validation_failure_preserves_existing_group(tmp_path):
    """Invalid artifacts cannot replace any member of a valid published group."""
    from hrgaming.tcga_normal.build import write_cohort

    artifacts = small_build(tmp_path)
    out = tmp_path / "processed"
    write_cohort(artifacts, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    invalid = replace(artifacts, phenotype=pd.concat([artifacts.phenotype] * 2))
    with pytest.raises(ValueError):
        write_cohort(invalid, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_write_rejects_missing_phenotype_column(tmp_path):
    """Publication validates the declared phenotype schema before replacing files."""
    from hrgaming.tcga_normal.build import write_cohort

    artifacts = small_build(tmp_path)
    invalid = replace(artifacts, phenotype=artifacts.phenotype.drop(columns="time_days"))
    with pytest.raises(ValueError, match="columns"):
        write_cohort(invalid, tmp_path / "processed")


def test_build_rejects_project_count_mismatch(tmp_path):
    """The project count is checked on eligible patients, not the source inventory."""
    from hrgaming.tcga_normal.build import build_cohort

    path = write_cdr(
        tmp_path / "cdr.xlsx",
        rows=[
            ["TCGA-AB-0001", "BRCA", 20, "FEMALE", 1, 10, "Stage II"],
            ["TCGA-AB-0002", "BRCA", 45, "MALE", 0, 20, "Stage I"],
        ],
    )
    cfg = replace(
        load_analysis().tcga_normal,
        cdr_rows=2,
        cdr_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        expected_rna_cases=2,
        expected_selected_cases=2,
        expected_cdr_matches=2,
        expected_scoring_cases=2,
        expected_scoring_events=1,
        expected_projects=2,
    )
    with pytest.raises(ValueError, match="expected_projects"):
        build_cohort(cfg, manifest_rows(), path)


def test_audits_count_available_collection_and_surgery_fields(tmp_path):
    """Present metadata is counted on eligible patients, including zero collection day."""
    from hrgaming.tcga_normal.audits import normal_tissue_audits
    from hrgaming.tcga_normal.cdr import read_cdr
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    artifacts = small_build(tmp_path)
    selected, _ = select_one_normal_per_case(manifest_rows())
    selected["days_to_collection"] = [0, 10]
    cdr = read_cdr(tmp_path / "cdr.xlsx")
    cdr["surgery_date"] = ["2011-01-01", None]
    audit = normal_tissue_audits(
        manifest_rows(), selected, artifacts.phenotype, cdr, load_analysis().tcga_normal
    ).set_index(["project_id", "metric"])
    assert audit.loc[("ALL", "days_to_collection_available"), "count"] == 1
    assert audit.loc[("ALL", "days_to_collection_available"), "field_present"]
    assert audit.loc[("ALL", "surgery_date_available"), "count"] == 1
    assert audit.loc[("ALL", "procurement_or_surgery_fields_present"), "count"] == 1
