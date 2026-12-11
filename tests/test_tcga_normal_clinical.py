"""Diagnosis-origin clinical matching, missingness and coded eligibility exclusions."""

import pandas as pd
import pytest
from _tcga_normal_support import COLUMNS, manifest_rows, write_cdr


def test_read_cdr_resolves_workbook_sheet_and_sparse_cells(tmp_path):
    """Reading cannot assume sheet1, contiguous cells or installed Excel engines."""
    from hrgaming.tcga_normal.cdr import read_cdr

    path = write_cdr(tmp_path / "cdr.xlsx")
    cdr = read_cdr(path)
    assert list(cdr.columns) == COLUMNS
    assert cdr.bcr_patient_barcode.tolist() == ["TCGA-AB-0001", "TCGA-AB-0002"]
    assert cdr.loc[0, "OS.time"] == "10"
    assert pd.isna(cdr.loc[1, "gender"])


@pytest.mark.parametrize(
    ("column", "value", "code"),
    [
        ("age_at_initial_pathologic_diagnosis", None, "age_missing"),
        ("age_at_initial_pathologic_diagnosis", -1, "age_missing"),
        ("age_at_initial_pathologic_diagnosis", float("inf"), "age_missing"),
        ("gender", "unknown", "sex_missing"),
        ("OS", 2, "os_missing"),
        ("OS", None, "os_missing"),
        ("OS.time", 0, "os_time_nonpositive"),
        ("OS.time", None, "os_time_nonpositive"),
        ("OS.time", float("inf"), "os_time_nonpositive"),
    ],
)
def test_each_invalid_value_has_one_rule_row(column, value, code):
    """Each eligibility predicate produces a stable exclusion code."""
    from hrgaming.tcga_normal.clinical import resolve_cdr_endpoints
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    selected, _ = select_one_normal_per_case(manifest_rows(1))
    cdr = pd.DataFrame(
        [["TCGA-AB-0001", "BRCA", 0, "male", 0, 1, "Stage I"]], columns=pd.Index(COLUMNS)
    )
    cdr[column] = value
    ph, ex = resolve_cdr_endpoints(selected, cdr)
    assert ph.empty
    assert ex.rule_code.tolist() == [code]


def test_no_match_and_multiple_failures_are_all_recorded():
    """Unmatched cases retain a no-match code and all failed field predicates."""
    from hrgaming.tcga_normal.clinical import resolve_cdr_endpoints
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    selected, _ = select_one_normal_per_case(manifest_rows(1))
    ph, ex = resolve_cdr_endpoints(selected, pd.DataFrame(columns=pd.Index(COLUMNS)))
    assert ph.empty
    assert set(ex.rule_code) == {
        "no_cdr_match",
        "age_missing",
        "sex_missing",
        "os_missing",
        "os_time_nonpositive",
    }


def test_duplicate_cdr_barcode_raises():
    """A duplicate clinical join key must not multiply patients silently."""
    from hrgaming.tcga_normal.clinical import resolve_cdr_endpoints
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    selected, _ = select_one_normal_per_case(manifest_rows(1))
    cdr = pd.DataFrame(
        [["TCGA-AB-0001", "BRCA", 0, "male", 0, 1, "Stage I"]] * 2, columns=pd.Index(COLUMNS)
    )
    with pytest.raises(ValueError):
        resolve_cdr_endpoints(selected, cdr)


def test_clinical_join_rejects_barcode_shared_by_two_cases():
    """The clinical interface also rejects conflicting identity passed directly."""
    from hrgaming.tcga_normal.clinical import resolve_cdr_endpoints
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    selected, _ = select_one_normal_per_case(manifest_rows())
    selected["barcode"] = "TCGA-AB-0001"
    with pytest.raises(ValueError):
        resolve_cdr_endpoints(selected, pd.DataFrame(columns=pd.Index(COLUMNS)))
