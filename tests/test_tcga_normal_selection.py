"""Outcome-blind selection must remove ambiguous RNA samples before case selection."""

from dataclasses import replace

import pytest
from _tcga_normal_support import manifest_rows


def test_ambiguous_sample_is_dropped_before_lexical_case_selection():
    """An ambiguous first sample cannot hide a later unambiguous normal sample."""
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    manifest = manifest_rows()
    first, second = manifest.records
    duplicate = replace(first, file_id=second.file_id, file_name=second.file_name)
    alternative = replace(second, case_id=first.case_id, submitter_id=first.submitter_id)
    selected, audit = select_one_normal_per_case(
        replace(manifest, records=(alternative, duplicate, first))
    )
    assert selected.sample_id.tolist() == [second.sample_id]
    assert audit[["sample_id", "rule_code"]].drop_duplicates().values.tolist() == [
        [first.sample_id, "ambiguous_rna_files"]
    ]


def test_lexically_smallest_sample_kept_independent_of_input_order():
    """Outcome-independent sample order determines the retained case representative."""
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    manifest = manifest_rows()
    a, b = manifest.records
    b = replace(b, case_id=a.case_id, submitter_id=a.submitter_id)
    selected, audit = select_one_normal_per_case(replace(manifest, records=(b, a)))
    assert selected.sample_id.tolist() == [a.sample_id]
    assert audit[["sample_id", "rule_code"]].values.tolist() == [
        [b.sample_id, "duplicate_normal_sample"]
    ]


@pytest.mark.parametrize("change", ["project", "barcode"])
def test_conflicting_case_identity_raises(change):
    """A case in two projects or a barcode mapping to two cases cannot be selected."""
    from hrgaming.tcga_normal.selection import select_one_normal_per_case

    m = manifest_rows()
    a, b = m.records
    b = (
        replace(b, case_id=a.case_id, project_id="TCGA-LUAD")
        if change == "project"
        else replace(b, submitter_id=a.submitter_id)
    )
    with pytest.raises(ValueError):
        select_one_normal_per_case(replace(m, records=(a, b)))
