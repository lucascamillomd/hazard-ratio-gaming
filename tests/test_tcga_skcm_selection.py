"""Outcome-blind paired-sample selection and scoring-subset contracts for TCGA-SKCM."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest

from hrgaming.tcga_skcm.contracts import GdcFileRecord
from hrgaming.tcga_skcm.selection import resolve_scoring_cohort, select_paired_tumours

SAMPLE_TYPE_PRECEDENCE = ("Primary Tumor", "Metastatic", "Additional Metastatic")


def _record(
    *,
    modality: str,
    case_id: str,
    sample_id: str,
    sample_type: str,
    suffix: str,
) -> GdcFileRecord:
    """Build one complete manifest record with hand-readable identifiers."""
    is_rna = modality == "rna"
    suffix_name = (
        "rna_seq.augmented_star_gene_counts.tsv" if is_rna else "methylation_array.level3betas.txt"
    )
    return GdcFileRecord(
        file_id=f"file-{suffix}",
        file_name=f"{suffix}.{suffix_name}",
        data_type=("Gene Expression Quantification" if is_rna else "Methylation Beta Value"),
        workflow_type="STAR - Counts" if is_rna else "Liftover",
        platform=None if is_rna else "Illumina Human Methylation 450",
        size_bytes=100,
        md5="0" * 32,
        case_id=case_id,
        sample_id=sample_id,
        sample_type=sample_type,
        analyte_id=f"analyte-{suffix}",
        aliquot_id=f"aliquot-{suffix}",
    )


def _pair(case_id: str, sample_id: str, sample_type: str) -> list[GdcFileRecord]:
    return [
        _record(
            modality="rna",
            case_id=case_id,
            sample_id=sample_id,
            sample_type=sample_type,
            suffix=f"rna-{sample_id}",
        ),
        _record(
            modality="dnam",
            case_id=case_id,
            sample_id=sample_id,
            sample_type=sample_type,
            suffix=f"dnam-{sample_id}",
        ),
    ]


def test_selection_requires_exact_sample_uuid_and_prefers_primary() -> None:
    """A case-only join or wrong precedence would retain the wrong biospecimen."""
    records = [
        *_pair("case-a", "sample-metastatic", "Metastatic"),
        *_pair("case-a", "sample-primary", "Primary Tumor"),
        *_pair("case-normal", "sample-solid-normal", "Solid Tissue Normal"),
        _record(
            modality="rna",
            case_id="case-unpaired",
            sample_id="sample-rna-only",
            sample_type="Primary Tumor",
            suffix="rna-only",
        ),
        _record(
            modality="dnam",
            case_id="case-unpaired",
            sample_id="sample-dnam-only",
            sample_type="Primary Tumor",
            suffix="dnam-only",
        ),
    ]

    selected = select_paired_tumours(records, SAMPLE_TYPE_PRECEDENCE)

    assert selected.loc[selected.case_id.eq("case-a"), "sample_id"].item() == "sample-primary"
    assert "sample-solid-normal" not in set(selected.sample_id)
    assert "case-unpaired" not in set(selected.case_id)
    assert selected.case_id.is_unique
    assert selected.columns.tolist() == [
        "case_id",
        "sample_id",
        "sample_type",
        "sample_type_precedence_rank",
        "case_tie_break_rank",
        "rna_file_id",
        "rna_analyte_id",
        "rna_aliquot_id",
        "dnam_file_id",
        "dnam_analyte_id",
        "dnam_aliquot_id",
    ]


@dataclass(frozen=True)
class _OutcomeDecoratedRecord(GdcFileRecord):
    outcome: int
    score: float


def _decorated_pair(*, sample_id: str, outcome: int, score: float) -> list[GdcFileRecord]:
    records = _pair("case-a", sample_id, "Metastatic")
    return [
        _OutcomeDecoratedRecord(**record.__dict__, outcome=outcome, score=score)
        for record in records
    ]


def test_selection_tie_breaks_by_sample_uuid_without_outcomes_or_scores() -> None:
    """Changing forbidden downstream values cannot alter stable UUID tie-breaking."""
    left_records = [
        *_decorated_pair(sample_id="sample-b", outcome=1, score=999.0),
        *_decorated_pair(sample_id="sample-a", outcome=0, score=-999.0),
    ]
    right_records = [
        *_decorated_pair(sample_id="sample-b", outcome=0, score=-999.0),
        *_decorated_pair(sample_id="sample-a", outcome=1, score=999.0),
    ]

    left = select_paired_tumours(left_records, SAMPLE_TYPE_PRECEDENCE)
    right = select_paired_tumours(right_records, SAMPLE_TYPE_PRECEDENCE)

    pd.testing.assert_frame_equal(left, right)
    assert left.sample_id.tolist() == ["sample-a"]
    assert not {"outcome", "score"}.intersection(left.columns)


def test_selection_fails_on_multiple_same_modality_files_for_a_sample() -> None:
    """A second RNA file makes the exact molecular pair ambiguous."""
    records = _pair("case-a", "sample-a", "Primary Tumor")
    records.append(
        _record(
            modality="rna",
            case_id="case-a",
            sample_id="sample-a",
            sample_type="Primary Tumor",
            suffix="rna-duplicate",
        )
    )

    with pytest.raises(ValueError, match=r"multiple.*RNA.*sample-a"):
        select_paired_tumours(records, SAMPLE_TYPE_PRECEDENCE)


def test_selection_fails_when_exact_pair_disagrees_on_case_or_sample_type() -> None:
    """Cross-modality relationship drift cannot be resolved by arbitrary precedence."""
    rna, dnam = _pair("case-a", "sample-a", "Primary Tumor")
    drifted = replace(dnam, case_id="case-b", sample_type="Metastatic")

    with pytest.raises(ValueError, match="cross-modality relationship drift"):
        select_paired_tumours([rna, drifted], SAMPLE_TYPE_PRECEDENCE)


def test_selection_rejects_invalid_or_duplicate_precedence() -> None:
    """An incomplete or duplicate ordering could silently alter the selected cohort."""
    records = _pair("case-a", "sample-a", "Primary Tumor")

    with pytest.raises(ValueError, match="unique non-empty"):
        select_paired_tumours(records, ("Primary Tumor", "Primary Tumor"))


def test_scoring_cohort_is_phenotype_membership_in_selected_ledger_order() -> None:
    """Resolve only valid collection-origin cases without reordering the assay ledger."""
    selected = pd.DataFrame(
        {
            "case_id": ["case-c", "case-a", "case-b", "case-d", "case-e"],
            "sample_id": ["sample-c", "sample-a", "sample-b", "sample-d", "sample-e"],
        }
    )
    phenotype = pd.DataFrame(
        {
            "case_id": ["case-e", "case-c", "case-b"],
            "sample_id": ["sample-e", "sample-c", "sample-b"],
            "age_years": [70.0, 50.0, 60.0],
            "time_days": [300.0, 100.0, 200.0],
            "event": [1, 0, 1],
            "sex_at_birth": ["female", "male", "female"],
        }
    )

    cohort = resolve_scoring_cohort(
        selected,
        phenotype,
        expected_selected_cases=5,
        expected_scoring_cases=3,
        expected_events=2,
    )

    assert cohort.sample_ids == ("sample-c", "sample-b", "sample-e")
    assert cohort.case_ids == ("case-c", "case-b", "case-e")
    assert cohort.phenotype["sample_id"].tolist() == list(cohort.sample_ids)
    assert cohort.selected["sample_id"].tolist() == list(cohort.sample_ids)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda table: table.rename(columns={"age_years": "age_at_diagnosis"}), "collection"),
        (lambda table: table.assign(age_years=[70.0, np.nan]), "collection age"),
        (lambda table: table.assign(event=[1, 0]), "event count"),
    ],
)
def test_scoring_cohort_rejects_fallback_missing_age_and_event_drift(
    mutation: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    """Fail closed when the clinical subset is not the authorized exact cohort."""
    selected = pd.DataFrame(
        {"case_id": ["case-a", "case-b", "case-c"], "sample_id": ["a", "b", "c"]}
    )
    phenotype = pd.DataFrame(
        {
            "case_id": ["case-a", "case-c"],
            "sample_id": ["a", "c"],
            "age_years": [55.0, 65.0],
            "time_days": [100.0, 200.0],
            "event": [1, 1],
            "sex_at_birth": ["female", "male"],
        }
    )
    changed = mutation(phenotype)
    with pytest.raises(ValueError, match=message):
        resolve_scoring_cohort(
            selected,
            changed,
            expected_selected_cases=3,
            expected_scoring_cases=2,
            expected_events=2,
        )
