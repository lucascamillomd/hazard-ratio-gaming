"""Contracts for the TCGA-SKCM DNA-methylation analysis frames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import hrgaming.analysis_frames as frames_module
from hrgaming.configuration import load_analysis

PYAGING = load_analysis().pyaging
DNAM_CLOCKS = list(PYAGING.modalities["dnam"])


def _tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample_ids = ["sample-c", "sample-a", "sample-b", "sample-d"]
    selected = pd.DataFrame(
        {"case_id": ["case-c", "case-a", "case-b", "case-d"], "sample_id": sample_ids}
    )
    phenotype = pd.DataFrame(
        {
            "case_id": selected["case_id"],
            "sample_id": sample_ids,
            "age_years": [55.0, 60.0, 65.0, 70.0],
            "time_days": [400.0, 300.0, 200.0, 100.0],
            "event": [0, 1, 1, 1],
            "sex_at_birth": ["female", "male", "female", "male"],
        }
    )
    dnam = pd.DataFrame(
        {
            "sample_id": sample_ids,
            **{
                clock: np.arange(4, dtype=float) + index + 10
                for index, clock in enumerate(DNAM_CLOCKS)
            },
        }
    )
    return selected, phenotype, dnam


def _selected_ledger() -> pd.DataFrame:
    """Return two producer-shaped selected rows with canonical GDC UUIDs."""

    def uuid(prefix: str, index: int) -> str:
        return f"{prefix}0000000-0000-4000-8000-{index:012d}"

    rows = []
    for index, sample_type in enumerate(("Primary Tumor", "Metastatic"), start=1):
        rows.append(
            {
                "case_id": uuid("1", index),
                "sample_id": uuid("2", index),
                "sample_type": sample_type,
                "sample_type_precedence_rank": index,
                "case_tie_break_rank": 1,
                "rna_file_id": uuid("3", index),
                "rna_analyte_id": uuid("4", index),
                "rna_aliquot_id": uuid("5", index),
                "dnam_file_id": uuid("6", index),
                "dnam_analyte_id": uuid("7", index),
                "dnam_aliquot_id": uuid("8", index),
            }
        )
    return pd.DataFrame(rows)


def test_all_seven_tcga_frames_use_the_exact_clinical_scoring_cohort() -> None:
    """Use phenotype membership in ledger order without a score complete-case mask."""
    selected, phenotype, dnam = _tables()
    phenotype = phenotype.iloc[[3, 0, 2]].copy()
    scoring_ids = ["sample-c", "sample-b", "sample-d"]
    dnam = dnam.set_index("sample_id").loc[scoring_ids].reset_index()

    observed = list(frames_module._build_tcga_skcm_frames(selected, phenotype, dnam, PYAGING))

    assert len(observed) == 7
    assert {tuple(frame.subject_id) for frame in observed} == {tuple(scoring_ids)}
    assert {tuple(frame.event) for frame in observed} == {(0.0, 1.0, 1.0)}
    assert {tuple(frame.time) for frame in observed} == {(400.0, 200.0, 100.0)}
    assert {tuple(frame.age) for frame in observed} == {(55.0, 65.0, 70.0)}
    assert [frame.modality for frame in observed] == ["dnam"] * 7
    assert all(
        "data/processed/TCGA-SKCM/clinical_exclusions.csv"
        in frame.population_accounting.source_path_identity
        for frame in observed
        if frame.population_accounting is not None
    )


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("rna_file_id", None, "rna_file_id"),
        ("rna_file_id", "not-a-uuid", "rna_file_id"),
        ("sample_type", "Unsupported Tumor", "sample_type"),
        ("sample_type_precedence_rank", 3, "precedence"),
        ("case_tie_break_rank", 2, "tie-break"),
    ],
)
def test_tcga_selected_ledger_rejects_typed_domain_drift(
    column: str, value: object, message: str
) -> None:
    """Every selected-ledger column retains its producer-backed typed domain."""
    selected = _selected_ledger()
    selected.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        frames_module._validate_tcga_selected_ledger(
            selected,
            sample_type_precedence=("Primary Tumor", "Metastatic", "Additional Metastatic"),
            expected_rows=2,
        )


@pytest.mark.parametrize("table_index", [0, 1, 2])
def test_tcga_loader_rejects_duplicate_sample_identifiers(table_index: int) -> None:
    """Reject duplicate identifiers in every joined source table."""
    tables = list(_tables())
    tables[table_index] = pd.concat([tables[table_index], tables[table_index].iloc[[0]]])
    with pytest.raises(ValueError, match=r"unique|duplicate"):
        list(frames_module._build_tcga_skcm_frames(*tables, PYAGING))


@pytest.mark.parametrize("score_index", [2])
def test_tcga_loader_rejects_dropped_or_unexpected_score_samples(score_index: int) -> None:
    """Refuse a score block that silently drops a selected sample."""
    tables = list(_tables())
    tables[score_index] = tables[score_index].iloc[:-1].copy()
    with pytest.raises(ValueError, match="sample set mismatch"):
        list(frames_module._build_tcga_skcm_frames(*tables, PYAGING))


@pytest.mark.parametrize(("score_index", "clock"), [(2, "altumage")])
def test_tcga_loader_rejects_missing_scores_instead_of_complete_case_filtering(
    score_index: int, clock: str
) -> None:
    """A missing score is a failed 273-row score contract, never a row-selection rule."""
    tables = list(_tables())
    tables[score_index].loc[1, clock] = np.nan
    with pytest.raises(ValueError, match="finite"):
        list(frames_module._build_tcga_skcm_frames(*tables, PYAGING))


def test_tcga_loader_reorders_score_rows_to_selected_ledger() -> None:
    """Use selected-ledger order regardless of source row order."""
    selected, phenotype, dnam = _tables()
    observed = list(
        frames_module._build_tcga_skcm_frames(
            selected,
            phenotype.sample(frac=1, random_state=42),
            dnam.iloc[[2, 0, 3, 1]],
            PYAGING,
        )
    )
    assert {tuple(frame.subject_id) for frame in observed} == {tuple(selected.sample_id)}


def test_tcga_loader_requires_all_seven_clock_columns_before_masking() -> None:
    """Validate the complete clock inventory before computing missingness."""
    selected, phenotype, dnam = _tables()
    with pytest.raises(ValueError, match="missing expected clocks"):
        list(
            frames_module._build_tcga_skcm_frames(
                selected, phenotype, dnam.drop(columns=["altumage"]), PYAGING
            )
        )


def test_tcga_loader_rejects_diagnosis_origin_endpoint_columns() -> None:
    """Require the named collection-age and post-collection endpoint fields."""
    selected, phenotype, dnam = _tables()
    phenotype = phenotype.rename(columns={"age_years": "age_at_diagnosis"})
    with pytest.raises(ValueError, match="collection"):
        list(frames_module._build_tcga_skcm_frames(selected, phenotype, dnam, PYAGING))


def _clinical_exclusions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case_id": ["case-a"],
            "sample_id": ["sample-a"],
            "exclusion_stage": ["clinical_endpoint"],
            "exclusion_reason": ["missing_collection_time"],
            "offending_source_fields": ["samples.days_to_collection"],
        }
    )


def test_tcga_clinical_exclusions_exactly_reconcile_selected_partition() -> None:
    """Included and coded-excluded rows form one ordered disjoint selected-ledger partition."""
    selected, phenotype, _ = _tables()
    included = phenotype.loc[phenotype["sample_id"] != "sample-a"].copy()
    frames_module._validate_tcga_clinical_partition(selected, included, _clinical_exclusions())


@pytest.mark.parametrize(
    "drift", ["missing", "duplicate", "unmatched", "order", "blank_reason", "unknown_reason"]
)
def test_tcga_clinical_exclusions_fail_closed_on_partition_drift(drift: str) -> None:
    """No missing, duplicate, unmatched, reordered, or uncoded exclusion can pass."""
    selected, phenotype, _ = _tables()
    included = phenotype.loc[phenotype["sample_id"] != "sample-a"].copy()
    exclusions = _clinical_exclusions()
    if drift == "missing":
        exclusions = exclusions.iloc[0:0]
    elif drift == "duplicate":
        exclusions = pd.concat([exclusions, exclusions], ignore_index=True)
    elif drift == "unmatched":
        exclusions.loc[0, ["case_id", "sample_id"]] = ["case-x", "sample-x"]
    elif drift == "order":
        included = phenotype.loc[~phenotype["sample_id"].isin(["sample-a", "sample-b"])].copy()
        second = exclusions.copy()
        second.loc[0, ["case_id", "sample_id"]] = ["case-b", "sample-b"]
        exclusions = pd.concat([exclusions, second], ignore_index=True).iloc[::-1]
    elif drift == "blank_reason":
        exclusions.loc[0, "exclusion_reason"] = ""
    else:
        exclusions.loc[0, "exclusion_reason"] = "plausible_but_invented_reason"
    with pytest.raises(ValueError, match="TCGA-SKCM clinical exclusion"):
        frames_module._validate_tcga_clinical_partition(selected, included, exclusions)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("age_years", np.nan, "collection age"),
        ("age_years", 0.0, "collection age"),
        ("time_days", np.inf, "post-collection time"),
        ("time_days", 0.0, "post-collection time"),
        ("event", 2.0, "binary"),
        ("event", np.nan, "binary"),
    ],
)
def test_tcga_loader_rejects_invalid_clinical_domains(
    column: str, value: float, message: str
) -> None:
    """Reject invalid collection endpoints rather than masking them away."""
    selected, phenotype, dnam = _tables()
    phenotype.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        list(frames_module._build_tcga_skcm_frames(selected, phenotype, dnam, PYAGING))


@pytest.mark.skipif(
    not frames_module.tcga_skcm_path("processed", "phenotype.csv").is_file(),
    reason="requires adopted TCGA-SKCM processed phenotype and DNAm checkpoint",
)
def test_adopted_skcm_keeps_273_patients_66_events_and_exact_dnam_vectors(monkeypatch):
    """Keep the paired-selection population while requiring only DNAm scores."""
    analysis = load_analysis()
    selected = pd.read_csv(frames_module.tcga_skcm_path("processed", "selected_samples.csv"))
    phenotype = pd.read_csv(frames_module.tcga_skcm_path("processed", "phenotype.csv"))
    scores = pd.read_csv(
        frames_module.tcga_skcm_path("processed", "TCGA-SKCM_clock_predictions.csv")
    ).set_index("sample_id")

    def reject_rna_scores(_dataset):
        raise AssertionError("SKCM analysis must not read transcriptomic scores")

    monkeypatch.setattr(frames_module, "transcriptomic_scores", reject_rna_scores)
    observed = list(frames_module.iter_tcga_skcm_analysis_frames(analysis.tcga_skcm, PYAGING))
    ordered = selected.loc[selected.sample_id.isin(phenotype.sample_id), "sample_id"].tolist()
    phenotype = phenotype.set_index("sample_id").loc[ordered]
    assert len(observed) == 7
    for frame in observed:
        assert (frame.n, frame.n_events) == (273, 66)
        np.testing.assert_array_equal(frame.subject_id, ordered)
        np.testing.assert_array_equal(frame.age, phenotype.age_years)
        np.testing.assert_array_equal(frame.time, phenotype.time_days)
        np.testing.assert_array_equal(frame.event, phenotype.event)
        np.testing.assert_array_equal(
            frame.score, scores.loc[ordered, frame.clock] * frame.orientation
        )
        assert frame.accounting is not None
        assert not any("transcriptomic" in p for p in frame.accounting.source_path_identity)
