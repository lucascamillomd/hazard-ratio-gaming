"""Tests for the canonical complete-case analysis-frame iterator."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import requires_processed_data
from contracts.repository_inventory import (
    EXPECTED_FRAME_COUNT,
)

import hrgaming.analysis_frames as analysis_frames
from hrgaming.analysis_frames import (
    AnalysisFrame,
    repository_dataset_order,
)
from hrgaming.analysis_frames import (
    iter_analysis_frames as _iter_analysis_frames,
)
from hrgaming.configuration import load_analysis
from hrgaming.core.hr_metrics import c_index
from hrgaming.core.hr_metrics import standardized_hr as _standardized_hr
from hrgaming.core.transforms import iter_log1p
from hrgaming.paths import bloodchem

ANALYSIS = load_analysis()


def iter_analysis_frames():
    """Load frames with the repository's effective TCGA configuration."""
    return _iter_analysis_frames(ANALYSIS.tcga_skcm, ANALYSIS.pyaging, ANALYSIS.tcga_normal)


def standardized_hr(*args, **kwargs):
    """Fit the test HR through the repository's configured Cox ladder."""
    return _standardized_hr(*args, **kwargs, cox_fit=ANALYSIS.cox_fit)


# Only the tests taking this fixture touch data/processed; the rest of the module
# exercises the declarations and pure helpers and must keep running everywhere.
@pytest.fixture(scope="module")
def frames():
    """Load the canonical real-data scope once for this module."""
    return list(iter_analysis_frames())


@pytest.mark.parametrize(
    ("subject_id", "message"),
    [
        (np.asarray([["a", "b"]]), "one-dimensional"),
        (np.asarray(["a"]), "length must equal 2"),
        (np.asarray(["a", "a"]), "must be unique"),
        (np.asarray(["a", ""]), "must not contain empty"),
        (np.asarray(["a", None], dtype=object), "must not contain missing"),
    ],
)
def test_analysis_frame_rejects_invalid_subject_ids(subject_id, message):
    """Require one source-stable, unique, non-missing identifier per subject."""
    with pytest.raises(ValueError, match=message):
        AnalysisFrame(
            dataset="synthetic",
            modality="test",
            clock="clock",
            endpoint="OS",
            score=np.asarray([1.0, 2.0]),
            time=np.asarray([1.0, 2.0]),
            event=np.asarray([0.0, 1.0]),
            age=np.asarray([50.0, 60.0]),
            subject_id=subject_id,
            orientation=1.0,
            n=2,
            n_events=1,
        )


def test_finalize_frame_preserves_subject_ids_through_complete_case_mask():
    """Mask source identifiers in exact lockstep with the analysis arrays."""
    frame = analysis_frames._finalize_frame(
        "synthetic",
        "test",
        "clock",
        "OS",
        np.asarray([1.0, np.nan, 3.0]),
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([0.0, 1.0, 1.0]),
        np.asarray([50.0, 60.0, 70.0]),
        np.asarray(["source_c", "source_a", "source_b"]),
        orientation=1.0,
    )

    assert frame is not None
    np.testing.assert_array_equal(frame.subject_id, ["source_c", "source_b"])


def test_geo_frames_use_joined_source_index_as_subject_id(monkeypatch):
    """Propagate GEO accession identifiers rather than manufacturing row numbers."""
    source_ids = ["GSM_z", "GSM_a", "GSM_m", "GSM_b"]
    phenotype = pd.DataFrame(
        {
            "age": [50.0, 60.0, 70.0, 80.0],
            "sex": pd.array(["female", "male", pd.NA, "male"], dtype="string"),
            "OS_time": [4.0, 3.0, 2.0, 1.0],
            "OS_event": [0.0, 1.0, 1.0, 1.0],
            "PFS_time": [4.0, 3.0, 2.0, 1.0],
            "PFS_event": [0.0, 1.0, 1.0, 1.0],
        },
        index=source_ids,
    )
    clocks = analysis_frames.cohort_clocks(ANALYSIS.pyaging)["GSE224218"]
    scores = pd.DataFrame(
        {
            clock: np.linspace(index, index + 1.0, len(source_ids))
            for index, clock in enumerate(clocks)
        },
        index=["GSM_a", "GSM_b", "GSM_m", "GSM_z"],
    )
    monkeypatch.setattr(analysis_frames, "load_pheno", lambda _dataset: phenotype)
    monkeypatch.setattr(analysis_frames.pd, "read_csv", lambda *_args, **_kwargs: scores)
    frames = list(analysis_frames._iter_geo_frames("GSE224218", "dnam", "OS", ANALYSIS.pyaging))

    assert len(frames) == len(clocks)
    for frame in frames:
        np.testing.assert_array_equal(frame.subject_id, source_ids)


def test_bloodchem_frames_use_sample_id_column(monkeypatch):
    """Propagate NHANES sampleID values rather than manufacturing row numbers."""
    source_ids = ["1999_30", "2001_10", "2003_20", "2005_40"]
    clocks = analysis_frames.cohort_clocks(ANALYSIS.pyaging)["NHANES_III"]
    cohort = pd.DataFrame(
        {
            "sampleID": source_ids,
            "age": [50, 60, 70, 80],
            "time": [4, 3, 2, 1],
            "event": [0, 1, 1, 1],
            **{
                clock: np.linspace(index, index + 1.0, len(source_ids))
                for index, clock in enumerate(clocks)
            },
        }
    )
    monkeypatch.setattr(analysis_frames.pd, "read_csv", lambda *_args, **_kwargs: cohort)

    frames = list(analysis_frames._iter_bloodchem_frames("NHANES_III", ANALYSIS.pyaging))

    assert len(frames) == len(clocks)
    for frame in frames:
        np.testing.assert_array_equal(frame.subject_id, source_ids)


def test_frame_orientation_comes_from_clock_contract(monkeypatch):
    """Keep a clock's declared orientation even when its score runs against survival."""
    source_ids = ["1999_30", "2001_10", "2003_20", "2005_40", "2007_50"]
    clocks = analysis_frames.cohort_clocks(ANALYSIS.pyaging)["NHANES_III"]
    time = np.asarray([5, 4, 3, 2, 1])
    event = np.asarray([1, 1, 1, 1, 1])
    # Higher score means longer survival, so Harrell's C is below one half.
    raw_scores = {
        clock: np.asarray([60.0, 50.0, 40.0, 30.0, 20.0]) + index
        for index, clock in enumerate(clocks)
    }
    cohort = pd.DataFrame(
        {
            "sampleID": source_ids,
            "age": [50, 60, 70, 80, 90],
            "time": time,
            "event": event,
            **raw_scores,
        }
    )
    monkeypatch.setattr(analysis_frames.pd, "read_csv", lambda *_args, **_kwargs: cohort)

    frames = list(analysis_frames.iter_bloodchem_analysis_frames("NHANES_III", ANALYSIS.pyaging))

    assert [frame.clock for frame in frames] == list(clocks)
    for frame in frames:
        assert c_index(raw_scores[frame.clock], time, event) < 0.5
        assert frame.orientation == ANALYSIS.pyaging.clocks[frame.clock].orientation == 1.0
        assert isinstance(frame.orientation, float)
        np.testing.assert_array_equal(frame.score, raw_scores[frame.clock])
        assert c_index(frame.score, frame.time, frame.event) < 0.5


@pytest.mark.parametrize(
    ("phenotype_ids", "score_ids", "message"),
    [
        (["sample", "sample"], ["sample"], "SYNTHETIC phenotype index must be unique"),
        (["sample"], ["sample", "sample"], "SYNTHETIC score index must be unique"),
        (["GSM1", "GSM2"], ["GSM1", "GSM3"], r"SYNTHETIC.*unmatched.*phenotype=1.*scores=1"),
    ],
    ids=["duplicate-phenotype-id", "duplicate-score-id", "unmatched-key"],
)
def test_join_one_to_one_rejects_ambiguous_or_unmatched_keys(phenotype_ids, score_ids, message):
    """Reject duplicate identifiers and unmatched keys instead of intersecting silently."""
    phenotype = pd.DataFrame(
        {"age": np.linspace(50.0, 60.0, len(phenotype_ids))}, index=phenotype_ids
    )
    scores = pd.DataFrame({"clock": np.arange(1.0, len(score_ids) + 1.0)}, index=score_ids)

    with pytest.raises(ValueError, match=message):
        analysis_frames._join_one_to_one(phenotype, scores, "SYNTHETIC")


def test_join_one_to_one_accepts_permuted_scores_and_restores_phenotype_order():
    """Score-file order may differ while the canonical joined grain follows phenotype order."""
    phenotype = pd.DataFrame({"age": [60.0, 50.0]}, index=["GSM2", "GSM1"])
    scores = pd.DataFrame({"clock": [1.0, 2.0]}, index=["GSM1", "GSM2"])
    joined = analysis_frames._join_one_to_one(phenotype, scores, "SYNTHETIC")
    assert joined.index.tolist() == ["GSM2", "GSM1"]
    assert joined["clock"].tolist() == [2.0, 1.0]


@pytest.mark.parametrize("dataset", ["NHANES_IV", "NHANES_DNAM"])
def test_nhanes_cycle_boundary_rejects_wave_drift(dataset):
    """Keep the respondent-cycle check beside the generic schema."""
    cohort = pd.read_csv(Path(__file__).parent / f"fixtures/data_contracts/{dataset}.csv")
    validate = analysis_frames._nhanes_cycle_boundary(dataset)
    validate(cohort)

    unprefixed = cohort.copy()
    unprefixed.loc[0, "sampleID"] = "19991"
    with pytest.raises(ValueError, match=f"{dataset} sampleID/wave_year"):
        validate(unprefixed)

    wrong_wave = cohort.copy()
    wrong_wave.loc[0, "wave_year"] = 2003
    with pytest.raises(ValueError, match=f"{dataset} sampleID/wave_year"):
        validate(wrong_wave)


_MGH_CLOCKS = (
    "organage_conventional",
    "organage_conventional_mortality",
    "organage_organismal",
    "organage_organismal_mortality",
)


def test_mgh_frames_share_one_mask(tmp_path, monkeypatch):
    """A subject missing any one MGH clock leaves all four frames; zero-padded IDs survive."""
    source = tmp_path / "MGH_COVID19.csv"
    pd.DataFrame(
        {
            "sampleID": ["001", "002", "003", "004", "005", "006"],
            "age": [27.0, 42.5, 57.0, 72.0, 85.0, 57.0],
            "age_band": ["20-34", "36-49", "50-64", "65-79", "80+", "50-64"],
            "time": [1, 3, 28, 7, 28, 28],
            "event": [1, 1, 1, 1, 0, 0],
            "covid": [1, 0, 1, 1, 0, 1],
            "organage_conventional": [50.0, 60.0, 55.0, 70.0, 65.0, 52.0],
            "organage_conventional_mortality": [0.1, 0.4, 0.2, 0.6, 0.3, 0.0],
            "organage_organismal": [51.0, np.nan, 54.0, 71.0, 66.0, 53.0],
            "organage_organismal_mortality": [0.2, 0.5, 0.1, 0.7, 0.2, 0.1],
        }
    ).to_csv(source, index=False)
    read_csv = pd.read_csv
    monkeypatch.setattr(
        analysis_frames.pd, "read_csv", lambda _path, **kwargs: read_csv(source, **kwargs)
    )

    frames = list(analysis_frames._iter_proteomic_frames("MGH_COVID19", ANALYSIS.pyaging))

    assert [frame.clock for frame in frames] == list(_MGH_CLOCKS)
    accountings = []
    for frame in frames:
        assert (frame.dataset, frame.modality, frame.endpoint) == (
            "MGH_COVID19",
            "proteomic",
            "mortality_28d",
        )
        np.testing.assert_array_equal(frame.subject_id, ["001", "003", "004", "005", "006"])
        np.testing.assert_array_equal(frame.time, [1.0, 28.0, 7.0, 28.0, 28.0])
        np.testing.assert_array_equal(frame.age, [27.0, 57.0, 72.0, 85.0, 57.0])
        assert (frame.n, frame.n_events) == (5, 3)
        assert frame.accounting is not None
        accountings.append(frame.accounting)
        assert frame.accounting.input_rows == 6
        assert frame.accounting.exclusions_by_reason["excluded_any"] == 1
        assert frame.accounting.source_path_identity == (
            "data/processed/proteomic/MGH_COVID19.csv",
        )
    assert len({item.complete_case_mask_sha256 for item in accountings}) == 1
    assert len({tuple(item.permitted_missing_counts.items()) for item in accountings}) == 1


def test_require_expected_clocks_rejects_a_missing_clock():
    """Fail closed when a declared cohort clock is absent from its score table."""
    with pytest.raises(ValueError, match="SYNTHETIC is missing expected clocks: clock_b"):
        analysis_frames._require_expected_clocks(
            "SYNTHETIC",
            ("age", "clock_a"),
            ("clock_a", "clock_b"),
        )


@pytest.mark.parametrize(
    ("yielded", "expected", "message"),
    [
        (
            [("A", "clock_a")],
            frozenset({("A", "clock_a"), ("B", "clock_b")}),
            r"missing=.*B.*clock_b",
        ),
        (
            [("A", "clock_a"), ("A", "clock_a")],
            frozenset({("A", "clock_a")}),
            r"duplicates=.*A.*clock_a",
        ),
    ],
    ids=["missing-declared-key", "duplicate-yielded-key"],
)
def test_validate_frame_keys_rejects_incomplete_or_duplicate_scope(yielded, expected, message):
    """Reject a yielded scope that omits a declared pair or repeats one."""
    with pytest.raises(ValueError, match=message):
        analysis_frames._validate_frame_keys(yielded, expected)


@requires_processed_data
def test_iterator_owns_exactly_the_current_frame_scope(frames):
    """Yield the declared DNAm, transcriptomic, blood-chemistry, and proteomic scope."""
    assert len(frames) == EXPECTED_FRAME_COUNT
    assert Counter(frame.modality for frame in frames) == {
        "dnam": 18,
        "transcriptomic": 4,
        "bloodchem": 6,
        "proteomic": 4,
    }
    assert Counter(frame.dataset for frame in frames) == {
        "GSE224218": 7,
        "NHANES_DNAM": 4,
        "NHANES_III": 2,
        "NHANES_IV": 4,
        "TCGA-SKCM": 7,
        "TCGA-NORMAL": 4,
        "MGH_COVID19": 4,
    }


@requires_processed_data
def test_each_dataset_clock_is_unique_and_uses_its_configured_endpoint(frames):
    """Avoid duplicate analyses and endpoint drift from the declared scope."""
    keys = [(frame.dataset, frame.clock) for frame in frames]
    assert len(keys) == len(set(keys))

    configured = {
        "GSE224218": "OS",
        "NHANES_DNAM": "mortality",
        "NHANES_III": "mortality",
        "NHANES_IV": "mortality",
        "TCGA-SKCM": "post_collection_survival",
        "TCGA-NORMAL": "overall_survival_from_diagnosis",
        "MGH_COVID19": "mortality_28d",
    }
    assert all(frame.endpoint == configured[frame.dataset] for frame in frames)


@requires_processed_data
def test_every_clock_within_a_dataset_uses_the_identical_subject_cohort(frames):
    """Make clock comparisons within a dataset use the same people and events."""
    for dataset in repository_dataset_order():
        selected = [frame for frame in frames if frame.dataset == dataset]
        reference = selected[0]
        for frame in selected[1:]:
            assert frame.n == reference.n
            assert frame.n_events == reference.n_events
            np.testing.assert_array_equal(frame.time, reference.time)
            np.testing.assert_array_equal(frame.event, reference.event)
            np.testing.assert_array_equal(frame.age, reference.age)
            np.testing.assert_array_equal(frame.subject_id, reference.subject_id)


def test_shared_complete_case_mask_requires_every_compared_clock():
    """Exclude a subject if any clock in the within-dataset comparison is missing."""
    scores = np.array(
        [
            [1.0, 10.0],
            [2.0, np.nan],
            [np.inf, 30.0],
            [4.0, 40.0],
        ]
    )
    time = np.array([1.0, 2.0, 3.0, 0.0])
    event = np.array([0.0, 1.0, 1.0, 0.0])
    age = np.array([50.0, 60.0, 70.0, 80.0])

    mask = analysis_frames.shared_complete_case_mask(scores, time, event, age)

    assert mask.tolist() == [True, False, False, False]


@requires_processed_data
def test_frames_contain_final_finite_oriented_arrays(frames):
    """Return aligned final arrays with a higher-score/higher-risk direction."""
    for frame in frames:
        assert frame.age is not None
        assert {
            len(frame.score),
            len(frame.time),
            len(frame.event),
            len(frame.age),
            len(frame.subject_id),
        } == {frame.n}
        assert len(np.unique(frame.subject_id)) == frame.n
        assert np.all(np.char.strip(frame.subject_id) != "")
        assert frame.n_events == int(frame.event.sum())
        assert np.all(np.isfinite(frame.score))
        assert np.all(np.isfinite(frame.time))
        assert np.all(np.isfinite(frame.event))
        assert np.all(np.isfinite(frame.age))
        assert np.all(frame.time > 0)
        assert set(np.unique(frame.event)).issubset({0.0, 1.0})
        assert frame.orientation == ANALYSIS.pyaging.clocks[frame.clock].orientation


@requires_processed_data
def test_nhanes_phenoage_log1p_seven_does_not_publish_a_false_null(frames):
    """Keep the non-null NHANES III PhenoAge HR (pyaging 0.6.2 scores) after seven log1p steps."""
    frame = next(
        frame for frame in frames if frame.dataset == "NHANES_III" and frame.clock == "phenoage"
    )

    result = standardized_hr(iter_log1p(frame.score, 7), frame.time, frame.event, age=frame.age)

    assert result["status"] == "ok"
    assert result["hr"] == pytest.approx(3.3020927149315424, rel=2e-5)


@pytest.mark.skipif(
    not all(bloodchem(name).is_file() for name in ("NHANES_III", "NHANES_IV")),
    reason="requires the gitignored data/processed/bloodchem tables",
)
def test_bloodchem_iterator_needs_only_the_blood_chemistry_tables():
    """Load blood-chemistry frames without any GEO or TCGA processed artifact.

    ``iter_analysis_frames`` materializes every frame before yielding, so callers
    that read only ``data/processed/bloodchem`` use this per-cohort iterator.
    """
    from hrgaming.analysis_frames import BLOODCHEM_DATASETS, iter_bloodchem_analysis_frames

    assert BLOODCHEM_DATASETS == ("NHANES_III", "NHANES_IV")
    with pytest.raises(ValueError, match="not a declared blood-chemistry cohort"):
        list(iter_bloodchem_analysis_frames("GSE224218", ANALYSIS.pyaging))

    for dataset in BLOODCHEM_DATASETS:
        frames = list(iter_bloodchem_analysis_frames(dataset, ANALYSIS.pyaging))
        assert frames, f"{dataset} yielded no frames"
        assert {frame.dataset for frame in frames} == {dataset}
        assert {frame.modality for frame in frames} == {"bloodchem"}
        # The cohort's clocks share one complete-case subject set.
        assert len({frame.n for frame in frames}) == 1
