"""Per-frame attack-leverage and fill diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from hrgaming.analysis_frames import AnalysisFrame
from hrgaming.configuration import load_analysis
from hrgaming.core.gaming_methods import apply_monotone_variant
from hrgaming.core.hr_metrics import standardized_hr
from hrgaming.producers import frame_diagnostics as diagnostics
from hrgaming.scoring.pyaging import FILL_REPORT_COLUMNS

ANALYSIS = load_analysis()
FIXED = ANALYSIS.fixed_attacks
COX = ANALYSIS.cox_fit


def _frame(
    n: int = 200,
    *,
    dataset: str = "GSE224218",
    clock: str = "horvath2013",
    seed: int = 3,
    min_event: int | None = None,
) -> AnalysisFrame:
    """Build one years-scale synthetic frame with proportional-hazards survival."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(40, 80, n)
    score = age + rng.normal(0, 8, n)
    hazard = np.exp(0.04 * (score - score.mean()))
    time = rng.exponential(120 / hazard) + 1.0
    censor = rng.uniform(20, 240, n)
    event = (time <= censor).astype(float)
    time = np.minimum(time, censor)
    if min_event is not None:
        event[int(np.argmin(score))] = float(min_event)
    return AnalysisFrame(
        dataset=dataset,
        modality="dnam",
        clock=clock,
        endpoint="OS",
        score=score,
        time=time,
        event=event,
        age=age,
        subject_id=np.array([f"s{index:04d}" for index in range(n)]),
        orientation=1.0,
        n=n,
        n_events=int(event.sum()),
    )


def _fill_report(frame: AnalysisFrame, filled: np.ndarray, total: int = 10) -> pd.DataFrame:
    """Return a fill report with ``filled`` features per subject for the frame's clock."""
    return pd.DataFrame(
        {
            "sample": frame.subject_id,
            "clock": frame.clock,
            "features_total": total,
            "features_filled_absent": 0,
            "features_filled_median": filled.astype(int),
            "reference_sex": False,
        },
        columns=pd.Index(FILL_REPORT_COLUMNS),
    )


def _row(frame: AnalysisFrame, filled: np.ndarray | None = None, **kwargs) -> pd.Series:
    filled = np.zeros(frame.n, dtype=int) if filled is None else filled
    table = diagnostics.build(
        [frame], {frame.dataset: _fill_report(frame, filled)}, FIXED, COX, **kwargs
    )
    assert tuple(table.columns) == diagnostics.FRAME_DIAGNOSTICS_COLUMNS
    assert len(table) == 1
    return table.iloc[0]


def test_minimum_subject_attacked_z_is_reported():
    """The lowest-scoring subject's attacked z describes the leverage point."""
    frame = _frame(min_event=1)
    row = _row(frame)
    attacked = apply_monotone_variant(frame.score, FIXED.monotone_variant)
    minimum = int(np.argmin(frame.score))
    expected_z = (attacked[minimum] - attacked.mean()) / attacked.std(ddof=0)
    assert row["min_subject_attacked_z"] == pytest.approx(expected_z, rel=1e-12)
    assert row["min_subject_attacked_z"] < -5


def test_bottom_one_percent_share_is_near_one_for_a_years_scale_normal_score():
    """The monotone attack puts nearly all attacked variance in the lowest subjects."""
    frame = _frame(2000, seed=11)
    row = _row(frame)
    attacked = np.sort(apply_monotone_variant(frame.score, FIXED.monotone_variant))
    squares = (attacked - attacked.mean()) ** 2
    expected = squares[: math.ceil(0.01 * frame.n)].sum() / squares.sum()
    assert row["bottom1pct_variance_share"] == pytest.approx(expected, rel=0, abs=1e-12)
    assert row["bottom1pct_variance_share"] > 0.99
    assert row["bottom1pct_variance_share"] <= 1.0


def test_reversed_orientation_equals_attacking_the_negated_score():
    """The reversed-orientation HR is the fixed attack applied to ``-score``."""
    frame = _frame(seed=5)
    row = _row(frame)
    attacked = apply_monotone_variant(-frame.score, FIXED.monotone_variant)
    expected = standardized_hr(attacked, frame.time, frame.event, age=frame.age, cox_fit=COX)
    assert row["hr_attacked_reversed_orientation"] == pytest.approx(expected["hr"])


def test_fill_distribution_and_minimum_subject_fill():
    """Filled fractions combine both layers; the minimum subject's fill is reported."""
    frame = _frame(100, seed=7)
    filled = np.zeros(frame.n, dtype=int)
    filled[:10] = 6  # 60% filled
    filled[10:30] = 2  # 20% filled
    minimum = int(np.argmin(frame.score))
    filled[minimum] = 3
    row = _row(frame, filled)
    fractions = filled / 10
    assert row["filled_fraction_median"] == pytest.approx(np.median(fractions))
    assert row["filled_fraction_p90"] == pytest.approx(np.quantile(fractions, 0.9))
    assert row["filled_fraction_max"] == pytest.approx(fractions.max())
    assert row["share_filled_gt0"] == pytest.approx(np.mean(fractions > 0))
    assert row["share_filled_gt10"] == pytest.approx(np.mean(fractions > 0.1))
    assert row["share_filled_gt50"] == pytest.approx(np.mean(fractions > 0.5))
    assert row["min_subject_filled_fraction"] == pytest.approx(0.3)
    assert bool(row["min_subject_filled"]) is True
    assert bool(_row(frame)["min_subject_filled"]) is False


def test_absent_and_median_fill_layers_both_count():
    """A feature absent from the cohort is filled for every subject."""
    frame = _frame(50)
    report = _fill_report(frame, np.ones(frame.n, dtype=int))
    report["features_filled_absent"] = 2
    table = diagnostics.build([frame], {frame.dataset: report}, FIXED, COX)
    assert table.loc[0, "filled_fraction_median"] == pytest.approx(0.3)
    assert table.loc[0, "share_filled_gt0"] == 1.0


def test_development_sample_frames_are_labelled():
    """PhenoAge/KDM in NHANES III and LinAge2/KDM/HD in NHANES IV are development samples."""
    origins = lambda frame: {frame.dataset: pd.Series("examination", index=frame.subject_id)}
    expected = {
        ("NHANES_III", "phenoage"): True,
        ("NHANES_III", "kdm"): True,
        ("NHANES_IV", "linage2"): True,
        ("NHANES_IV", "kdm"): True,
        ("NHANES_IV", "hd"): True,
        ("NHANES_IV", "phenoage"): False,
    }
    for (dataset, clock), label in expected.items():
        frame = _frame(40, dataset=dataset, clock=clock)
        assert (
            bool(_row(frame, time_origins=origins(frame))["used_in_original_model_training"])
            is label
        )
    assert bool(_row(_frame(40))["used_in_original_model_training"]) is False


def test_nhanes_frames_count_interview_timed_respondents_and_require_origins():
    """n_time_from_interview counts NHANES interview origins; other frames report 0."""
    frame = _frame(60, dataset="NHANES_IV", clock="hd")
    origins = pd.Series("examination", index=frame.subject_id)
    origins.iloc[[2, 5, 9]] = "interview"
    origins = pd.concat([origins, pd.Series(["interview"], index=["not-in-frame"])])
    row = _row(frame, time_origins={"NHANES_IV": origins})
    assert row["n_time_from_interview"] == 3
    with pytest.raises(ValueError, match="time origins"):
        _row(frame)
    assert _row(_frame(60))["n_time_from_interview"] == 0


def _with_sub_rows(
    frame: AnalysisFrame, head: pd.DataFrame, sub_rows: dict[str, tuple[int, int, np.ndarray]]
) -> pd.DataFrame:
    """Append ``<clock>.<proxy>`` rows (total, absent, per-subject median) to a head report."""
    parts = [head]
    for proxy, (total, absent, median) in sub_rows.items():
        part = _fill_report(frame, median, total=total)
        part["clock"] = f"{frame.clock}.{proxy}"
        part["features_filled_absent"] = absent
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def test_filled_fraction_denominator_spans_the_head_and_its_proxy_rows():
    """Filled fraction = (absent + median) / total, summed over the head row and sub-rows."""
    frame = _frame(50, clock="cpgptgrimage3")
    head = _fill_report(frame, np.zeros(frame.n, dtype=int), total=24)
    report = _with_sub_rows(
        frame,
        head,
        {
            "grimage2pai1": (40, 3, np.ones(frame.n, dtype=int)),
            "grimage2adm": (30, 2, np.zeros(frame.n, dtype=int)),
        },
    )
    expected = (3 + 1 + 2) / (24 + 40 + 30)
    assert diagnostics.filled_fractions(frame, report) == pytest.approx(np.full(frame.n, expected))
    table = diagnostics.build([frame], {frame.dataset: report}, FIXED, COX)
    assert table.loc[0, "filled_fraction_median"] == pytest.approx(expected)
    other = _frame(50, clock="cpgptgrimage")  # A prefix without the dot names another clock.
    with pytest.raises(ValueError, match="lacks 50 frame subjects"):
        diagnostics.filled_fractions(other, report)


def _head_only_report(frame: AnalysisFrame) -> pd.DataFrame:
    return _fill_report(frame, np.zeros(frame.n, dtype=int))


def _head_and_proxy_report(frame: AnalysisFrame) -> pd.DataFrame:
    head = _fill_report(frame, np.zeros(frame.n, dtype=int), total=24)
    return _with_sub_rows(frame, head, {"grimage2pai1": (40, 0, np.zeros(frame.n, dtype=int))})


@pytest.mark.parametrize(
    ("clock", "report"),
    [("horvath2013", _head_only_report), ("cpgptgrimage3", _head_and_proxy_report)],
    ids=["head-row", "proxy-row"],
)
def test_fill_rows_must_cover_every_frame_subject_once(clock, report):
    """A missing or repeated head or proxy row fails instead of guessing a fraction."""
    frame = _frame(30, clock=clock)
    rows = report(frame)
    with pytest.raises(ValueError, match="lacks 1 frame subjects"):
        diagnostics.filled_fractions(frame, rows.iloc[:-1])
    with pytest.raises(ValueError, match="repeats a sample"):
        diagnostics.filled_fractions(frame, pd.concat([rows, rows.iloc[-1:]]))
    with pytest.raises(ValueError, match="lacks 1 frame subjects"):
        diagnostics.build([frame], {frame.dataset: rows.iloc[:-1]}, FIXED, COX)
    with pytest.raises(ValueError, match="repeats a sample"):
        diagnostics.build([frame], {frame.dataset: pd.concat([rows, rows.iloc[-1:]])}, FIXED, COX)


@pytest.mark.parametrize("column", ["features_filled_absent", "features_filled_median"])
def test_negative_fill_counts_are_rejected(column):
    """A negative count in either fill layer is invalid even when the sum stays in range."""
    frame = _frame(30)
    report = _fill_report(frame, np.ones(frame.n, dtype=int))
    report["features_filled_absent"] = 1
    report.loc[0, column] = -1
    with pytest.raises(ValueError, match="invalid feature counts"):
        diagnostics.filled_fractions(frame, report)


def test_hr_fit_statuses_flag_weak_or_failed_fits(monkeypatch):
    """A weakly identified HR keeps its value and says so; a failed fit reports NaN and why."""
    frame = _frame(seed=5)
    assert _row(frame)["hr_attacked_reversed_orientation_fit_status"] == "ok"
    real = diagnostics.standardized_hr
    calls = []

    def degrade(score, time, event, *, age, cox_fit):
        calls.append(len(score))
        result = dict(real(score, time, event, age=age, cox_fit=cox_fit))
        if len(calls) == 1:
            result.update(status="ok", fit_status="weakly_identified", weak_identification=True)
            result.update(convergence="not_converged", cox_status="weakly_identified")
            return result
        return {**result, "status": "not_identifiable", "hr": float("nan")}

    monkeypatch.setattr(diagnostics, "standardized_hr", degrade)
    weak = _row(frame)
    assert weak["hr_attacked_reversed_orientation_fit_status"] == "weakly_identified"
    assert np.isfinite(weak["hr_attacked_reversed_orientation"])
    failed = _row(frame)
    assert failed["hr_attacked_reversed_orientation_fit_status"] == "not_identifiable"
    assert np.isnan(failed["hr_attacked_reversed_orientation"])


def test_precomputed_frames_report_missing_fill_and_count_interview_origins():
    """NCHS-precomputed NHANES_DNAM scores have no fill report, so fill columns are missing."""
    frame = _frame(60, dataset="NHANES_DNAM", clock="horvath2013")
    origins = pd.Series("examination", index=frame.subject_id)
    origins.iloc[[4, 7]] = "interview"
    table = diagnostics.build([frame], {}, FIXED, COX, time_origins={"NHANES_DNAM": origins})
    row = table.iloc[0]
    fill_columns = [
        "min_subject_filled_fraction",
        "filled_fraction_median",
        "filled_fraction_p90",
        "filled_fraction_max",
        "share_filled_gt0",
        "share_filled_gt10",
        "share_filled_gt50",
    ]
    assert all(math.isnan(row[column]) for column in fill_columns)
    assert pd.isna(row["min_subject_filled"])
    assert row["n_time_from_interview"] == 2
    assert math.isfinite(row["bottom1pct_variance_share"])
    with pytest.raises(ValueError, match="time origins"):
        diagnostics.build([frame], {}, FIXED, COX)
    with pytest.raises(ValueError, match="precomputed scores and no fill report"):
        diagnostics.build(
            [frame],
            {"NHANES_DNAM": _fill_report(frame, np.zeros(frame.n, dtype=int))},
            FIXED,
            COX,
            time_origins={"NHANES_DNAM": origins},
        )


def test_mixed_frames_keep_the_fill_columns_of_pyaging_scored_cohorts_unchanged():
    """A precomputed frame beside a scored one leaves the scored frame's values as before."""
    scored = _frame(60)
    precomputed = _frame(60, dataset="NHANES_DNAM", clock="horvath2013", seed=5)
    alone = _row(scored)
    origins = {"NHANES_DNAM": pd.Series("examination", index=precomputed.subject_id)}
    table = diagnostics.build(
        [scored, precomputed],
        {scored.dataset: _fill_report(scored, np.zeros(scored.n, dtype=int))},
        FIXED,
        COX,
        time_origins=origins,
    )
    pd.testing.assert_series_equal(table.iloc[0], alone, check_names=False)
