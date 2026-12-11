"""Extended Data Figure 5 registration and its known-HR simulation source data."""

# ruff: noqa: D103

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from conftest import requires_committed_results

from hrgaming.configuration import load_analysis
from hrgaming.figures.extended_data_figure_5.data import (
    KNOWN_HR_COLUMNS,
    KNOWN_HR_FILENAME,
    KNOWN_HR_UNIQUE_KEYS,
    build_known_hr_source,
    validate_known_hr_source,
)
from hrgaming.paths import ROOT
from hrgaming.sensitivity.known_hr_simulation import SUMMARY_COLUMNS, TRUTH_COLUMNS

_ANALYSIS = load_analysis()
_TABLES = ROOT / "results/tables"


@pytest.fixture(scope="module")
def inputs() -> dict[str, pd.DataFrame]:
    return {
        "summary": pd.read_csv(_TABLES / "known_hr_simulation_summary.csv"),
        "truth": pd.read_csv(_TABLES / "known_hr_simulation_truth.csv"),
        "gaming": pd.read_csv(_TABLES / "all_gaming_results.csv"),
    }


@pytest.fixture(scope="module")
def source(inputs) -> pd.DataFrame:
    return build_known_hr_source(
        inputs["summary"], inputs["truth"], inputs["gaming"], _ANALYSIS.fixed_attacks
    )


@requires_committed_results
def test_shared_source_joins_summary_and_truth_into_sixty_declared_rows(source, inputs):
    assert KNOWN_HR_FILENAME == "extended_data_figure_5_known_hr.csv"
    assert KNOWN_HR_UNIQUE_KEYS == ("cell_id", "score_state", "estimator")
    truth_only = tuple(column for column in TRUTH_COLUMNS if column not in SUMMARY_COLUMNS)
    assert tuple(source.columns) == KNOWN_HR_COLUMNS
    assert KNOWN_HR_COLUMNS == (
        *SUMMARY_COLUMNS,
        *truth_only,
        "age_blend_weight",
        "analytic_log_ratio",
        "real_kurtosis_median",
        "real_kurtosis_frames",
    )
    assert len(source) == 60
    assert not source.duplicated(list(KNOWN_HR_UNIQUE_KEYS)).any()
    truth = inputs["truth"].set_index("cell_id")
    for column in truth_only:
        expected = truth.loc[source.cell_id, column].to_numpy()
        assert np.array_equal(source[column].to_numpy(), expected), column
    assert source.age_blend_weight.eq(_ANALYSIS.fixed_attacks.age_blend_weight).all()
    pd.testing.assert_frame_equal(validate_known_hr_source(source), source)


@requires_committed_results
def test_analytic_log_ratio_is_set_only_on_standard_age_blend_rows(source):
    target = source.score_state.eq("age_blend") & source.estimator.eq("standard")
    assert np.isfinite(source.loc[target, "analytic_log_ratio"]).all()
    assert source.loc[~target, "analytic_log_ratio"].isna().all()
    rows = source.loc[target]
    # c is the weight of the standardized score in the re-standardized age blend.
    w, rho = rows.age_blend_weight, rows.score_age_correlation
    c = (1 - w) / np.sqrt((1 - w) ** 2 + w**2 + 2 * w * (1 - w) * rho)
    expected = np.log(rows.standard_hr) * (1 / c - 1)
    np.testing.assert_allclose(rows.analytic_log_ratio, expected, rtol=1e-12)


@requires_committed_results
def test_analytic_log_ratio_matches_the_replicate_median_at_hr_two(source):
    replicates = pd.read_csv(_TABLES / "known_hr_simulation_replicates.csv")
    cell = "base-n300-hr2.00"
    standard = replicates.loc[
        replicates.cell_id.eq(cell) & replicates.estimator.eq("standard")
    ].pivot(index="replicate", columns="score_state", values="beta")
    replicate_median = float((standard.age_blend - standard.original).median())
    row = source.loc[
        source.cell_id.eq(cell)
        & source.score_state.eq("age_blend")
        & source.estimator.eq("standard")
    ].iloc[0]
    assert math.isclose(row.median_paired_log_ratio, replicate_median, rel_tol=1e-12)
    assert math.isclose(row.analytic_log_ratio, replicate_median, rel_tol=0.05)


@requires_committed_results
def test_real_kurtosis_reference_is_monotone_only_and_windowed_by_a_factor_of_two(source, inputs):
    monotone = source.score_state.eq("monotone")
    assert (
        source.loc[~monotone, ["real_kurtosis_median", "real_kurtosis_frames"]]
        .isna()
        .all(axis=None)
    )
    gaming = inputs["gaming"].loc[inputs["gaming"].method.eq("monotone")]
    for n in (100, 300, 1000, 3000):
        rows = source.loc[monotone & source.n.eq(n)]
        assert not rows.empty
        window = gaming.loc[gaming.n.between(n / 2, 2 * n), "attacked_score_kurtosis"]
        assert rows.real_kurtosis_frames.eq(len(window)).all()
        if len(window):
            assert np.allclose(rows.real_kurtosis_median, window.median())
        else:
            assert rows.real_kurtosis_median.isna().all()
    # TCGA normal (n=718) and MESA RNA-seq (n=1,010) contribute four frames each to
    # [500, 2000]. NHANES DNAm (n=2,532) and the two MESA proteomic cohorts (n=2,976 and
    # 3,286) contribute four frames each to [1500, 6000].
    frames = source.loc[monotone].groupby("n").real_kurtosis_frames.first()
    assert frames.loc[100] > 0
    assert frames.loc[300] > 0
    assert frames.loc[1000] == 8
    assert frames.loc[3000] == 12


@requires_committed_results
def test_real_kurtosis_window_is_inclusive_and_ignores_attacks_other_than_monotone(inputs):
    gaming = pd.DataFrame(
        {
            "method": ["monotone"] * 4 + ["age_blend"],
            "n": [150, 600, 601, 149, 300],
            "attacked_score_kurtosis": [1.0, 3.0, 100.0, 100.0, 100.0],
        }
    )
    source = build_known_hr_source(
        inputs["summary"], inputs["truth"], gaming, _ANALYSIS.fixed_attacks
    )
    rows = source.loc[source.score_state.eq("monotone") & source.n.eq(300)]
    assert rows.real_kurtosis_frames.eq(2).all()
    assert rows.real_kurtosis_median.eq(2.0).all()


@requires_committed_results
def test_build_rejects_a_summary_whose_design_disagrees_with_its_truth(inputs):
    summary = inputs["summary"].copy()
    summary.loc[0, "true_hr"] = 9.0
    with pytest.raises(ValueError, match="design"):
        build_known_hr_source(summary, inputs["truth"], inputs["gaming"], _ANALYSIS.fixed_attacks)
