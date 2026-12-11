"""Injected tests for ED2-owned exploratory sources."""
# ruff: noqa: D103

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from atomic_fixtures import atomic_role
from conftest import requires_committed_results
from contracts import repository_inventory as inventory
from figure_fixtures import candidate_grid, dose_sources

from hrgaming.analysis_frames import (
    declared_frame_keys,
)
from hrgaming.configuration import load_analysis
from hrgaming.core.gaming_methods import AGE_BLEND_ESTIMATOR
from hrgaming.core.hr_metrics import NUMERICAL_ESTIMATOR
from hrgaming.figures.extended_data_figure_2.data import (
    validate_candidate_grid_source as _validate_candidate_grid_source,
)
from hrgaming.figures.extended_data_figure_2.data import (
    validate_extended_data_2_dose_sources as _validate_extended_data_2_dose_sources,
)

_ANALYSIS = load_analysis()
validate_candidate_grid_source = partial(_validate_candidate_grid_source, sweeps=_ANALYSIS.sweeps)
validate_extended_data_2_dose_sources = partial(
    _validate_extended_data_2_dose_sources, quartiles=_ANALYSIS.quartiles, sweeps=_ANALYSIS.sweeps
)


def test_dose_sources_validate_to_the_exact_declared_frame_modality_inventory():
    detail, summary = dose_sources()
    got_detail, got_summary = validate_extended_data_2_dose_sources(
        detail.sample(frac=1, random_state=2), summary.sample(frac=1, random_state=3)
    )
    assert "offscale" not in got_detail and "n_offscale" not in got_summary
    assert len(declared_frame_keys()) == len(inventory.PUBLICATION_FRAME_KEYS)
    assert len(got_detail) == len(declared_frame_keys()) * 33
    assert len(got_summary) == 132
    observed = set(got_detail[["dataset", "clock"]].itertuples(index=False, name=None))
    assert observed == set(declared_frame_keys())
    assert got_detail[["dataset", "clock"]].drop_duplicates().shape[0] == len(
        inventory.PUBLICATION_FRAME_KEYS
    )
    assert got_summary.groupby("modality").n_total.first().to_dict() == {
        "dnam": 18,
        "transcriptomic": 8,
        "bloodchem": 6,
        "proteomic": 12,
    }


def test_dose_nonestimable_rows_are_nan_and_summary_tracks_them():
    detail, summary = dose_sources()
    detail.loc[0, ["HR", "p", "C"]] = np.nan
    detail.loc[0, "fit_status"] = "nonfinite_estimate"
    detail.loc[0, "fit_error"] = "failed"
    key = (
        summary.modality.eq(detail.loc[0, "modality"])
        & summary.method.eq(detail.loc[0, "method"])
        & summary.dose.eq(detail.loc[0, "dose"])
    )
    summary.loc[key, "n_estimable"] -= 1
    summary.loc[key, "n_nonestimable"] += 1
    validate_extended_data_2_dose_sources(detail, summary)
    forged = detail.copy()
    forged.loc[0, "HR"] = 1e300
    with pytest.raises(ValueError, match="non-ok"):
        validate_extended_data_2_dose_sources(forged, summary)


def test_candidate_grid_rejects_successful_interval_not_containing_hr():
    source = candidate_grid()
    source.loc[0, "CI_low"] = source.loc[0, "HR"] + 1
    with pytest.raises(ValueError, match=r"interval|CI"):
        validate_candidate_grid_source(source)


def committed_dose_sources():
    """Rejoin the eight committed HR panels, retaining real spread quartiles."""
    assets = (
        f"edf2_{method}_{modality}_dose_hr"
        for method in ("monotone", "age_blend")
        for modality in ("bloodchem", "dnam", "transcriptomic", "proteomic")
    )
    decoded = [
        (
            atomic_role("extended_data_figure_2", asset, "dose_detail"),
            atomic_role("extended_data_figure_2", asset, "dose_summary"),
        )
        for asset in assets
    ]
    detail = pd.concat((part[0] for part in decoded), ignore_index=True)
    summary = pd.concat((part[1] for part in decoded), ignore_index=True)
    return detail, summary


@requires_committed_results
def test_committed_dose_sources_have_spread_quartiles_and_validate():
    detail, summary = committed_dose_sources()
    validate_extended_data_2_dose_sources(detail, summary)
    assert (summary.HR_q75 - summary.HR_q25 > 0).all()


@pytest.mark.parametrize("metric", ["HR", "C"])
@requires_committed_results
def test_dose_summary_quantiles_are_recomputed_against_estimable_detail(metric):
    detail, summary = committed_dose_sources()
    forged = summary.copy()
    forged.loc[0, f"{metric}_q25"] += 1e-6
    with pytest.raises(ValueError, match="quantiles"):
        validate_extended_data_2_dose_sources(detail, forged)


ROOT = Path(__file__).resolve().parents[1]
# The analytic reparameterization diverges as 1/(1 - w); above this the Newton
# solve on the same design has long since stalled on a flat surface, so the two
# estimators cannot agree by accident.
_DIVERGED_ANALYTIC_HR = 1.0e12


@requires_committed_results
def test_committed_ed1_values_are_numerical_solves_not_analytic_ones():
    """The hr_estimator label must be corroborated by the value it labels.

    Every other check on this column compares a self-declared string to a
    constant, so it establishes disclosure and schema, not provenance. A row that
    carries an ``analytic_age_blend_reparameterization`` value while still
    labelled ``cox_newton_raphson`` passes all of them. ED2's own panels would
    redraw without complaint, so nothing else would notice either.

    The two estimators separate where the analytic one has diverged. The test
    therefore chooses the witness set from ``all_gaming_results.csv`` alone (cells
    whose analytic w = 0.99 hazard ratio exceeds 1e12) and asserts on ED2's value,
    so the selection cannot presuppose the answer.
    """
    detail, _ = committed_dose_sources()
    gaming = pd.read_csv(ROOT / "results" / "tables" / "all_gaming_results.csv")

    analytic = gaming.loc[
        gaming["method"].eq("age_blend")
        & gaming["attacked_variant"].eq("w=0.99")
        & gaming["attacked_hr_estimator"].eq(AGE_BLEND_ESTIMATOR)
        & (gaming["attacked_HR"] > _DIVERGED_ANALYTIC_HR),
        ["dataset", "clock", "attacked_HR"],
    ]
    assert len(analytic) >= 12, (
        f"only {len(analytic)} cells have a diverged analytic hazard ratio; the "
        "witness set is too small to separate the estimators and this test would "
        "pass vacuously"
    )

    top = detail.loc[
        detail["method"].eq("age_blend") & np.isclose(detail["dose"], 0.99, rtol=0, atol=1e-12),
        ["dataset", "clock", "HR", "hr_estimator"],
    ]
    merged = top.merge(analytic, on=["dataset", "clock"], validate="one_to_one")
    assert len(merged) == len(analytic), "an ED2 witness cell lost its w = 0.99 row"

    assert set(merged["hr_estimator"]) == {NUMERICAL_ESTIMATOR}
    contaminated = merged.loc[merged["HR"] > merged["attacked_HR"] / 1.0e6]
    assert contaminated.empty, (
        "these ED2 rows declare the numerical solver but carry a value at the "
        "analytic estimator's scale:\n"
        f"{contaminated[['dataset', 'clock', 'HR', 'attacked_HR']].to_string(index=False)}"
    )


@requires_committed_results
def test_ed1_and_the_primary_tables_agree_where_the_estimators_should_agree():
    """The divergence above must come from the estimator, not from a different estimand.

    At w = 0 the reparameterization is the identity, so the exploratory grid and
    the primary table fit exactly the same model. If they disagreed here,
    the separation used by the provenance test would prove nothing.
    """
    detail, _ = committed_dose_sources()
    gaming = pd.read_csv(ROOT / "results" / "tables" / "all_gaming_results.csv")

    baseline = gaming.loc[gaming["method"].eq("age_blend"), ["dataset", "clock", "original_HR"]]
    undosed = detail.loc[
        detail["method"].eq("age_blend") & np.isclose(detail["dose"], 0.0, rtol=0, atol=1e-12),
        ["dataset", "clock", "HR"],
    ]
    merged = undosed.merge(baseline, on=["dataset", "clock"], validate="one_to_one")
    assert len(merged) == len(inventory.PUBLICATION_FRAME_KEYS), (
        "the w = 0 comparison lost most of its cells"
    )
    np.testing.assert_allclose(
        merged["HR"].to_numpy(dtype=float),
        merged["original_HR"].to_numpy(dtype=float),
        rtol=1e-10,
        atol=0.0,
    )
