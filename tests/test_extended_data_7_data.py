"""Injected contract tests for Extended Data Figure 7 interval data."""
# ruff: noqa: D103

import numpy as np
import pandas as pd
import pytest
from atomic_fixtures import atomic_role
from conftest import requires_committed_results
from contracts import repository_inventory as inventory
from figure_fixtures import intervals

from hrgaming.analysis_frames import (
    declared_frame_keys,
)
from hrgaming.figures.extended_data_figure_7.data import (
    ED7_INTERVAL_COLUMNS,
    ED7_STATE_ORDER,
    validate_interval_source,
)
from hrgaming.figures.extended_data_figure_7.panels import extended_data_7_part_specs


@pytest.fixture
def real_intervals() -> pd.DataFrame:
    """Return the real, complete 61-frame interval source.

    The shared synthetic ``intervals()`` builder is uniform (every frame carries
    n=100, n_events=20, p=0.1) and every row is ``ok``, so it exercises the
    scientific invariants only at one contrived point. It is *not* degenerate on
    interval ordering (CI_low=0.5+i < HR=1.0+i < CI_high=1.5+i holds strictly,
    so a perturbation there is caught), but the real table spans HRs
    from 5e-2 to 3e11 and is the stronger characterization source.
    """
    return pd.concat(
        [
            atomic_role("extended_data_figure_7", key, "intervals")
            for key in extended_data_7_part_specs()
        ],
        ignore_index=True,
    )


def test_interval_source_accepts_fixed_states_and_sorts_deterministically():
    source = intervals().sample(frac=1, random_state=3).reset_index(drop=True)
    result = validate_interval_source(source)
    assert tuple(result.columns) == ED7_INTERVAL_COLUMNS
    assert result.groupby(["dataset", "clock"]).size().eq(3).all()
    assert result.groupby(["dataset", "clock"])["score_state"].agg(tuple).iloc[0] == (
        "original",
        "monotone",
        "age_blend",
    )
    assert result is not source


@pytest.mark.parametrize(
    "dataset,modality,count,clock",
    [("TCGA-SKCM", "dnam", 7, "grimage2"), ("TCGA-NORMAL", "transcriptomic", 4, "tage_mortality")],
)
def test_interval_source_covers_exact_declared_frames_and_shared_tcga_mask(
    dataset, modality, count, clock
):
    result = validate_interval_source(intervals())
    assert len(result) == (len(inventory.PUBLICATION_FRAME_KEYS) * 3)
    observed = set(result[["dataset", "clock"]].itertuples(index=False, name=None))
    assert observed == set(declared_frame_keys())
    tcga = result.loc[result.dataset.eq(dataset)]
    assert len(tcga) == count * 3
    assert set(tcga.modality) == {modality}
    assert tcga.n.nunique() == tcga.n_events.nunique() == 1

    forged = intervals()
    forged.loc[forged.dataset.eq(dataset) & forged.clock.eq(clock), "n"] += 1
    with pytest.raises(ValueError, match=r"share.*sample/event mask"):
        validate_interval_source(forged)


def test_interval_source_accepts_a_coherent_failed_row():
    source = intervals()
    source.loc[0, ["HR", "CI_low", "CI_high", "p"]] = np.nan
    source.loc[0, "fit_status"] = "fit_failed"
    source.loc[0, "fit_error"] = "convergence"
    assert validate_interval_source(source).loc[0, "fit_status"] == "fit_failed"


@requires_committed_results
def test_real_committed_source_validates_and_preserves_interval_ordering(real_intervals):
    result = validate_interval_source(real_intervals)
    assert len(result) == len(declared_frame_keys()) * len(ED7_STATE_ORDER)
    assert tuple(result.columns) == ED7_INTERVAL_COLUMNS
    ok = result["fit_status"].eq("ok")
    assert ok.any()
    assert result.loc[ok, "CI_low"].le(result.loc[ok, "HR"]).all()
    assert result.loc[ok, "HR"].le(result.loc[ok, "CI_high"]).all()
    assert (result.loc[ok, ["HR", "CI_low", "CI_high"]] > 0).all(axis=None)
    assert result.loc[ok, "p"].between(0, 1).all()
