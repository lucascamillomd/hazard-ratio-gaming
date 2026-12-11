"""Injected tests for long ED8 PH data."""
# ruff: noqa: D103

import numpy as np
import pandas as pd
import pytest
from atomic_fixtures import atomic_role
from conftest import requires_committed_results
from contracts import repository_inventory as inventory
from figure_fixtures import ph_source, requantify_ph
from statsmodels.stats.multitest import multipletests

from hrgaming.analysis_frames import declared_frame_keys
from hrgaming.figures.extended_data_figure_8.data import (
    ED8_ADJUSTMENT_POLICY,
    ED8_PH_COLUMNS,
    ed8_planned_family_n,
    ph_matrices,
    validate_ph_source,
)


def test_long_ph_source_has_three_fixed_rows_and_pivots():
    result = validate_ph_source(ph_source().sample(frac=1, random_state=1))
    assert (
        len(result) == ed8_planned_family_n() == (len(inventory.PUBLICATION_FRAME_KEYS) * 3)
        and "original_selected" not in result
    )
    p, q, status = ph_matrices(result)
    assert (
        list(p.columns[-3:]) == ["original", "monotone", "age_blend"]
        and p.shape == q.shape == status.shape
    )
    assert list(zip(p["dataset"], p["clock"], strict=True)) == list(declared_frame_keys())


def test_coherent_failed_test_validates_and_keeps_the_full_planned_family_denominator():
    """A failed PH fit is accepted and stays one of the planned tests without a q value."""
    frame = ph_source()
    frame.loc[0, "ph_p"] = np.nan
    frame.loc[0, "ph_status"] = "fit_failed"
    frame.loc[0, "ph_error"] = "forced"
    requantify_ph(frame)

    validated = validate_ph_source(frame)

    assert validated.loc[0, "q_p"] is np.nan or np.isnan(validated.loc[0, "q_p"])
    assert set(validated.multiplicity_planned_n) == {len(inventory.PUBLICATION_FRAME_KEYS) * 3}
    assert set(validated.multiplicity_estimable_n) == {
        len(inventory.PUBLICATION_FRAME_KEYS) * 3 - 1
    }
    assert set(validated.multiplicity_failed_n) == {1}
    assert set(validated.multiplicity_adjustment_policy) == {ED8_ADJUSTMENT_POLICY}
    assert (
        validated.multiplicity_planned_n
        == validated.multiplicity_estimable_n + validated.multiplicity_failed_n
    ).all()


def committed_ph_source():
    return pd.concat(
        [
            atomic_role("extended_data_figure_8", f"edf8_{modality}_ph_matrix", "ph")[
                list(ED8_PH_COLUMNS)
            ]
            for modality in ("bloodchem", "dnam", "transcriptomic", "proteomic")
        ],
        ignore_index=True,
    )


@requires_committed_results
def test_committed_ph_source_validates():
    assert len(validate_ph_source(committed_ph_source())) == ed8_planned_family_n()


def test_bh_family_is_pooled_not_per_score_state():
    """The BH adjustment is one family over every frame and state, not three families of 50.

    This check exists to catch a plausible producer bug, adjusting within each
    score_state separately, which yields smaller q values and stable, wrong significance.
    """
    frame = ph_source()
    for state in frame.score_state.unique():
        rows = frame.score_state.eq(state)
        frame.loc[rows, "q_p"] = multipletests(frame.loc[rows, "ph_p"], method="fdr_bh")[1]
    with pytest.raises(ValueError, match="BH"):
        validate_ph_source(frame)


@pytest.mark.parametrize("drift", [-0.01, 1e-9], ids=("gross", "float-noise-plus-one-nano"))
def test_bh_family_recomputation_is_tight(drift):
    """_BH_TOLERANCE covers float noise only, so any q drift, even 1e-9, must fail."""
    frame = ph_source()
    frame.loc[0, "q_p"] += drift
    with pytest.raises(ValueError, match="BH"):
        validate_ph_source(frame)


@pytest.mark.parametrize("dataset", ["TCGA-SKCM", "TCGA-NORMAL"])
@pytest.mark.parametrize("column", ["n", "n_events"])
def test_tcga_ph_frames_must_retain_one_shared_population(dataset, column):
    frame = ph_source()
    clock = next(clock for cohort, clock in declared_frame_keys() if cohort == dataset)
    mask = frame.dataset.eq(dataset) & frame.clock.eq(clock)
    frame.loc[mask, column] += 1
    with pytest.raises(ValueError, match=f"{dataset} PH frames must share one patient"):
        validate_ph_source(frame)
