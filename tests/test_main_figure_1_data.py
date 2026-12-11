"""Injected tests for Main Figure 1 fixed-state sources."""
# ruff: noqa: D103

import numpy as np
import pandas as pd
import pytest
from atomic_fixtures import atomic_role
from conftest import requires_committed_results

from hrgaming.configuration import load_analysis
from hrgaming.core.gaming_methods import fixed_score_states
from hrgaming.figures.main_figure_1.data import (
    WORKED_COLUMNS,
    validate_worked_source,
    worked_state_metrics,
)

FIXED_ATTACKS = load_analysis().fixed_attacks


@pytest.fixture
def real_worked() -> pd.DataFrame:
    """Return the committed 603-row worked mapping with nonlinear score quantiles."""
    return atomic_role("main_figure_1", "mf1_nhanes_monotone_spacing", "worked")


def worked() -> pd.DataFrame:
    rows = []
    states = fixed_score_states(FIXED_ATTACKS).items()
    for offset, (state, (method, candidate)) in enumerate(states):
        for quantile in np.linspace(0, 1, 201):
            rows.append(
                {
                    "dataset": "NHANES_III",
                    "clock": "phenoage",
                    "score_state": state,
                    "attack_method": method,
                    "candidate": candidate,
                    "quantile": quantile,
                    "score_value_quantile": offset + quantile,
                    "standardized_score_quantile": -1 + 2 * quantile,
                    "n": 100,
                    "n_events": 20,
                }
            )
    return pd.DataFrame(rows, columns=WORKED_COLUMNS)


def test_worked_fixed_states_are_canonical_and_have_metrics():
    result = validate_worked_source(worked().sample(frac=1, random_state=1), FIXED_ATTACKS)
    assert result.groupby("score_state", sort=False).size().to_dict() == {
        "original": 201,
        "monotone": 201,
        "age_blend": 201,
    }
    assert worked_state_metrics(result, FIXED_ATTACKS)["monotone"]["candidate"] == "log1p_x50"


def test_worked_rejects_selection_column_and_wrong_candidate():
    with pytest.raises(ValueError, match="exact columns"):
        validate_worked_source(worked().assign(selected=True), FIXED_ATTACKS)
    source = worked()
    source.loc[source.score_state.eq("monotone"), "candidate"] = "log1p_x20"
    with pytest.raises(ValueError, match="fixed"):
        validate_worked_source(source, FIXED_ATTACKS)


@requires_committed_results
def test_worked_quantile_mappings_must_be_nondecreasing(real_worked):
    """A quantile function of a fixed score cannot decrease.

    The test uses the real table, because ``worked()`` builds both value columns as
    increasing affine functions of its own quantile grid and cannot exercise this.
    """
    for column in ("score_value_quantile", "standardized_score_quantile"):
        source = real_worked.copy()
        source.loc[5, column] = source.loc[4, column] - 1.0
        with pytest.raises(ValueError, match="nondecreasing"):
            validate_worked_source(source, FIXED_ATTACKS)


@requires_committed_results
def test_worked_requires_the_exact_prespecified_quantile_grid(real_worked):
    """Each state must be evaluated on the shared 201-point grid, not its own.

    The off-grid value is unique, so the duplicate-row rule cannot fire first and
    the grid check is the only rule that can reject this.
    """
    source = real_worked.copy()
    source.loc[5, "quantile"] = 0.0261
    with pytest.raises(ValueError, match="exact quantile grid"):
        validate_worked_source(source, FIXED_ATTACKS)


@requires_committed_results
def test_worked_state_metrics_read_the_grid_endpoints_and_median(real_worked):
    """The reported metrics must be the score at quantile 0, 0.5 and 1.

    The test pins the median to the grid *midpoint* rather than any other row.
    """
    metrics = worked_state_metrics(real_worked, FIXED_ATTACKS)
    frame = validate_worked_source(real_worked, FIXED_ATTACKS)
    for state, values in metrics.items():
        rows = frame.loc[frame.score_state.eq(state)].sort_values("quantile")
        # The closure runs within this iteration and does not escape it.
        at = lambda q: rows.loc[  # noqa: B023
            np.isclose(rows["quantile"], q), "score_value_quantile"  # noqa: B023
        ].iloc[0]
        assert values["score_min"] == pytest.approx(at(0.0))
        assert values["score_median"] == pytest.approx(at(0.5))
        assert values["score_max"] == pytest.approx(at(1.0))
        # The mapping is strictly increasing here, so the median is a distinct row.
        assert values["score_min"] < values["score_median"] < values["score_max"]  # ty: ignore[unsupported-operator]
