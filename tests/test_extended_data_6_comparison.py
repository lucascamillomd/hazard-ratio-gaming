"""Retained linear age-residualization source contract."""

import numpy as np
import pandas as pd
import pytest
from contracts import repository_inventory as inventory
from figure_fixtures import age_residualization_source as synthetic_age_source

from hrgaming.figures.estimator_comparison import comparison_frame_keys
from hrgaming.figures.extended_data_figure_6.data import validate_age_residualization_source
from hrgaming.figures.extended_data_figure_6.source_builder import AGE_RESIDUALIZATION_COLUMNS


@pytest.fixture(scope="module")
def age_source() -> pd.DataFrame:
    """Return a complete declaration-derived ED6 source fixture."""
    return synthetic_age_source()


def test_current_source_has_complete_schema_and_neutralizes_age_blend(age_source):
    """The complete declared-frame source must satisfy the scientific ED6 invariant."""
    rows = validate_age_residualization_source(age_source)

    assert tuple(rows.columns) == AGE_RESIDUALIZATION_COLUMNS
    assert (
        len(rows) == len(comparison_frame_keys()) * 3 == (len(inventory.PUBLICATION_FRAME_KEYS) * 3)
    )
    assert rows["residualized_fit_status"].eq("ok").all()
    age_blend = rows.loc[rows["score_state"].eq("age_blend")]
    np.testing.assert_allclose(age_blend["residualized_hr_ratio"], 1.0, rtol=0, atol=1e-10)
    assert rows["residual_age_correlation"].abs().max() < 1e-10


def test_validator_rejects_age_blend_ratio_that_violates_the_core_invariant(
    age_source,
):
    """A stable but scientifically wrong age-blend ratio must fail validation."""
    altered = age_source.copy()
    row = altered["score_state"].eq("age_blend")
    altered.loc[row, "residualized_hr"] *= 1.01
    altered.loc[row, "residualized_hr_ratio"] *= 1.01

    with pytest.raises(ValueError, match="neutralize"):
        validate_age_residualization_source(altered)


@pytest.mark.parametrize(
    "dataset,clock", [("TCGA-SKCM", "grimage2"), ("TCGA-NORMAL", "tage_mortality")]
)
def test_tcga_ablation_frames_must_retain_one_shared_population(age_source, dataset, clock):
    """Reject an ablation table that breaks the paired TCGA outcome mask."""
    altered = age_source.copy(deep=True)
    mask = altered.dataset.eq(dataset) & altered.clock.eq(clock)
    altered.loc[mask, "n_events"] += 1
    with pytest.raises(ValueError, match="share one patient"):
        validate_age_residualization_source(altered)


def test_residualized_fit_retains_weak_identification():
    """Finite warning-qualified fits must not be relabeled as converged."""
    from hrgaming.figures.extended_data_figure_6.source_builder import _fit_fields

    result = _fit_fields(
        {
            "hr": 1.2,
            "ci_low": 1.1,
            "ci_high": 1.3,
            "p": 0.1,
            "status": "ok",
            "fit_status": "weakly_identified",
        },
        prefix="residualized",
    )
    assert result["residualized_fit_status"] == "weakly_identified"
    table = synthetic_age_source()
    table.loc[0, "residualized_fit_status"] = "weakly_identified"
    validated = validate_age_residualization_source(table)
    assert validated.loc[0, "residualized_fit_status"] == "weakly_identified"
