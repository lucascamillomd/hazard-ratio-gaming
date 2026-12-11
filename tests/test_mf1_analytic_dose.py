"""The MF1 blend curve reports the exact reparameterization, even beyond float HR."""

import numpy as np
import pandas as pd
import pytest

from hrgaming.figures.main_figure_1.analytic import add_analytic_doses


def test_analytic_dose_preserves_numerical_columns_and_handles_extreme_hr():
    """Keep all direct fields and the exact analytic curve beyond exp overflow."""
    doses = np.array([0, 0.3, 0.99, 0.999])
    beta = np.log(2.75)
    rho = 0.8
    sd = np.sqrt((1 - doses) ** 2 + doses**2 + 2 * doses * (1 - doses) * rho)
    fixed_hr = np.exp(beta * sd[2] / 0.01)
    detail = pd.DataFrame(
        {
            "method": ["age_blend"] * 4,
            "dose": doses,
            "HR": [2.75, 3, 7.73e6, 1e70],
            "p": [0.001] * 4,
        }
    )
    original = detail.copy(deep=True)
    effects = pd.DataFrame(
        {
            "dataset": ["NHANES_III"],
            "clock": ["phenoage"],
            "method": ["age_blend"],
            "candidate": ["w=0.99"],
            "original_HR": [2.75],
            "original_p": [1e-206],
            "attacked_HR": [fixed_hr],
        }
    )
    result = add_analytic_doses(detail, effects, fixed_weight=0.99)
    pd.testing.assert_frame_equal(result.loc[:, original.columns], original)
    np.testing.assert_allclose(result.analytic_log_HR, beta * sd / (1 - doses))
    np.testing.assert_allclose(result.analytic_blend_sd, sd)
    assert result.analytic_HR.iloc[2] == pytest.approx(fixed_hr)
    assert np.isnan(result.analytic_HR.iloc[3])
    assert result.analytic_HR_status.iloc[3] == "log_only_overflow"
    assert (result.analytic_p == 1e-206).all()
