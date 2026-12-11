"""Guard the released clinical PhenoAge link against an exponential-scale collapse."""

import numpy as np
import pytest


def _postprocess(predictor):
    """Exercise the installed package's actual output link without downloading weights."""
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("pyaging.models._models")
    return models.PhenoAge().postprocess(torch.tensor(predictor, dtype=torch.float64)).numpy()


def test_phenoage_known_fifty_year_anchor():
    """Kuo section 4.3 maps this log hazard to 50 years, rather than about 141.5."""
    # Independently inverted from 141.50 + ln(-0.00553 ln(1-M)) / 0.09165,
    # with -ln(1-M) = 1.51714 exp(x) / 0.0076927.
    observed = _postprocess([-8.472717971825679])
    np.testing.assert_allclose(observed, [50.0], rtol=0, atol=1e-10)


def test_phenoage_link_preserves_linear_predictor_spread():
    """Equal log-hazard steps have equal age steps and retain a broad age spread."""
    observed = _postprocess([-12.0, -9.0, -6.0])
    np.testing.assert_allclose(
        observed, [11.513562158490771, 44.24678638107669, 76.98001060366262], rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(np.diff(observed), [3 / 0.09165] * 2, rtol=0, atol=1e-10)
    assert np.ptp(observed) > 60
