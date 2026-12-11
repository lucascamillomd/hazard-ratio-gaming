"""Monotone score transforms for HR gaming.

Every transform preserves the order of the scores, so Harrell's C-index does not
change. Only the shape of the score distribution changes, and that shape is what
moves the standardized (per-SD) HR.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _pos(x, eps=1e-9):
    """Shift x to be strictly positive, mapping its minimum to ``eps``."""
    x = np.asarray(x, float)
    return x - np.nanmin(x) + eps


def iter_log1p(x: ArrayLike, k: int) -> NDArray[np.float64]:
    """Apply log1p k times, shifting the values to be strictly positive before each pass."""
    r = _pos(x)
    for _ in range(k):
        r = np.log1p(_pos(r))
    return r


def rank_gauss(x: ArrayLike) -> NDArray[np.float64]:
    """Map average ranks to standard normal quantiles at ``(rank - 0.5) / n``.

    The output has light normal tails however heavy the tails of the input are.
    """
    from scipy.stats import norm, rankdata

    r = rankdata(x, method="average")
    u = (r - 0.5) / len(r)
    return norm.ppf(u)


def logistic_saturate(x: ArrayLike, k: int) -> NDArray[np.float64]:
    """Standardize the score and apply the logistic function, repeated k times.

    The output lies in (0, 1), and each pass compresses the tails further.
    """
    r = np.asarray(x, float)
    for _ in range(k):
        r = (r - r.mean()) / (r.std() + 1e-12)
        r = 1 / (1 + np.exp(-r))
    return r


def power_root(x: ArrayLike, p: float) -> NDArray[np.float64]:
    """Raise the score, shifted to be strictly positive, to the power p.

    The transform is increasing for p > 0, and p < 1 compresses large values.
    """
    r = _pos(x)
    return r**p
