"""Provably valid bounds on score quantiles implied by published equal-frequency bins.

The martingale producer sets each smooth grid end at a quantile of the frame's scores
(``numpy.quantile``, linear interpolation), and publishes only bin summaries: each bin's
count, mean and, unless withheld, its smallest and largest score. The bins partition the
sorted scores. These functions bound what the quantile can be given only those summaries,
with closed-form inequalities that hold for every set of scores consistent with them, and a
tolerance scaled to the data, so a grid computed from real scores is never rejected.

Two checks use them:

* :func:`quantile_bounds` brackets the quantile from the sorted-order and bin-mean
  constraints of the bin (or two adjacent bins) holding its ranks.
* :func:`within_bin_ss_required` gives a necessary condition for standardized scores. Their
  total sum of squares is fixed (``n`` for a population-SD standardization), so the
  within-bin sum of squares is ``n - sum(count * mean**2)``. A grid end that would force
  more within-bin variation than that is impossible.

Both are sound but not tight: they reject only grid ends that no consistent set of scores
could produce. A grid end inside the bounds but not at the true quantile cannot be detected
from the summaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RELATIVE_TOLERANCE = 1e-9
"""Rounding allowance on every bound, relative to the scale of the data."""


@dataclass(frozen=True)
class Bins:
    """Published summaries of one frame's bins, in score order.

    ``low`` and ``high`` hold each bin's smallest and largest score when published, and
    ``None`` when withheld. ``standardized`` marks scores standardized with the population
    SD (mean 0, sum of squares ``n``), which bounds the withheld outer bins by the finite
    support ``sqrt(n - 1)`` and enables the sum-of-squares condition.
    """

    counts: np.ndarray
    means: np.ndarray
    low: np.ndarray | None
    high: np.ndarray | None
    standardized: bool = True

    @property
    def n(self) -> int:
        """Return the number of scores."""
        return int(self.counts.sum())

    def scale(self) -> float:
        """Return the data's magnitude, which sets the rounding tolerance."""
        values = [np.abs(self.means).max(initial=0.0)]
        for bound in (self.low, self.high):
            if bound is not None:
                values.append(np.abs(bound).max(initial=0.0))
        if self.standardized:
            values.append(math.sqrt(max(self.n - 1, 0)))
        return max(1.0, float(max(values)))

    def bin_range(self, index: int) -> tuple[float, float]:
        """Return ``[L, U]`` containing every score of one bin.

        Published bounds are the bin's own; withheld ones are the neighbouring bins' means
        (the previous bin's largest score is at least its mean, the next bin's smallest at
        most its mean), and the outer bins are bounded by the support for standardized
        scores and unbounded otherwise.
        """
        if self.low is not None and self.high is not None:
            return float(self.low[index]), float(self.high[index])
        support = math.sqrt(self.n - 1) if self.standardized else math.inf
        lower = float(self.means[index - 1]) if index > 0 else -support
        upper = float(self.means[index + 1]) if index + 1 < len(self.means) else support
        return lower, upper


def _locate(bins: Bins, rank: int) -> tuple[int, int]:
    """Return (bin index, rank within the bin) of a 0-based global rank."""
    ends = np.cumsum(bins.counts)
    index = int(np.searchsorted(ends, rank, side="right"))
    return index, rank - (int(ends[index - 1]) if index else 0)


def order_statistic_bounds(bins: Bins, rank: int) -> tuple[float, float]:
    """Return bounds on the score at 0-based ``rank``, before any tolerance.

    For its bin, with ``c`` scores of mean ``m`` in ``[L, U]`` and local rank ``i``:
    the ``i`` lower scores are at most it and the ``c - i`` others at most ``U``, so it is at
    least ``(c m - (c - i) U) / i``; the ``i + 1`` scores up to it are at least ``L`` and the
    ``c - i - 1`` higher ones at least it, so it is at most ``(c m - (i + 1) L) / (c - i - 1)``;
    and it lies in ``[L, U]`` (exactly ``L`` or ``U`` for a published first or last score).
    """
    index, local = _locate(bins, rank)
    count = int(bins.counts[index])
    mean = float(bins.means[index])
    lower, upper = bins.bin_range(index)
    published = bins.low is not None and bins.high is not None
    low_bound, high_bound = lower, upper
    if local > 0 and math.isfinite(upper):
        low_bound = max(low_bound, (count * mean - (count - local) * upper) / local)
    if local < count - 1 and math.isfinite(lower):
        high_bound = min(high_bound, (count * mean - (local + 1) * lower) / (count - local - 1))
    if published and local == 0:
        high_bound = min(high_bound, lower)
    if published and local == count - 1:
        low_bound = max(low_bound, upper)
    return low_bound, high_bound


def quantile_bounds(bins: Bins, probability: float) -> tuple[float, float]:
    """Return bounds the ``numpy.quantile`` at ``probability`` must lie within.

    The quantile is ``(1 - w) z_a + w z_b`` for ranks ``a = floor(p (n - 1))`` and
    ``b = a + 1``, so it lies between the weighted lower and upper order-statistic bounds.
    The bounds are widened by :data:`RELATIVE_TOLERANCE` times the data's scale.
    """
    position = probability * (bins.n - 1)
    first = math.floor(position)
    second = min(first + 1, bins.n - 1)
    weight = position - first
    first_low, first_high = order_statistic_bounds(bins, first)
    second_low, second_high = order_statistic_bounds(bins, second)
    tolerance = RELATIVE_TOLERANCE * bins.scale()
    lower = (1 - weight) * first_low + weight * second_low if weight else first_low
    upper = (1 - weight) * first_high + weight * second_high if weight else first_high
    return lower - tolerance, upper + tolerance


def within_bin_ss_available(bins: Bins) -> float:
    """Return the frame's total within-bin sum of squares (standardized scores only).

    With population-SD standardization the scores' sum of squares is ``n``; the bins'
    means account for ``sum(count * mean**2)`` of it, and the rest is within bins.
    """
    return bins.n - float(np.sum(bins.counts * bins.means**2))


def within_bin_ss_required(bins: Bins, value: float, probability: float) -> dict[int, float]:
    """Return the least within-bin sum of squares each bin needs if the quantile is ``value``.

    If the quantile lies below its bin's mean, at least ``k`` of that bin's scores (those up
    to the lower rank) are at most ``value``; the least within-bin sum of squares with mean
    ``m`` is then ``k (m - value)**2 c / (c - k)`` (those ``k`` at ``value``, the rest equal).
    Symmetrically above the mean for the scores from the upper rank on. Requirements of one
    bin are not added twice.
    """
    position = probability * (bins.n - 1)
    first = math.floor(position)
    second = min(first + 1, bins.n - 1)
    required: dict[int, float] = {}
    index, local = _locate(bins, first)
    count, mean = int(bins.counts[index]), float(bins.means[index])
    at_most = local + 1
    if value < mean and at_most < count:
        required[index] = at_most * (mean - value) ** 2 * count / (count - at_most)
    index, local = _locate(bins, second)
    count, mean = int(bins.counts[index]), float(bins.means[index])
    at_least = count - local
    if value > mean and at_least < count:
        need = at_least * (value - mean) ** 2 * count / (count - at_least)
        required[index] = max(required.get(index, 0.0), need)
    return required


def grid_ends_possible(
    bins: Bins, start: float, stop: float, low_probability: float, high_probability: float
) -> bool:
    """Return whether a grid from ``start`` to ``stop`` can be the two quantiles.

    Both ends must lie within :func:`quantile_bounds` and, for standardized scores, the
    within-bin sum of squares they force together must not exceed what the frame has.
    """
    for value, probability in ((start, low_probability), (stop, high_probability)):
        lower, upper = quantile_bounds(bins, probability)
        if not lower <= value <= upper:
            return False
    if not bins.standardized:
        return True
    required = within_bin_ss_required(bins, start, low_probability)
    for index, need in within_bin_ss_required(bins, stop, high_probability).items():
        required[index] = max(required.get(index, 0.0), need)
    tolerance = RELATIVE_TOLERANCE * max(1.0, float(bins.n)) * 10
    return sum(required.values()) <= within_bin_ss_available(bins) + tolerance


__all__ = [
    "RELATIVE_TOLERANCE",
    "Bins",
    "grid_ends_possible",
    "order_statistic_bounds",
    "quantile_bounds",
    "within_bin_ss_available",
    "within_bin_ss_required",
]
