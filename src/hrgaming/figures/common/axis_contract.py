"""Shared quantitative transforms, labels, and tick formatting for figures."""

from __future__ import annotations

import math
from collections.abc import Iterable
from decimal import Decimal

import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, Formatter, FuncFormatter

from hrgaming.figures.common.style import TICK_LABEL_PT

AGE_BLEND_AXIS_LABEL = "Age-blend weight, $w$"
MONOTONE_DOSE_AXIS_LABEL = r"Iterations of $\log(1+x)$, $k$"
HR_SHORT_AXIS_LABEL = r"HR$_{\mathrm{SD}}$"
"""Hazard ratio per standard deviation, written compactly with an upright SD subscript."""

MONOTONE_DOSE_TICKS = ((0.0, "0"), (25.0, "25"), (50.0, "50"), (75.0, "75"), (100.0, "100"))
"""Ticks of the Extended Data 2 and 3 monotone dose axes, as ``(log1p iterations, label)``."""
AGE_BLEND_DOSE_TICKS = (
    (0.0, "0"),
    (0.5, "0.5"),
    (0.9, "0.9"),
    (0.99, "0.99"),
    (0.999, "0.999"),
)
"""Ticks of every age-blend dose axis, as ``(weight, label)``, drawn at -log10(1 - w)."""


def age_blend_display(values) -> np.ndarray:
    """Map age-blend weights to ``-log10(1-w)`` display coordinates."""
    numeric = np.asarray(values, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.log10(1.0 - numeric)


PLAIN_DECADE_WINDOW = (-3, 5)
"""Inclusive range of decade exponents written as plain numerals (0.001 to 100,000).

An axis whose tick decades all lie in this range uses plain numerals. A single decade
outside it switches the whole axis to mathtext powers.
"""

_NICE_DECADE_STEPS = (1, 2, 5, 10, 20, 25, 50)

_PLAIN_NUMBER_DIGITS = 12
"""Significant digits kept before counting the decimals a tick value needs.

Tick locations carry floating-point noise (``0.1 + 0.2`` is ``0.30000000000000004``).
Rounding to 12 significant digits first removes it, so the noise never adds decimals.
"""


def plain_number(value: float, *, decimals: int | None = None) -> str:
    """Write one tick value as a plain numeral, never in exponent notation.

    The numeral has thousands separators (``3,000``), a true minus sign (U+2212), a
    leading zero (``0.5``) and a bare ``0`` for any value that rounds to zero, whatever
    the decimal count.

    Args:
        value: Finite value to write.
        decimals: Digits after the decimal point. Pass one count for every tick of an
            axis; ``None`` uses the fewest that represent the value.

    Returns:
        The numeral as plain text.

    Raises:
        ValueError: If the value is not finite or ``decimals`` is negative.
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"plain numbers must be finite, not {value!r}")
    if decimals is None:
        exponent = Decimal(f"{number:.{_PLAIN_NUMBER_DIGITS}g}").normalize().as_tuple().exponent
        decimals = max(0, -int(exponent))
    elif decimals < 0:
        raise ValueError(f"decimals must be non-negative, not {decimals}")
    if round(number, decimals) == 0.0:
        return "0"
    numeral = f"{abs(number):,.{decimals}f}"
    return f"\N{MINUS SIGN}{numeral}" if number < 0.0 else numeral


def _is_plain_decade(exponent: float) -> bool:
    low, high = PLAIN_DECADE_WINDOW
    return low <= exponent <= high


def decades_need_powers(exponents: Iterable[float]) -> bool:
    """Return whether any decade exponent lies outside :data:`PLAIN_DECADE_WINDOW`."""
    return any(not _is_plain_decade(exponent) for exponent in exponents)


def format_decade_label(exponent: int, *, powers: bool) -> str:
    """Write one integer decade in its axis notation.

    Plain notation writes ``0.001`` to ``100,000``. Powers notation writes every nonzero
    decade as a mathtext power, ``$10^{k}$``. The zeroth decade reads ``1`` in both.

    Args:
        exponent: Integer power of ten.
        powers: Whether the axis is written in mathtext powers.

    Returns:
        The tick label.

    Raises:
        ValueError: If plain notation is requested outside :data:`PLAIN_DECADE_WINDOW`.
    """
    if exponent == 0:
        return "1"
    if powers:
        return f"$10^{{{exponent}}}$"
    if not _is_plain_decade(exponent):
        raise ValueError(
            f"10^{exponent} lies outside the plain decade window 10^{PLAIN_DECADE_WINDOW[0]} "
            f"to 10^{PLAIN_DECADE_WINDOW[1]}; write it as a power"
        )
    return plain_number(10.0**exponent)


def format_decade_exponent(exponent: int) -> str:
    """Write one integer decade as a mathtext power, and the zeroth decade as ``1``."""
    return format_decade_label(exponent, powers=True)


def tick_label_size(powers: bool) -> float:
    """Return the 5.5 pt tick size for either notation; power exponents are separate 5 pt text."""
    return TICK_LABEL_PT


def _decade_exponent(value: float) -> int | None:
    """Return the integer exponent of an exact positive power of ten, else ``None``."""
    if not math.isfinite(value) or value <= 0.0:
        return None
    exponent = round(math.log10(value))
    if not math.isclose(value, 10.0**exponent, rel_tol=1e-10, abs_tol=0.0):
        return None
    return exponent


def format_decade_tick(value: float) -> str:
    """Format a power-of-ten tick, plain from 0.001 to 100,000 and a mathtext power beyond.

    Returns an empty string for a value that is not a positive power of ten.
    """
    exponent = _decade_exponent(value)
    if exponent is None:
        return ""
    return format_decade_label(exponent, powers=not _is_plain_decade(exponent))


class DecadeFormatter(Formatter):
    """Label decade ticks with one notation per axis.

    The axis is plain while every located decade lies in :data:`PLAIN_DECADE_WINDOW`.
    Once one leaves it, :attr:`powers` is true and every nonzero decade is a mathtext
    power, so an axis never mixes the two notations. 10^0 still reads ``1``.
    """

    def __init__(self) -> None:
        """Start in plain-numeral notation until tick locations are known."""
        self.powers = False

    def set_locs(self, locs) -> None:
        """Choose the axis notation from every located tick."""
        super().set_locs(locs)
        exponents = (_decade_exponent(float(value)) for value in locs)
        self.powers = decades_need_powers(
            exponent for exponent in exponents if exponent is not None
        )

    def __call__(self, x, pos=None) -> str:
        """Label one tick, or return an empty string for a non-decade."""
        exponent = _decade_exponent(float(x))
        if exponent is None:
            return ""
        return format_decade_label(exponent, powers=self.powers or not _is_plain_decade(exponent))


def decade_ticks(lower: float, upper: float, max_intervals: int = 5) -> np.ndarray:
    """Return evenly stepped log10 decade ticks within ``[lower, upper]``.

    The step is the smallest of 1, 2, 5, 10, 20, 25 and 50 decades whose in-range
    multiples number at most ``max_intervals + 1``. The ticks are those multiples, so 0 is
    included whenever it lies in range.
    """
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
        raise ValueError("decade tick bounds must be finite and ordered")
    for step in _NICE_DECADE_STEPS:
        ticks = np.arange(math.ceil(lower / step), math.floor(upper / step) + 1) * step
        if len(ticks) <= max_intervals + 1:
            return ticks.astype(float)
    return ticks.astype(float)


def format_log_tick(value: float) -> str:
    """Format a positive log-axis tick, a decade by the window rule and any other value as plain."""
    if not math.isfinite(value) or value <= 0.0:
        return ""
    return format_decade_tick(value) or plain_number(value)


def decade_tick_formatter() -> DecadeFormatter:
    """Return the publication-wide Matplotlib decade formatter."""
    return DecadeFormatter()


def set_plain_linear_ticks(axis, ticks: Iterable[float]) -> None:
    """Fix linear ticks and write them as plain numerals with one decimal count per axis.

    Args:
        axis: Matplotlib x or y axis receiving the ticks.
        ticks: Tick values, already restricted to the view.
    """
    values = [float(tick) for tick in ticks]
    decimals = max(
        (len(plain_number(value).partition(".")[2]) for value in values),
        default=0,
    )
    axis.set_major_locator(FixedLocator(values))
    axis.set_major_formatter(FixedFormatter([plain_number(v, decimals=decimals) for v in values]))


def plain_tick_formatter(*, decimals: int | None = None) -> FuncFormatter:
    """Return a Matplotlib formatter that writes every tick with :func:`plain_number`."""
    return FuncFormatter(lambda value, _position: plain_number(value, decimals=decimals))


__all__ = [
    "AGE_BLEND_AXIS_LABEL",
    "AGE_BLEND_DOSE_TICKS",
    "HR_SHORT_AXIS_LABEL",
    "MONOTONE_DOSE_AXIS_LABEL",
    "MONOTONE_DOSE_TICKS",
    "PLAIN_DECADE_WINDOW",
    "DecadeFormatter",
    "age_blend_display",
    "decade_tick_formatter",
    "decade_ticks",
    "decades_need_powers",
    "format_decade_exponent",
    "format_decade_label",
    "format_decade_tick",
    "format_log_tick",
    "plain_number",
    "plain_tick_formatter",
    "set_plain_linear_ticks",
    "tick_label_size",
]
