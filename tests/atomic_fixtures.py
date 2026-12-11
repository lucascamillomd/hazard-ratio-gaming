"""Read committed same-stem atomic CSV roles for data-free figure tests."""

from __future__ import annotations

from hrgaming.figures.atomic_data import atomic_role_columns, read_atomic_figure_payload
from hrgaming.paths import FIGURE_DATA


def atomic_role(group: str, asset: str, role: str):
    """Return one exact role from a committed quantitative panel source."""
    path = FIGURE_DATA / group / f"{asset}.csv"
    return read_atomic_figure_payload(path, roles=atomic_role_columns(asset))[role]
