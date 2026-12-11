"""Publish the CpGPT two-seed repeatability check as a results table with its note.

The ``cpgpt_repeatability`` rule (workflow/rules/cpgpt.smk) writes its table beside the
repeatability cohort's proxies. The table has one row per CpGPT plasma-protein proxy and one for the
resulting cpgptgrimage3 score, each giving the Pearson r and the maximum absolute difference between
the two seeds. This module validates the table and publishes it as
``results/tables/cpgpt_repeatability.csv``, with the companion note
``results/tables/cpgpt_repeatability.md`` stating what the check can show.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from hrgaming.configuration import CpGPTConfig
from hrgaming.io import dataframe_csv_bytes
from hrgaming.scoring.cpgpt import REPEATABILITY_COLUMNS

TABLE_FILENAME = "cpgpt_repeatability.csv"
NOTE_FILENAME = "cpgpt_repeatability.md"
TABLE_COLUMNS = ("dataset", *REPEATABILITY_COLUMNS)
HEAD_OUTPUT = "cpgptgrimage3"
LIMITATION = (
    "CpGPT 0.0.13's encoder is token-order-invariant; with the 4,689 vocabulary CpGs at or "
    "below `max_input_length`, the two-seed check measures floating-point nondeterminism only."
)


def build_table(source: pd.DataFrame, cpgpt: CpGPTConfig, proteins: Sequence[str]) -> pd.DataFrame:
    """Validate the two-seed repeatability rows and add the cohort as the first column.

    Args:
        source: The ``cpgpt_repeatability`` rule's table (:data:`REPEATABILITY_COLUMNS`).
        cpgpt: CpGPT settings naming the cohort and both seeds.
        proteins: The head's plasma-protein proxies, in contract order.

    Raises:
        ValueError: If the columns, rows, seeds, sample counts, or statistics differ from the
            configured check.
    """
    if tuple(source.columns) != REPEATABILITY_COLUMNS:
        raise ValueError("CpGPT repeatability table columns differ from the producer's")
    expected = (*proteins, HEAD_OUTPUT)
    if tuple(source["output"].astype(str)) != expected:
        raise ValueError("CpGPT repeatability rows must be every proxy, then cpgptgrimage3")
    if not (
        source["seed"].eq(cpgpt.seed).all()
        and source["repeatability_seed"].eq(cpgpt.repeatability_seed).all()
    ):
        raise ValueError("CpGPT repeatability seeds differ from the configured seeds")
    samples = source["n_samples"].to_numpy()
    if len(set(samples.tolist())) != 1 or samples[0] < 3:
        raise ValueError("CpGPT repeatability rows must share one cohort of samples")
    statistics = source.loc[:, ["pearson_r", "max_abs_difference"]].to_numpy(dtype=float)
    if (
        not np.isfinite(statistics).all()
        or (np.abs(statistics[:, 0]) > 1).any()
        or (statistics[:, 1] < 0).any()
    ):
        raise ValueError("CpGPT repeatability statistics are out of range")
    table = source.copy()
    table.insert(0, "dataset", cpgpt.repeatability_dataset)
    return table.loc[:, list(TABLE_COLUMNS)]


def render_note(cpgpt: CpGPTConfig) -> bytes:
    """Return the companion note stating the check's design and its limitation."""
    return (
        "# CpGPT repeatability\n\n"
        f"`{TABLE_FILENAME}` compares two CpGPT 0.0.13 runs of the `proteins` model on "
        f"{cpgpt.repeatability_dataset} (seeds {cpgpt.seed} and {cpgpt.repeatability_seed}, "
        f'`max_input_length` {cpgpt.max_input_length}, precision "{cpgpt.precision}" on '
        "CPU): per plasma-protein proxy and for the resulting cpgptgrimage3 score, the Pearson "
        "correlation and the maximum absolute difference between the runs.\n\n"
        f"{LIMITATION}\n"
    ).encode()


def serialize(table: pd.DataFrame, cpgpt: CpGPTConfig, *, tables_dir: Path) -> dict[Path, bytes]:
    """Return the table and note bytes for one transaction."""
    return {
        Path(tables_dir) / TABLE_FILENAME: dataframe_csv_bytes(
            table, index=False, expected_columns=TABLE_COLUMNS, unique_keys=("output",)
        ),
        Path(tables_dir) / NOTE_FILENAME: render_note(cpgpt),
    }
