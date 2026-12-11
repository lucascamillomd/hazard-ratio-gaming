"""Join known-HR simulation summaries to the population truth for each cell.

Standard age-blend rows carry the expected log HR ratio from the blend
identity. Monotone rows carry the median excess kurtosis of observed frames
within a factor of two of the simulated sample size, and the number of matches.
"""

from __future__ import annotations

from itertools import product
from types import MappingProxyType

import numpy as np
import pandas as pd

from hrgaming.configuration import FixedAttacksConfig, KnownHrSimulationConfig
from hrgaming.figures.common.validation import exact_columns, string_columns
from hrgaming.sensitivity.known_hr_dgp import design_cells
from hrgaming.sensitivity.known_hr_simulation import (
    ESTIMATORS,
    STATES,
    SUMMARY_COLUMNS,
    TRUTH_COLUMNS,
)

KNOWN_HR_FILENAME = "extended_data_figure_5_known_hr.csv"
KNOWN_HR_UNIQUE_KEYS = ("cell_id", "score_state", "estimator")
_DESIGN = ("family", "n", "true_hr", "sweeps")
_TRUTH_ONLY = tuple(column for column in TRUTH_COLUMNS if column not in SUMMARY_COLUMNS)
_KURTOSIS = ("real_kurtosis_median", "real_kurtosis_frames")
KNOWN_HR_COLUMNS = (
    *SUMMARY_COLUMNS,
    *_TRUTH_ONLY,
    "age_blend_weight",
    "analytic_log_ratio",
    *_KURTOSIS,
)
_CELL_COLUMNS = ("family", "n", "true_hr", "sweeps", *_TRUTH_ONLY, "age_blend_weight")
_TRUTH_BY_ESTIMATOR = {
    "standard": ("standard_hr", "standard_se_log"),
    "robust": ("robust_hr", "robust_se_log"),
}
_SWEEPS = frozenset({"effect", "size", "stress"})
_MONOTONE_METHOD = "monotone"
_ANALYTIC_TOLERANCE = 1e-12
ED5_SELECTIONS = MappingProxyType(
    {
        "edf5_known_hr_original_recovery": ("effect", ("original",)),
        "edf5_known_hr_monotone_ratio": ("effect", ("monotone",)),
        "edf5_known_hr_age_blend_ratio": ("effect", ("age_blend",)),
        "edf5_known_hr_size_bias": ("size", ("original",)),
        "edf5_known_hr_size_monotone_ratio": ("size", ("monotone",)),
    }
)


def _sweep_tokens(sweeps: pd.Series) -> pd.Series:
    return sweeps.map(lambda value: frozenset(value.split(";")))


def _analytic_log_ratio(frame: pd.DataFrame) -> np.ndarray:
    """Return ln(standard truth) * (1/c - 1) on standard age-blend rows, else NaN."""
    w = frame["age_blend_weight"].to_numpy(float)
    rho = frame["score_age_correlation"].to_numpy(float)
    c = (1.0 - w) / np.sqrt((1.0 - w) ** 2 + w**2 + 2.0 * w * (1.0 - w) * rho)
    line = np.log(frame["standard_hr"].to_numpy(float)) * (1.0 / c - 1.0)
    target = frame["score_state"].eq("age_blend") & frame["estimator"].eq("standard")
    return np.where(target.to_numpy(), line, np.nan)


def _real_kurtosis(n: pd.Series, all_gaming_results: pd.DataFrame) -> pd.DataFrame:
    """Return the real monotone excess-kurtosis median and frame count per simulated n."""
    gaming = all_gaming_results.loc[
        all_gaming_results["method"].eq(_MONOTONE_METHOD), ["n", "attacked_score_kurtosis"]
    ]
    gaming = gaming.loc[np.isfinite(gaming["attacked_score_kurtosis"].to_numpy(float))]
    reference = {}
    for size in n.unique():
        window = gaming.loc[gaming["n"].between(size / 2.0, 2.0 * size), "attacked_score_kurtosis"]
        reference[size] = (float(window.median()) if len(window) else np.nan, len(window))
    return pd.DataFrame(
        [reference[size] for size in n], columns=pd.Index(_KURTOSIS), index=n.index
    ).astype({"real_kurtosis_frames": "Int64"})


def build_known_hr_source(
    summary: pd.DataFrame,
    truth: pd.DataFrame,
    all_gaming_results: pd.DataFrame,
    fixed_attacks: FixedAttacksConfig,
) -> pd.DataFrame:
    """Join the Stage 05 summary to its truths and add the two declared references.

    Args:
        summary: ``known_hr_simulation_summary.csv``, one row per cell, state and estimator.
        truth: ``known_hr_simulation_truth.csv`` (one row per cell).
        all_gaming_results: Stage 04 fixed-attack table, read for its monotone
            ``n`` and ``attacked_score_kurtosis``.
        fixed_attacks: Owner of the fixed age-blend weight ``w``.

    Returns:
        The validated shared source in summary row order.
    """
    exact_columns(summary, SUMMARY_COLUMNS, role="known-HR summary")
    exact_columns(truth, TRUTH_COLUMNS, role="known-HR truth")
    if truth["cell_id"].duplicated().any():
        raise ValueError("known-HR truth must hold one row per cell")
    merged = summary.merge(
        truth, on="cell_id", how="left", suffixes=("", "_truth"), validate="many_to_one"
    )
    if merged["truth_n"].isna().any():
        raise ValueError("every known-HR summary cell requires its truth row")
    for column in _DESIGN:
        if not merged[column].eq(merged[f"{column}_truth"]).all():
            raise ValueError("known-HR summary design fields must equal the truth design")
    merged["age_blend_weight"] = float(fixed_attacks.age_blend_weight)
    merged["analytic_log_ratio"] = _analytic_log_ratio(merged)
    reference = _real_kurtosis(merged["n"], all_gaming_results)
    reference.loc[~merged["score_state"].eq("monotone")] = pd.NA
    merged[list(_KURTOSIS)] = reference
    source = merged.loc[:, list(KNOWN_HR_COLUMNS)].astype(
        {"real_kurtosis_median": float, "real_kurtosis_frames": "Int64"}
    )
    return validate_known_hr_source(source)


def _check_rows(frame: pd.DataFrame, *, role: str) -> pd.DataFrame:
    """Check the per-row contracts shared by the source and every panel slice."""
    exact_columns(frame, KNOWN_HR_COLUMNS, role=role)
    string_columns(frame, ("cell_id", "family", "sweeps", "score_state", "estimator"), role=role)
    if not frame["score_state"].isin(STATES).all() or not frame["estimator"].isin(ESTIMATORS).all():
        raise ValueError(f"{role} score states and estimators must be declared")
    tokens = _sweep_tokens(frame["sweeps"])
    if not tokens.map(lambda value: bool(value) and value <= _SWEEPS).all():
        raise ValueError(f"{role} sweeps must name declared sweeps")
    for estimator, (hr, se) in _TRUTH_BY_ESTIMATOR.items():
        rows = frame.loc[frame["estimator"].eq(estimator)]
        if not (rows["truth_hr"].eq(rows[hr]).all() and rows["truth_se_log"].eq(rows[se]).all()):
            raise ValueError(f"{role} truth must be the estimator-specific truth")
    weight = frame["age_blend_weight"].to_numpy(float)
    if not (np.isfinite(weight).all() and (weight >= 0).all() and (weight < 1).all()):
        raise ValueError(f"{role} age-blend weight must lie in [0, 1)")
    observed = frame["analytic_log_ratio"].to_numpy(float)
    expected = _analytic_log_ratio(frame)
    if not np.allclose(observed, expected, rtol=_ANALYTIC_TOLERANCE, atol=0.0, equal_nan=True):
        raise ValueError(f"{role} analytic log ratio must be the standard age-blend identity")
    monotone = frame["score_state"].eq("monotone")
    median = frame["real_kurtosis_median"].astype(float)
    frames = frame["real_kurtosis_frames"].astype(float)
    if (
        median.loc[~monotone].notna().any()
        or frames.loc[~monotone].notna().any()
        or frames.loc[monotone].isna().any()
        or not frames.loc[monotone].map(lambda value: value >= 0 and value.is_integer()).all()
        or not median.loc[monotone].isna().eq(frames.loc[monotone].eq(0)).all()
        or not np.isfinite(median.loc[monotone & frames.gt(0)]).all()
    ):
        raise ValueError(f"{role} real kurtosis reference must be set on monotone rows only")
    normalized = frame.copy(deep=True)
    normalized["real_kurtosis_frames"] = frames.astype("Int64")
    normalized["real_kurtosis_median"] = median
    return normalized


def _check_cells(frame: pd.DataFrame, states: tuple[str, ...], *, role: str) -> None:
    """Require each cell once per state and estimator with constant cell fields."""
    cells = tuple(dict.fromkeys(frame["cell_id"]))
    expected = set(product(cells, states, ESTIMATORS))
    keys = list(frame.loc[:, list(KNOWN_HR_UNIQUE_KEYS)].itertuples(index=False, name=None))
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"{role} must hold the complete cell x state x estimator grid")
    per_cell = frame.loc[:, ["cell_id", *_CELL_COLUMNS]].drop_duplicates()
    if len(per_cell) != len(cells):
        raise ValueError(f"{role} cell design and truth fields must be constant within a cell")


def validate_known_hr_source(source: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized copy after enforcing the complete shared ED5 contract."""
    frame = _check_rows(source, role="known-HR source")
    _check_cells(frame, STATES, role="known-HR source")
    tokens = set().union(*_sweep_tokens(frame["sweeps"]))
    if tokens != _SWEEPS:
        raise ValueError("known-HR source must cover the effect, size and stress sweeps")
    if (
        frame.loc[:, ["family", "n", "true_hr"]].drop_duplicates().shape[0]
        != frame["cell_id"].nunique()
    ):
        raise ValueError("known-HR source cells must have distinct designs")
    for key in ED5_SELECTIONS:
        select_known_hr_rows(frame, key)
    return frame


def _selection_mask(frame: pd.DataFrame, key: str) -> pd.Series:
    if key not in ED5_SELECTIONS:
        raise ValueError(f"unknown ED5 asset: {key}")
    sweep, states = ED5_SELECTIONS[key]
    in_sweep = _sweep_tokens(frame["sweeps"]).map(lambda value: sweep in value)
    return in_sweep & frame["score_state"].isin(states)


def _check_selection(rows: pd.DataFrame, key: str) -> None:
    """Require one panel slice's declared sweep design and complete grid."""
    sweep, states = ED5_SELECTIONS[key]
    _check_cells(rows, states, role=key)
    cells = rows.drop_duplicates("cell_id")
    in_sweep = _sweep_tokens(cells["sweeps"]).map(lambda value: sweep in value)
    if sweep == "effect":
        valid = in_sweep.all() and cells["n"].nunique() == 1 and cells["true_hr"].is_unique
    else:  # The sample-size sweep.
        valid = in_sweep.all() and cells["true_hr"].nunique() == 1 and cells["n"].is_unique
    if not valid or len(cells) < 2 or not cells["family"].eq("base").any():
        raise ValueError(f"{key} rows differ from its declared {sweep} selection")


def select_known_hr_rows(source: pd.DataFrame, key: str) -> pd.DataFrame:
    """Return one asset's declared slice of the shared source, in source row order."""
    rows = source.loc[_selection_mask(source, key)].reset_index(drop=True)
    _check_selection(rows, key)
    return rows


def expected_known_hr_cells(key: str, config: KnownHrSimulationConfig) -> tuple[str, ...]:
    """Return the panel's configured cells in design order."""
    if key not in ED5_SELECTIONS:
        raise ValueError(f"unknown ED5 asset: {key}")
    sweep = ED5_SELECTIONS[key][0]
    return tuple(cell.cell_id for cell in design_cells(config) if sweep in cell.sweeps)


def validate_known_hr_panel(
    rows: pd.DataFrame, key: str, config: KnownHrSimulationConfig
) -> pd.DataFrame:
    """Return a normalized copy of one asset's rows after its exact slice checks.

    Beyond the internal grid and sweep shape of the slice, the panel's cells must be
    exactly the configured selection, in design order, with the configured design.
    """
    if key not in ED5_SELECTIONS:
        raise ValueError(f"unknown ED5 asset: {key}")
    try:
        frame = _check_rows(rows, role=key)
        _check_selection(frame, key)
        expected = expected_known_hr_cells(key, config)
        design = {
            cell.cell_id: (cell.family, cell.n, cell.true_hr, ";".join(cell.sweeps))
            for cell in design_cells(config)
        }
        observed = frame.loc[:, ["cell_id", *_DESIGN]].drop_duplicates()
        if tuple(observed["cell_id"]) != expected or any(
            (row.family, row.n, row.true_hr, row.sweeps) != design[row.cell_id]
            for row in observed.itertuples(index=False)
        ):
            raise ValueError(
                f"{key} cells differ from the configured simulation design selection {expected}"
            )
    except ValueError as error:
        message = str(error)
        raise ValueError(message if key in message else f"{key}: {message}") from error
    return frame


def require_known_hr_design(source: pd.DataFrame, config: KnownHrSimulationConfig) -> None:
    """Require the source cells to be exactly the configured simulation design."""
    expected = {
        (cell.cell_id, cell.family, cell.n, cell.true_hr, ";".join(cell.sweeps))
        for cell in design_cells(config)
    }
    observed = source.loc[:, ["cell_id", *_DESIGN]].drop_duplicates()
    if len(observed) != len(expected) or set(observed.itertuples(index=False, name=None)) != (
        expected
    ):
        raise ValueError("known-HR source cells differ from the configured simulation design")
    if len(source) != len(expected) * len(STATES) * len(ESTIMATORS):
        raise ValueError("known-HR source must hold every design cell, state and estimator")


__all__ = [
    "ED5_SELECTIONS",
    "KNOWN_HR_COLUMNS",
    "KNOWN_HR_FILENAME",
    "KNOWN_HR_UNIQUE_KEYS",
    "build_known_hr_source",
    "expected_known_hr_cells",
    "require_known_hr_design",
    "select_known_hr_rows",
    "validate_known_hr_panel",
    "validate_known_hr_source",
]
