"""Pure builders for fixed-state manuscript source tables.

The builders are public functions that accept a DataFrame or any iterable of dicts.
Their inputs are therefore untrusted, and each input check here guards against a real
caller mistake.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import declared_frame_modalities
from hrgaming.configuration import (
    FixedAttacksConfig,
    QuartilesConfig,
    RobustHrConfig,
    SweepsConfig,
)
from hrgaming.core.gaming_methods import fixed_attack_labels, fixed_score_states
from hrgaming.core.hr_metrics import WEAKLY_IDENTIFIED, reportable_finite_estimate_mask
from hrgaming.figures.common.registry import METHODS
from hrgaming.figures.extended_data_figure_3.data import (
    R2D_DOSE_DETAIL_COLUMNS,
    R2D_DOSE_SUMMARY_COLUMNS,
    R2D_EFFECT_COLUMNS,
    require_coherent_r2d,
    summarize_signed_r2d,
)
from hrgaming.frame_grid import (
    FIXED_ATTACK_METHODS,
    FIXED_STATE_GRID,
    FIXED_STATE_METHODS,
    validate_declared_frame_grid,
)
from hrgaming.sensitivity.robust_validation import METHOD, UNIT
from hrgaming.sensitivity.robust_validation import (
    ROBUST_VALIDATION_COLUMNS as _ROBUST_OUTPUT_COLUMNS,
)

_STATE_ORDER = {state: index for index, state in enumerate(FIXED_STATE_METHODS)}
_METHOD_ORDER = {method: index for index, method in enumerate(METHODS)}
_EFFECT_GRID = tuple((method,) for method in FIXED_ATTACK_METHODS)
_PRIMARY_STATUSES = {"ok", WEAKLY_IDENTIFIED, "fit_failed", "nonestimable", "nonfinite"}
_FOREST_STATUSES = {
    "ok",
    WEAKLY_IDENTIFIED,
    "invalid_analysis_frame",
    "not_identifiable",
    "constant_score",
    "fit_failed",
    "nonfinite_estimate",
    "invalid_result",
}
_EFFECT_REQUIRED = (
    "dataset",
    "modality",
    "clock",
    "primary_endpoint",
    "n",
    "n_events",
    "method",
    "attacked_variant",
    "original_HR",
    "original_p",
    "original_C",
    "attacked_HR",
    "attacked_CI_low",
    "attacked_CI_high",
    "attacked_p",
    "attacked_C",
    "fit_status",
    "fit_error",
)
_EFFECT_NUMERIC = (
    "original_HR",
    "original_p",
    "original_C",
    "attacked_HR",
    "attacked_CI_low",
    "attacked_CI_high",
    "attacked_p",
    "attacked_C",
)
_EFFECT_ESTIMATES = [
    "attacked_HR",
    "attacked_CI_low",
    "attacked_CI_high",
    "attacked_p",
    "attacked_C",
]
_EFFECT_OUTPUT_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "method",
    "candidate",
    "original_HR",
    "original_p",
    "original_C",
    "attacked_HR",
    "attacked_CI_low",
    "attacked_CI_high",
    "attacked_p",
    "attacked_C",
    "fit_status",
    "fit_error",
)
_SWEEP_REQUIRED = (
    "dataset",
    "modality",
    "clock",
    "method",
    "dose",
    "dose_label",
    "hr_estimator",
    "HR",
    "p",
    "C",
)
_DOSE_DETAIL_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "method",
    "dose",
    "dose_label",
    "hr_estimator",
    "HR",
    "p",
    "C",
    "fit_status",
    "fit_error",
)
_R2D_REQUIRED = (
    "dataset",
    "modality",
    "clock",
    "n",
    "n_events",
    "state_kind",
    "method",
    "dose",
    "dose_label",
    "signed_R2_D",
    "null_floor",
    "fit_status",
)
_R2D_KEYS = ["dataset", "clock", "state_kind", "method", "dose"]
_R2D_FIXED_GRID = tuple((method,) for method in FIXED_STATE_METHODS.values())
_R2D_ATTACKED_FIELDS = [
    "dataset",
    "clock",
    "method",
    "modality",
    "n",
    "n_events",
    "signed_R2_D",
    "null_floor",
    "fit_status",
]
# Main Figure 2 effect fields that pass through unchanged, so ED3 plots the same HR ratio as MF2.
_R2D_EFFECT_FIELDS = [
    "dataset",
    "modality",
    "clock",
    "n",
    "n_events",
    "method",
    "candidate",
    "fit_status",
    "log10_hr_ratio",
]
_FOREST_REQUIRED = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "score_state",
    "attack_method",
    "candidate",
    "hr",
    "ci_low",
    "ci_high",
    "p",
    "fit_status",
    "fit_error",
)
_FOREST_OUTPUT_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "score_state",
    "method",
    "candidate",
    "HR",
    "CI_low",
    "CI_high",
    "p",
    "fit_status",
    "fit_error",
)


def _as_frame(rows: pd.DataFrame | Iterable[dict], name: str) -> pd.DataFrame:
    # `rows` may be any iterable of dicts, so a caller can pass an empty input. Every later
    # rule holds trivially on zero rows, so without this check an empty source would build
    # an empty table and drop a whole panel without an error.
    frame = rows.copy(deep=True) if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"{name} must contain at least one row")
    return frame


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _numeric(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    # An iterable of dicts carries no dtype. Without this conversion a string "2.0", or a
    # column that pandas inferred as object, would reach the arithmetic below and be
    # compared or concatenated instead of added.
    for column in columns:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError):
            raise ValueError(f"{name}.{column} must be numeric") from None


def _validate_counts(frame: pd.DataFrame, name: str) -> None:
    for column in ("n", "n_events"):
        raw = frame[column]
        # pandas treats bool as numeric, so reject it here before it passes as 1 or 0.
        if raw.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{name}.{column} must be integer-valued numeric")
        _numeric(frame, (column,), name)
        values = frame[column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values) & (values == np.floor(values))):
            raise ValueError(f"{name}.{column} must be integer-valued numeric")
        frame[column] = values.astype(int)
    # Events are a subset of a nonempty sample. This check catches a join that multiplied rows.
    if (frame["n"] <= 0).any():
        raise ValueError(f"{name}.n must be greater than 0")
    if ((frame["n_events"] < 0) | (frame["n_events"] > frame["n"])).any():
        raise ValueError(f"{name}.n_events must satisfy 0 <= n_events <= n")


def _require_unique(frame: pd.DataFrame, keys: list[str], name: str) -> None:
    if frame.duplicated(keys, keep=False).any():
        raise ValueError(f"{name} contains duplicate {keys} keys")


def _sort(
    frame: pd.DataFrame,
    keys: list[str],
    orders: dict[str, dict[object, int]] | None = None,
) -> pd.DataFrame:
    # Row order sets the plot draw order, and with it the exact output bytes.
    # `kind="mergesort"` is the stable sort. Every caller sorts on keys that
    # _require_unique has already made unique, so stability does not change the result.
    # The repository uses the stable sort everywhere in case a caller sorts on a
    # non-unique key.
    result = frame.copy()
    sort_keys: list[str] = []
    temporary: list[str] = []
    for key in keys:
        if orders and key in orders:
            temp = f"__{key}_order"
            result[temp] = result[key].map(orders[key]).fillna(len(orders[key])).astype(int)
            sort_keys.extend((temp, key))
            temporary.append(temp)
        else:
            sort_keys.append(key)
    return (
        result.sort_values(sort_keys, kind="mergesort", na_position="last")
        .drop(columns=temporary)
        .reset_index(drop=True)
    )


def _validate_fixed_state_rows(
    frame: pd.DataFrame, name: str, fixed_attacks: FixedAttacksConfig
) -> None:
    # Check both the count and the identities, so a duplicated state cannot hide a missing
    # one. This catches a producer that picks the best of several candidates instead of
    # using the one prespecified candidate per state.
    expected = {
        (state, method, candidate)
        for state, (method, candidate) in fixed_score_states(fixed_attacks).items()
    }
    for _, group in frame.groupby(["dataset", "clock"], sort=False, dropna=False):
        actual = set(
            group[["score_state", "attack_method", "candidate"]].itertuples(index=False, name=None)
        )
        if actual != expected or len(group) != len(expected):
            raise ValueError(f"each {name} frame must contain the exact fixed state/candidates")


def _validate_fit_rows(
    frame: pd.DataFrame,
    *,
    status: str,
    error: str,
    estimates: list[str],
    name: str,
    allowed_statuses: set[str],
) -> None:
    if not frame[status].isin(allowed_statuses).all():
        raise ValueError(f"{name} contains an unknown fit_status")
    reportable = reportable_finite_estimate_mask(frame[status])
    # A failed fit must not keep an estimate, which would otherwise plot as a real value.
    values = frame[estimates].to_numpy(dtype=float)
    if not np.all(np.isnan(values[~reportable])):
        raise ValueError(f"{name} non-ok/non-reportable estimates must be missing")
    # A reportable fit must have a blank error, which catches a producer that caught an
    # exception and still wrote a fit.
    errors = frame[error].fillna("").astype(str)
    if errors[reportable].str.strip().ne("").any():
        raise ValueError(f"{name} ok/reportable rows require a blank error")
    if errors[~reportable].str.strip().eq("").any():
        raise ValueError(f"{name} non-ok/non-reportable rows require an explicit error")


def _require_ordered_interval(
    frame: pd.DataFrame, *, low: str, estimate: str, high: str, message: str
) -> None:
    # This catches swapped CI bounds.
    ordered = (frame[low] <= frame[estimate]) & (frame[estimate] <= frame[high])
    if not ordered.all():
        raise ValueError(message)


def _check_effect_coverage(source: pd.DataFrame, fixed_attacks: FixedAttacksConfig) -> None:
    coverage = source.groupby(["dataset", "clock"])["method"].agg(frozenset)
    if not coverage.map(lambda methods: methods == frozenset(METHODS)).all():
        raise ValueError("all_gaming_results must contain exactly the current registry methods")
    # This catches a producer that picks the best of several candidates.
    expected = source["method"].map(fixed_attack_labels(fixed_attacks))
    if expected.isna().any() or not source["attacked_variant"].eq(expected).all():
        raise ValueError("all_gaming_results must use the exact fixed candidate for each method")


def _check_effect_baseline(source: pd.DataFrame) -> None:
    # The baseline is the unattacked fit, so unlike an attacked fit it may never be
    # missing. Its HR is an exponentiated log-hazard and must be positive.
    baseline = source[["original_HR", "original_p", "original_C"]].to_numpy(float)
    if not np.isfinite(baseline).all() or (source["original_HR"] <= 0).any():
        raise ValueError(
            "all_gaming_results original-score estimates must be finite with positive HR"
        )
    if not source["original_p"].between(0, 1).all():
        raise ValueError("all_gaming_results.original_p must be between 0 and 1")
    if not source["original_C"].between(0, 1).all():
        raise ValueError("all_gaming_results.original_C must be between 0 and 1")


def _check_effect_attacks(source: pd.DataFrame) -> None:
    _validate_fit_rows(
        source,
        status="fit_status",
        error="fit_error",
        estimates=_EFFECT_ESTIMATES,
        name="all_gaming_results",
        allowed_statuses=_PRIMARY_STATUSES,
    )
    ok = reportable_finite_estimate_mask(source["fit_status"])
    ok_values = source.loc[ok, _EFFECT_ESTIMATES].to_numpy(float)
    if not np.isfinite(ok_values).all():
        raise ValueError("all_gaming_results fit-ok attack estimates must be finite")
    # P must lie in [0, 1], so a chi-square statistic written to the p column fails here.
    # C is an AUC-like index and must also lie in [0, 1].
    if (
        (source.loc[ok, ["attacked_HR", "attacked_CI_low", "attacked_CI_high"]] <= 0).any().any()
        or not source.loc[ok, "attacked_p"].between(0, 1).all()
        or not source.loc[ok, "attacked_C"].between(0, 1).all()
    ):
        raise ValueError("all_gaming_results fit-ok attack estimates are invalid")
    _require_ordered_interval(
        source.loc[ok],
        low="attacked_CI_low",
        estimate="attacked_HR",
        high="attacked_CI_high",
        message="all_gaming_results fit-ok attack interval must be ordered",
    )


def _project_effect_points(source: pd.DataFrame) -> pd.DataFrame:
    output = source.rename(
        columns={"primary_endpoint": "endpoint", "attacked_variant": "candidate"}
    ).loc[:, list(_EFFECT_OUTPUT_COLUMNS)]
    # This is the manuscript's effect size. It is a difference of logs, not of raw HRs,
    # because the fold change is multiplicative, so log10(attacked) - log10(original) is the
    # fold change in decades. The MF2 validator recomputes the same identity from the same
    # two columns. A raw subtraction would be just as deterministic, so `make verify`
    # alone would reproduce such an error without flagging it.
    output["log10_hr_ratio"] = np.log10(output["attacked_HR"]) - np.log10(output["original_HR"])
    output["delta_c"] = output["attacked_C"] - output["original_C"]
    return _sort(output, ["dataset", "clock", "method"], {"method": _METHOD_ORDER})


def build_effect_points(
    all_gaming_results: pd.DataFrame | Iterable[dict], fixed_attacks: FixedAttacksConfig
) -> pd.DataFrame:
    """Build one unpooled effect row per prespecified fixed attack.

    Args:
        all_gaming_results: The raw fixed-attack results, as a DataFrame or row dicts.
        fixed_attacks: Configuration whose labels every attack row must carry.

    Returns:
        One row per frame x method, carrying the derived log10 fold change and delta C.

    Raises:
        ValueError: If any schema, coverage, count, or estimate contract is violated.
    """
    source = _as_frame(all_gaming_results, "all_gaming_results")
    _require_columns(source, _EFFECT_REQUIRED, "all_gaming_results")
    _validate_counts(source, "all_gaming_results")
    _require_unique(source, ["dataset", "clock", "method"], "all_gaming_results")
    validate_declared_frame_grid(
        source,
        name="all_gaming_results",
        grid_columns=("method",),
        expected_grid=_EFFECT_GRID,
        scope=declared_frame_modalities(),
    )
    _check_effect_coverage(source, fixed_attacks)
    _numeric(source, _EFFECT_NUMERIC, "all_gaming_results")
    _check_effect_baseline(source)
    _check_effect_attacks(source)
    output = _project_effect_points(source)
    validate_declared_frame_grid(
        output,
        name="effect points",
        grid_columns=("method",),
        expected_grid=_EFFECT_GRID,
        scope=declared_frame_modalities(),
    )
    return output


def _map_sweep_methods(source: pd.DataFrame) -> None:
    # Sweeps are keyed by the dose-method label. Map them onto registry keys so the module
    # uses one set of names. An unmapped label is a sweep for a method the registry does
    # not declare, which would otherwise sort to the end and plot as a new arm.
    method_map = {spec.dose_method: key for key, spec in METHODS.items()}
    unknown = sorted(set(source["method"]).difference(method_map))
    if unknown:
        raise ValueError(f"unregistered sweep method(s): {unknown}")
    source["method"] = source["method"].map(method_map)


def _check_dose_labels(source: pd.DataFrame) -> None:
    # One dose value has one meaning within a (modality, method) arm. Two labels on one
    # dose mean that two different sweeps were pooled. The summary below would then
    # average across them while the axis kept whichever label sorted first.
    label_counts = source.groupby(["modality", "method", "dose"], sort=False, dropna=False)[
        "dose_label"
    ].nunique(dropna=False)
    if label_counts.gt(1).any():
        raise ValueError("gaming_sweeps has inconsistent dose_label within dose groups")


def _check_dose_estimators(source: pd.DataFrame) -> None:
    # The repository has two estimators of the age-blend HR. The sweeps use the numerical
    # Cox solve, and the primary tables use the exact analytic reparameterization. Their
    # values differ by tens of orders of magnitude at the top blend weights. Every sweep
    # row therefore names its estimator, so a reader does not take the exploratory
    # trajectory as contradicting the primary estimate.
    estimators = source["hr_estimator"]
    if not estimators.map(lambda value: isinstance(value, str)).all():
        raise ValueError("gaming_sweeps.hr_estimator must contain strings")
    if estimators.str.strip().eq("").any():
        raise ValueError("gaming_sweeps.hr_estimator must name an estimator on every row")
    source["hr_estimator"] = estimators.str.strip()
    # The summary below reports one estimator per (modality, method, dose) group, so two
    # estimators in one group would drop whichever did not sort first, without an error.
    group_counts = source.groupby(["modality", "method", "dose"], sort=False, dropna=False)[
        "hr_estimator"
    ].nunique(dropna=False)
    if group_counts.gt(1).any():
        raise ValueError("gaming_sweeps mixes hr_estimator values within one dose group")


def _mark_dose_fit_state(source: pd.DataFrame) -> pd.DataFrame:
    # A sweep point is estimable only if every reported quantity is in range. A finite but
    # out-of-range estimate is a producer bug, not a failed fit, so this check raises
    # instead of relabelling the point as nonestimable.
    finite = np.isfinite(source[["HR", "p", "C"]]).all(axis=1)
    valid = finite & source["HR"].gt(0) & source["p"].between(0, 1) & source["C"].between(0, 1)
    if (finite & ~valid).any():
        raise ValueError("gaming_sweeps finite estimates must have positive HR and p/C in [0, 1]")
    source["fit_status"] = np.where(valid, "ok", "nonfinite_estimate")
    source["fit_error"] = np.where(valid, "", "nonfinite_sweep_estimate")
    source.loc[~valid, ["HR", "p", "C"]] = np.nan
    return source.loc[:, list(_DOSE_DETAIL_COLUMNS)]


def _summarize_dose_quantiles(detail: pd.DataFrame, quartiles: QuartilesConfig) -> pd.DataFrame:
    # The sweep HRs span many orders of magnitude and are heavily skewed, so the panel
    # reports the median and IQR rather than a mean. The quantiles exclude the nonestimable
    # rows, which are counted separately, because folding them in as any finite value
    # would move the median.
    rows: list[dict[str, object]] = []
    for (modality, method, dose), group in detail.groupby(
        ["modality", "method", "dose"], sort=False, dropna=False
    ):
        estimable = group.loc[group["fit_status"].eq("ok")]
        record: dict[str, object] = {
            "modality": modality,
            "method": method,
            "dose": dose,
            "dose_label": group["dose_label"].iloc[0],
            # _check_dose_estimators has made the estimator single-valued within the group,
            # so the first row gives the estimator of the whole group.
            "hr_estimator": group["hr_estimator"].iloc[0],
            "n_total": len(group),
            "n_estimable": len(estimable),
            "n_nonestimable": int(len(group) - len(estimable)),
        }
        for column in ("HR", "C"):
            values = estimable[column].to_numpy(float)
            quantiles = (
                np.quantile(values, quartiles.probabilities) if len(values) else [np.nan] * 3
            )
            record.update(
                {
                    f"{column}_q25": float(quantiles[0]),
                    f"{column}_median": float(quantiles[1]),
                    f"{column}_q75": float(quantiles[2]),
                }
            )
        rows.append(record)
    return pd.DataFrame(rows)


def build_dose_summary(
    gaming_sweeps: pd.DataFrame | Iterable[dict],
    quartiles: QuartilesConfig,
    sweeps: SweepsConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return lossless clock-level dose detail and finite-fit summaries.

    Both outputs carry the producer's ``hr_estimator`` label unchanged, so the
    exploratory dose trajectories declare which estimator produced them rather than
    reading as an alternative value of the primary tables' estimand.

    Args:
        gaming_sweeps: The raw dose sweeps, as a DataFrame or row dicts. Every row
            must carry a nonempty ``hr_estimator`` string, single-valued within each
            ``(modality, method, dose)`` group.
        quartiles: Immutable configured summary probabilities.
        sweeps: Immutable declared dose grid.

    Returns:
        The per-clock detail table and the per-(modality, method, dose) quartile summary.

    Raises:
        ValueError: If any schema, dose, label, estimator, or estimate contract is
            violated.
    """
    source = _as_frame(gaming_sweeps, "gaming_sweeps")
    _require_columns(source, _SWEEP_REQUIRED, "gaming_sweeps")
    _require_unique(source, ["dataset", "clock", "method", "dose"], "gaming_sweeps")
    _numeric(source, ("dose", "HR", "p", "C"), "gaming_sweeps")
    # The dose is the x position, so it must be finite. HR, p and C may be nonfinite for a
    # failed sweep point, and _mark_dose_fit_state handles them.
    if not np.isfinite(source["dose"]).all():
        raise ValueError("gaming_sweeps.dose must be finite")
    _map_sweep_methods(source)
    dose_grid = (
        *(("monotone", float(dose)) for dose in sweeps.log1p_doses),
        *(("age_blend", float(dose)) for dose in sweeps.age_blend_doses),
    )
    validate_declared_frame_grid(
        source,
        name="gaming_sweeps",
        grid_columns=("method", "dose"),
        expected_grid=dose_grid,
        scope=declared_frame_modalities(),
    )
    _check_dose_labels(source)
    _check_dose_estimators(source)
    detail = _mark_dose_fit_state(source)
    validate_declared_frame_grid(
        detail,
        name="dose detail",
        grid_columns=("method", "dose"),
        expected_grid=dose_grid,
        scope=declared_frame_modalities(),
    )
    summary = _summarize_dose_quantiles(detail, quartiles)
    return (
        _sort(detail, ["dataset", "clock", "method", "dose"], {"method": _METHOD_ORDER}),
        _sort(summary, ["modality", "method", "dose"], {"method": _METHOD_ORDER}),
    )


def _r2d_source(r2d_results: pd.DataFrame | Iterable[dict]) -> pd.DataFrame:
    """Validate the Stage 04 R2_D table before either Extended Data 3 projection."""
    source = _as_frame(r2d_results, "r2d_results")
    _require_columns(source, _R2D_REQUIRED, "r2d_results")
    _validate_counts(source, "r2d_results")
    _require_unique(source, _R2D_KEYS, "r2d_results")
    _numeric(source, ("dose", "signed_R2_D", "null_floor"), "r2d_results")
    if not np.isfinite(source["dose"]).all():
        raise ValueError("r2d_results.dose must be finite")
    if not source["state_kind"].isin(("fixed", "sweep")).all():
        raise ValueError("r2d_results.state_kind must be fixed or sweep")
    require_coherent_r2d(source["signed_R2_D"], source["fit_status"], label="r2d_results")
    floors = source["null_floor"]
    if not (np.isfinite(floors) & floors.gt(0.0) & floors.le(1.0)).all():
        raise ValueError("r2d_results.null_floor must lie in (0, 1]")
    # Population, modality and null floor belong to the frame, not to a state. A state
    # fitted on a different population would otherwise be compared across frames.
    constants = source.groupby(["dataset", "clock"], sort=False)[
        ["modality", "n", "n_events", "null_floor"]
    ].nunique(dropna=False)
    if constants.gt(1).any(axis=None):
        raise ValueError("r2d_results n, n_events, modality and null_floor must be per frame")
    return source


def build_r2d_dose_summary(
    r2d_results: pd.DataFrame | Iterable[dict],
    quartiles: QuartilesConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the per-frame signed R2_D dose detail and its modality summary.

    The sweep methods are mapped onto the Extended Data 2 method names
    (``log1p`` to ``monotone``; ``age_blend`` keeps its name),
    exactly as :func:`build_dose_summary` maps them. Non-estimable rows stay in the
    detail as missing values; the summary excludes them from the median and quartiles
    and counts them in ``n_not_estimable``.

    Args:
        r2d_results: The Stage 04 R2_D table, as a DataFrame or row dicts.
        quartiles: Immutable configured summary probabilities, shared with
            :func:`build_dose_summary`.

    Returns:
        The detail (one row per frame x sweep method x dose) and the summary (one row
        per modality x sweep method x dose).

    Raises:
        ValueError: If any schema, grid, label, or status contract is violated.
    """
    source = _r2d_source(r2d_results)
    sweeps = source.loc[source["state_kind"].eq("sweep")].copy()
    _map_sweep_methods(sweeps)
    # Every frame must carry the same dose grid. Stage 06 checks it against the declared doses.
    grid = sorted(set(sweeps[["method", "dose"]].itertuples(index=False, name=None)))
    validate_declared_frame_grid(
        sweeps,
        name="r2d_results sweeps",
        grid_columns=("method", "dose"),
        expected_grid=grid,
        scope=declared_frame_modalities(),
    )
    if sweeps.groupby(["method", "dose"])["dose_label"].nunique(dropna=False).gt(1).any():
        raise ValueError("r2d_results has inconsistent dose_label within dose groups")
    detail = sweeps.loc[:, list(R2D_DOSE_DETAIL_COLUMNS)]
    rows: list[dict[str, object]] = []
    for (modality, method, dose), group in detail.groupby(
        ["modality", "method", "dose"], sort=False
    ):
        values = group["signed_R2_D"].to_numpy(float)
        q25, median, q75 = summarize_signed_r2d(values, quartiles)
        rows.append(
            {
                "modality": modality,
                "method": method,
                "dose": dose,
                "R2D_median": median,
                "R2D_q25": q25,
                "R2D_q75": q75,
                "n_frames": len(group),
                "n_not_estimable": int(np.count_nonzero(np.isnan(values))),
                "null_floor_median": float(np.median(group["null_floor"].to_numpy(float))),
            }
        )
    summary = pd.DataFrame(rows, columns=list(R2D_DOSE_SUMMARY_COLUMNS))
    return (
        _sort(detail, ["dataset", "clock", "method", "dose"], {"method": _METHOD_ORDER}),
        _sort(summary, ["modality", "method", "dose"], {"method": _METHOD_ORDER}),
    )


def _fixed_r2d_states(source: pd.DataFrame, fixed_attacks: FixedAttacksConfig) -> pd.DataFrame:
    fixed = source.loc[source["state_kind"].eq("fixed")]
    validate_declared_frame_grid(
        fixed,
        name="r2d_results fixed states",
        grid_columns=("method",),
        expected_grid=_R2D_FIXED_GRID,
        scope=declared_frame_modalities(),
    )
    labels = dict(fixed_score_states(fixed_attacks).values())
    if not fixed["dose_label"].eq(fixed["method"].map(labels)).all():
        raise ValueError("r2d_results fixed states must carry the configured fixed labels")
    return fixed


def build_r2d_effect_points(
    r2d_results: pd.DataFrame | Iterable[dict],
    all_gaming_results: pd.DataFrame | Iterable[dict],
    fixed_attacks: FixedAttacksConfig,
) -> pd.DataFrame:
    """Pair each frame's change in signed R2_D with its Main Figure 2 HR ratio.

    ``log10_hr_ratio`` and the HR ``fit_status`` come from :func:`build_effect_points`,
    the Main Figure 2 builder, so the two figures plot the same HR ratio by construction.

    Args:
        r2d_results: The Stage 04 R2_D table, as a DataFrame or row dicts.
        all_gaming_results: The raw fixed-attack results, as a DataFrame or row dicts.
        fixed_attacks: Configuration whose labels every fixed row must carry.

    Returns:
        One row per frame x fixed attack, with ``delta_signed_r2d`` equal to the attacked
        state's signed R2_D minus the original's (missing when either is not estimable).

    Raises:
        ValueError: If either input violates its contract, or the two tables disagree on
            a frame's population or modality.
    """
    effects = build_effect_points(all_gaming_results, fixed_attacks)
    fixed = _fixed_r2d_states(_r2d_source(r2d_results), fixed_attacks)
    original = fixed.loc[
        fixed["method"].eq("original"), ["dataset", "clock", "signed_R2_D", "fit_status"]
    ].rename(columns={"signed_R2_D": "original_signed_R2_D", "fit_status": "original_r2d_status"})
    attacked = fixed.loc[fixed["method"].isin(FIXED_ATTACK_METHODS), _R2D_ATTACKED_FIELDS].rename(
        columns={
            "modality": "r2d_modality",
            "n": "r2d_n",
            "n_events": "r2d_n_events",
            "signed_R2_D": "attacked_signed_R2_D",
            "fit_status": "attacked_r2d_status",
        }
    )
    merged = (
        effects.loc[:, _R2D_EFFECT_FIELDS]
        .merge(attacked, on=["dataset", "clock", "method"], how="left", validate="one_to_one")
        .merge(original, on=["dataset", "clock"], how="left", validate="many_to_one")
    )
    # Both scores must be ranked on the frame the HR was fitted on.
    for column in ("modality", "n", "n_events"):
        if not merged[column].eq(merged[f"r2d_{column}"]).all():
            raise ValueError(f"r2d_results {column} differs from all_gaming_results")
    merged["delta_signed_r2d"] = merged["attacked_signed_R2_D"] - merged["original_signed_R2_D"]
    output = merged.loc[:, list(R2D_EFFECT_COLUMNS)]
    return _sort(output, ["dataset", "clock", "method"], {"method": _METHOD_ORDER})


def _check_forest_fit_rows(source: pd.DataFrame) -> None:
    _validate_fit_rows(
        source,
        status="fit_status",
        error="fit_error",
        estimates=["hr", "ci_low", "ci_high", "p"],
        name="forest_hr_ci",
        allowed_statuses=_FOREST_STATUSES,
    )
    ok = reportable_finite_estimate_mask(source["fit_status"])
    # A Cox HR and its bounds are exponentiated log-hazards, so they must be positive.
    values = source.loc[ok, ["hr", "ci_low", "ci_high", "p"]].to_numpy(float)
    positive = source.loc[ok, ["hr", "ci_low", "ci_high"]].gt(0).all().all()
    if not np.isfinite(values).all() or not positive:
        raise ValueError("forest_hr_ci reportable estimates must be finite and positive")
    # P must lie in [0, 1], so a chi-square statistic written to the p column fails here.
    if not source.loc[ok, "p"].between(0, 1).all():
        raise ValueError("forest_hr_ci.p must be between 0 and 1")
    _require_ordered_interval(
        source.loc[ok],
        low="ci_low",
        estimate="hr",
        high="ci_high",
        message="forest_hr_ci reportable rows must have ordered interval",
    )


def build_interval_source(
    forest_hr_ci: pd.DataFrame | Iterable[dict], fixed_attacks: FixedAttacksConfig
) -> pd.DataFrame:
    """Validate and project the long fixed-state forest table.

    Args:
        forest_hr_ci: The raw long forest rows, as a DataFrame or row dicts.
        fixed_attacks: Configuration whose labels every fixed-state row must carry.

    Returns:
        One row per frame x fixed score state, in canonical state order.

    Raises:
        ValueError: If any schema, state, count, or interval contract is violated.
    """
    source = _as_frame(forest_hr_ci, "forest_hr_ci")
    _require_columns(source, _FOREST_REQUIRED, "forest_hr_ci")
    _validate_counts(source, "forest_hr_ci")
    _require_unique(source, ["dataset", "clock", "score_state"], "forest_hr_ci")
    validate_declared_frame_grid(
        source,
        name="forest_hr_ci",
        grid_columns=("score_state",),
        expected_grid=FIXED_STATE_GRID,
        scope=declared_frame_modalities(),
    )
    _validate_fixed_state_rows(source, "forest", fixed_attacks)
    _numeric(source, ("hr", "ci_low", "ci_high", "p"), "forest_hr_ci")
    _check_forest_fit_rows(source)
    output = source.rename(
        columns={"attack_method": "method", "hr": "HR", "ci_low": "CI_low", "ci_high": "CI_high"}
    ).loc[:, list(_FOREST_OUTPUT_COLUMNS)]
    output = _sort(output, ["dataset", "clock", "score_state"], {"score_state": _STATE_ORDER})
    validate_declared_frame_grid(
        output,
        name="interval source",
        grid_columns=("score_state",),
        expected_grid=FIXED_STATE_GRID,
        scope=declared_frame_modalities(),
    )
    return output


def build_robust_summary(
    robust_validation: pd.DataFrame | Iterable[dict],
    *,
    config: RobustHrConfig | None = None,
) -> pd.DataFrame:
    """Validate all fixed states of the primary conditional-percentile estimator."""
    from hrgaming.figures.main_figure_2.data import validate_robust_source

    source = _as_frame(robust_validation, "robust_validation")
    _require_columns(source, _ROBUST_OUTPUT_COLUMNS, "robust_validation")
    source = source.loc[:, list(_ROBUST_OUTPUT_COLUMNS)]
    if not source["method"].eq(METHOD).all() or not source["hr_unit"].eq(UNIT).all():
        raise ValueError("conditional-percentile method or unit is invalid")
    return validate_robust_source(source, config=config)
