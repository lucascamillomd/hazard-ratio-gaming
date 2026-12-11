"""Build the post-attack linear age-residualization comparator."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from hrgaming.analysis_frames import AnalysisFrame, declared_frame_keys
from hrgaming.configuration import AnalysisConfig
from hrgaming.core.age_residualization import residualize_on_age
from hrgaming.core.hr_metrics import REPORTABLE_FINITE_FIT_STATUSES, standardized_hr
from hrgaming.selected_states import score_states

AGE_RESIDUALIZATION_COLUMNS = (
    "dataset",
    "modality",
    "clock",
    "endpoint",
    "n",
    "n_events",
    "score_state",
    "attack_method",
    "candidate",
    "residualized_hr",
    "residualized_ci_low",
    "residualized_ci_high",
    "residualized_p",
    "residualized_fit_status",
    "residualized_fit_error",
    "residualized_hr_ratio",
    "residual_sd",
    "residual_age_correlation",
)
_STATE_ORDER = {"original": 0, "monotone": 1, "age_blend": 2}


def canonical_frame_state_order(frame: pd.DataFrame) -> pd.DataFrame:
    """Order generated rows by the single canonical frame declaration."""
    frame_order = {key: index for index, key in enumerate(declared_frame_keys())}
    keys = list(frame[["dataset", "clock"]].itertuples(index=False, name=None))
    try:
        order = [frame_order[key] for key in keys]
    except KeyError as error:
        raise ValueError(f"ED6 source contains undeclared frame {error.args[0]!r}") from error
    return (
        frame.assign(_frame_order=order, _state_order=frame["score_state"].map(_STATE_ORDER))
        .sort_values(["_frame_order", "_state_order"], kind="mergesort")
        .drop(columns=["_frame_order", "_state_order"])
        .reset_index(drop=True)
    )


def _fit_fields(result: dict[str, object], *, prefix: str) -> dict[str, object]:
    """Project one standardized-HR result into the source-table vocabulary."""
    return {
        f"{prefix}_hr": float(result["hr"]),
        f"{prefix}_ci_low": float(result["ci_low"]),
        f"{prefix}_ci_high": float(result["ci_high"]),
        f"{prefix}_p": float(result["p"]),
        f"{prefix}_fit_status": str(result["fit_status"]),
        f"{prefix}_fit_error": str(result.get("error", "")),
    }


def build_age_residualization_source(
    frames: Iterable[AnalysisFrame], analysis: AnalysisConfig
) -> pd.DataFrame:
    """Fit every fixed score state after residualization on age.

    Each attack transforms the canonical oriented score first. The function then
    residualizes each resulting state on chronological age separately and fits it
    with the same age-adjusted Cox HR-per-SD routine.
    """
    rows: list[dict[str, object]] = []
    for frame in frames:
        post_fits: list[dict[str, object]] = []
        for state in score_states(frame, analysis.fixed_attacks):
            score = np.asarray(state["score"], dtype=float)
            residual = residualize_on_age(score, frame.age)
            post = standardized_hr(
                residual, frame.time, frame.event, age=frame.age, cox_fit=analysis.cox_fit
            )
            post_fits.append(post)
            rows.append(
                {
                    "dataset": frame.dataset,
                    "modality": frame.modality,
                    "clock": frame.clock,
                    "endpoint": frame.endpoint,
                    "n": frame.n,
                    "n_events": frame.n_events,
                    "score_state": state["score_state"],
                    "attack_method": state["attack_method"],
                    "candidate": state["candidate"],
                    **_fit_fields(post, prefix="residualized"),
                    "residualized_hr_ratio": float("nan"),
                    "residual_sd": float(np.std(residual, ddof=0)),
                    "residual_age_correlation": float(np.corrcoef(residual, frame.age)[0, 1]),
                }
            )

        original_post = post_fits[0]
        original_hr = float(original_post["hr"])
        start = len(rows) - len(post_fits)
        for offset, post in enumerate(post_fits):
            if (
                post["fit_status"] in REPORTABLE_FINITE_FIT_STATUSES
                and original_post["fit_status"] in REPORTABLE_FINITE_FIT_STATUSES
            ):
                rows[start + offset]["residualized_hr_ratio"] = float(post["hr"]) / original_hr

    if not rows:
        raise ValueError("age-residualization source requires at least one analysis frame")
    return canonical_frame_state_order(pd.DataFrame(rows, columns=AGE_RESIDUALIZATION_COLUMNS))


__all__ = [
    "AGE_RESIDUALIZATION_COLUMNS",
    "build_age_residualization_source",
    "canonical_frame_state_order",
]
