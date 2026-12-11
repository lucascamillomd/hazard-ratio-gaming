"""Canonical fixed score states and analysis-frame validation."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from hrgaming.analysis_frames import AnalysisFrame
from hrgaming.arrays import as_float_vector
from hrgaming.configuration import FixedAttacksConfig
from hrgaming.core.gaming_methods import apply_fixed_attacks, fixed_score_states


class ScoreState(TypedDict):
    """One authorized fixed score state and its reporting labels."""

    score_state: str
    attack_method: str
    candidate: str
    score: NDArray[np.float64]


def score_states(frame: AnalysisFrame, config: FixedAttacksConfig) -> list[ScoreState]:
    """Return the three prespecified score states for one validated frame."""
    score, _, _, age = validate_frame_arrays(frame)
    vectors = apply_fixed_attacks(score, age, config)
    return [
        {
            "score_state": state,
            "attack_method": method,
            "candidate": candidate,
            "score": vectors[state],
        }
        for state, (method, candidate) in fixed_score_states(config).items()
    ]


def validate_frame_arrays(
    frame: AnalysisFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate every invariant required by fixed-state reconstruction."""
    if frame.age is None:
        raise ValueError("robust validation requires chronological age")
    if isinstance(frame.n, (bool, np.bool_)) or not isinstance(frame.n, Integral):
        raise ValueError("frame.n must be an integer")
    if frame.n < 10:
        raise ValueError("analysis frame must contain at least 10 rows")

    named_arrays = {
        name: as_float_vector(
            values,
            name,
            dimension_error=f"{name} must be a one-dimensional vector",
        )
        for name, values in {
            "score": frame.score,
            "time": frame.time,
            "event": frame.event,
            "age": frame.age,
        }.items()
    }
    if {len(values) for values in named_arrays.values()} != {int(frame.n)}:
        raise ValueError("analysis-frame arrays must have equal lengths matching frame.n")
    for name, values in named_arrays.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain only finite values")

    if not np.all(named_arrays["time"] > 0.0):
        raise ValueError("time must be strictly positive")
    if not np.all(np.isin(named_arrays["event"], (0.0, 1.0))):
        raise ValueError("event values must be 0 or 1")
    if isinstance(frame.n_events, (bool, np.bool_)) or not isinstance(frame.n_events, Integral):
        raise ValueError("frame.n_events must be an integer")
    observed_events = int(named_arrays["event"].sum())
    if frame.n_events != observed_events:
        raise ValueError(
            f"frame.n_events={frame.n_events} does not match event sum {observed_events}"
        )
    if (
        isinstance(frame.orientation, (bool, np.bool_))
        or not isinstance(frame.orientation, Real)
        or not np.isfinite(frame.orientation)
        or float(frame.orientation) not in (-1.0, 1.0)
    ):
        raise ValueError("frame.orientation must be finite and equal to -1 or 1")

    return (
        named_arrays["score"],
        named_arrays["time"],
        named_arrays["event"],
        named_arrays["age"],
    )
