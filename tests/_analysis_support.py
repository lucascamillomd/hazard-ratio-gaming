"""Shared synthetic builders for the analysis-partition tests."""

from __future__ import annotations

import numpy as np

from hrgaming.analysis_frames import AnalysisFrame


def synthetic_frame(
    score: np.ndarray,
    *,
    time: np.ndarray,
    event: np.ndarray,
    age: np.ndarray,
    dataset: str = "synthetic",
    modality: str = "test",
    clock: str = "clock",
    endpoint: str = "OS",
    orientation: float = 1.0,
    subject_prefix: str = "subject_",
) -> AnalysisFrame:
    """Return an ``AnalysisFrame`` whose counts and identifiers follow from its arrays."""
    event = np.asarray(event, dtype=float)
    n = len(event)
    return AnalysisFrame(
        dataset=dataset,
        modality=modality,
        clock=clock,
        endpoint=endpoint,
        score=np.asarray(score, dtype=float),
        time=np.asarray(time, dtype=float),
        event=event,
        age=np.asarray(age, dtype=float),
        subject_id=np.asarray([f"{subject_prefix}{index}" for index in range(n)]),
        orientation=orientation,
        n=n,
        n_events=int(event.sum()),
    )


def cubic_frame(score_start: float, score_stop: float, n: int = 30) -> AnalysisFrame:
    """Return a small frame whose cubic score has a steep, leverage-heavy lower tail."""
    return synthetic_frame(
        np.linspace(score_start, score_stop, n) ** 3,
        time=np.linspace(1.0, 30.0, n),
        event=np.resize([0.0, 1.0], n),
        age=np.linspace(40.0, 80.0, n),
    )


def blend_cohort(seed: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a well-conditioned age-correlated cohort whose blended Cox fits converge."""
    rng = np.random.default_rng(seed)
    age = rng.normal(65.0, 8.0, n)
    score = 0.5 * age + rng.normal(0.0, 5.0, n)
    time = rng.exponential(np.exp(-0.05 * (score - score.mean())) * 10.0)
    event = (rng.random(n) < 0.8).astype(float)
    return score, age, time, event
