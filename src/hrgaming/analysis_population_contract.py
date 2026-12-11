"""Build and verify deterministic fingerprints of the in-repository analysis populations.

External frames (:mod:`hrgaming.external_frames`) have no participant-level population
in this repository, so the contract covers the in-repository frames only.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from hrgaming.analysis_frames import (
    AnalysisFrame,
    declared_biological_cohorts,
    declared_scope,
    external_frame_keys,
    repository_frame_keys,
)

_SCORE_SD_DDOF = 0


def ordered_subject_hash(values: Sequence[str]) -> str:
    """Return the SHA-256 of the subject identifiers, in order, joined by newlines as UTF-8."""
    normalized: list[str] = []
    for value in values:
        if not isinstance(value, (str, np.str_)):
            raise TypeError("ordered subject identifiers must be strings")
        item = str(value)
        if "\n" in item or "\r" in item:
            raise ValueError("ordered subject identifiers must not contain newline characters")
        normalized.append(item)
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def _finite_vector(frame: AnalysisFrame, field: str) -> np.ndarray:
    """Return one finite one-dimensional frame vector of the declared size."""
    values = np.asarray(getattr(frame, field), dtype=float)
    if values.ndim != 1 or len(values) != frame.n:
        raise ValueError(f"{frame.dataset}/{frame.clock} {field} must have length n")
    if not np.isfinite(values).all():
        raise ValueError(f"{frame.dataset}/{frame.clock} {field} must contain only finite values")
    return values


def dependence_label(dataset: str) -> str:
    """Return ``independent_cohort``, or the registered cohort the participants come from."""
    cohort = declared_biological_cohorts()[dataset]
    return "independent_cohort" if cohort == dataset else f"participants_drawn_from:{cohort}"


def _frame_item(frame: AnalysisFrame) -> dict[str, object]:
    """Build one JSON-compatible population and estimand fingerprint."""
    if isinstance(frame.n, (bool, np.bool_)) or not isinstance(frame.n, (int, np.integer)):
        raise ValueError(f"{frame.dataset}/{frame.clock} n must be an integer")
    if frame.n <= 0 or len(frame.subject_id) != frame.n:
        raise ValueError(f"{frame.dataset}/{frame.clock} n must equal retained subject count")
    score = _finite_vector(frame, "score")
    time = _finite_vector(frame, "time")
    event = _finite_vector(frame, "event")
    age = _finite_vector(frame, "age")
    if (time <= 0).any():
        raise ValueError(f"{frame.dataset}/{frame.clock} time must be strictly positive")
    if not np.isin(event, (0.0, 1.0)).all():
        raise ValueError(f"{frame.dataset}/{frame.clock} event must use exact binary coding")
    observed_events = int(event.sum())
    if frame.n_events != observed_events:
        raise ValueError(
            f"{frame.dataset}/{frame.clock} n_events must equal event sum "
            f"({frame.n_events} != {observed_events})"
        )
    orientation = float(frame.orientation)
    if not np.isfinite(orientation) or orientation not in (-1.0, 1.0):
        raise ValueError(f"{frame.dataset}/{frame.clock} orientation must be finite and +/-1")
    accounting = frame.population_accounting
    if accounting is None:
        raise ValueError(f"{frame.dataset}/{frame.clock} is missing population accounting")
    if accounting.input_rows < frame.n:
        raise ValueError(f"{frame.dataset}/{frame.clock} input rows cannot be below retained n")
    if accounting.exclusions_by_reason.get("excluded_any") != accounting.input_rows - frame.n:
        raise ValueError(
            f"{frame.dataset}/{frame.clock} excluded_any must equal input_rows minus n"
        )
    inventory = [clock for dataset, clock in repository_frame_keys() if dataset == frame.dataset]
    return {
        "dataset": frame.dataset,
        "modality": frame.modality,
        "clock": frame.clock,
        "canonical_clock_inventory": inventory,
        "endpoint": frame.endpoint,
        "event_coding": accounting.event_coding,
        "dependence_label": dependence_label(frame.dataset),
        "input_rows": accounting.input_rows,
        "permitted_missing_counts": dict(accounting.permitted_missing_counts),
        "complete_case_mask_sha256": accounting.complete_case_mask_sha256,
        "exclusions_by_reason": dict(accounting.exclusions_by_reason),
        "source_path_identity": list(accounting.source_path_identity),
        "ordered_subject_sha256": ordered_subject_hash(frame.subject_id.tolist()),
        "n": int(frame.n),
        "n_events": int(frame.n_events),
        "age_range": [float(age.min()), float(age.max())],
        "orientation": orientation,
        "score_population_sd": float(np.std(score, ddof=_SCORE_SD_DDOF)),
        "score_sd_ddof": _SCORE_SD_DDOF,
    }


def repository_frame_count() -> int:
    """Return the number of in-repository frames, the ``scope.yaml`` total minus external frames."""
    return declared_scope().expected_frames - len(external_frame_keys())


def build_population_contract(
    frames: Sequence[AnalysisFrame], *, repository_mode: bool = False
) -> dict[str, object]:
    """Build the canonical contract; in repository mode the frames must match the scope exactly."""
    declared = repository_frame_keys()
    expected = repository_frame_count()
    if len(declared) != expected or len(set(declared)) != expected:
        raise RuntimeError(f"declared analysis scope must contain exactly {expected} unique frames")
    order = {key: index for index, key in enumerate(declared)}
    frame_list = list(frames)
    keys = [(frame.dataset, frame.clock) for frame in frame_list]
    counts = Counter(keys)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"analysis population contract contains duplicate frames: {duplicates}")
    unexpected = sorted(key for key in keys if key not in order)
    if unexpected:
        raise ValueError(f"analysis population contract contains undeclared frames: {unexpected}")
    if repository_mode and (len(keys) != expected or set(keys) != set(declared)):
        raise ValueError(
            f"repository population contract requires exactly {expected} unique declared frames"
        )
    ordered_frames = sorted(frame_list, key=lambda frame: order[(frame.dataset, frame.clock)])
    return {
        "schema_version": 1,
        "frame_count": len(ordered_frames),
        "frames": [_frame_item(frame) for frame in ordered_frames],
    }


def render_population_contract(contract: Mapping[str, object]) -> bytes:
    """Render one contract as canonical UTF-8 JSON with a final newline."""
    try:
        rendered = json.dumps(
            contract,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("analysis population contract must be finite JSON data") from error
    return (rendered + "\n").encode("utf-8")


def verify_population_contract(contract: Mapping[str, object], golden_path: Path) -> None:
    """Raise if the contract's canonical bytes differ from the accepted golden file.

    The function never writes the golden file.
    """
    golden = Path(golden_path)
    if not golden.is_file():
        raise FileNotFoundError(f"accepted analysis-population golden does not exist: {golden}")
    observed = render_population_contract(contract)
    accepted = golden.read_bytes()
    if observed != accepted:
        raise ValueError(
            "analysis population contract differs from the accepted golden: "
            f"accepted_sha256={hashlib.sha256(accepted).hexdigest()}, "
            f"observed_sha256={hashlib.sha256(observed).hexdigest()}"
        )


__all__ = [
    "build_population_contract",
    "ordered_subject_hash",
    "render_population_contract",
    "verify_population_contract",
]
