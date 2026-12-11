"""Check that analysis and figure-source tables hold the exact declared frame grid.

Callers pass the frame scope. Analysis stages pass ``frame_modalities(analysis.pyaging)``
and figure stages pass the publication inventory ``declared_frame_modalities()``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType

import pandas as pd

FrameScope = Mapping[tuple[str, str], str]

FIXED_ATTACK_METHODS = ("monotone", "age_blend")
FIXED_STATE_GRID = (
    ("original",),
    ("monotone",),
    ("age_blend",),
)
FIXED_STATE_METHODS: Mapping[str, str] = MappingProxyType(
    {"original": "original", "monotone": "monotone", "age_blend": "age_blend"}
)
"""The attack method behind each fixed score state, in ``FIXED_STATE_GRID`` order."""
ORIGINAL_CANDIDATE = "identity"
ROBUST_BLOCK_RULES = (
    "b8",
    "b12",
    "n_cuberoot",
    "2n_cuberoot",
    "n_pow_0_4",
    "sqrt_n_over_log_n",
)


def _modalities_match_declarations(frame: pd.DataFrame, modalities: FrameScope) -> bool:
    """Return whether every row's modality equals its declared frame modality."""
    expected = [
        modalities[(dataset, clock)]
        for dataset, clock in frame[["dataset", "clock"]].itertuples(index=False, name=None)
    ]
    return bool(frame["modality"].eq(expected).all())


def validate_declared_frame_grid(
    frame: pd.DataFrame,
    *,
    name: str,
    grid_columns: tuple[str, ...],
    expected_grid: Iterable[tuple[object, ...]],
    scope: FrameScope,
) -> None:
    """Require one row per declared frame and grid value, each with its declared modality.

    Args:
        frame: Table containing one or more rows per canonical dataset-clock frame.
        name: Artifact name used in validation errors.
        grid_columns: Columns that identify the required within-frame grid.
        expected_grid: Exact ordered-value tuples required once per declared frame.
        scope: Declared modality of every dataset-clock frame, in canonical order.

    Raises:
        ValueError: If schema, frame inventory, modality, uniqueness, or grid identity
            differs from the canonical declarations.
    """
    required = {"dataset", "modality", "clock", *grid_columns}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing declared-frame columns: {missing}")
    declared_keys = tuple(scope)
    observed_keys = set(frame[["dataset", "clock"]].itertuples(index=False, name=None))
    if observed_keys != set(declared_keys):
        missing_keys = sorted(set(declared_keys).difference(observed_keys))
        extra_keys = sorted(observed_keys.difference(declared_keys))
        raise ValueError(
            f"{name} declared frame inventory mismatch: missing={missing_keys}, extra={extra_keys}"
        )
    if not _modalities_match_declarations(frame, scope):
        raise ValueError(f"{name} modality must match each declared frame")

    grid = tuple(expected_grid)
    if not grid or any(len(values) != len(grid_columns) for values in grid):
        raise ValueError(f"{name} expected grid must contain nonempty fixed-width tuples")
    full_columns = ["dataset", "clock", *grid_columns]
    if frame.duplicated(full_columns).any():
        raise ValueError(f"{name} contains duplicate declared frame-grid keys")
    expected = {(dataset, clock, *values) for dataset, clock in declared_keys for values in grid}
    actual = set(frame[full_columns].itertuples(index=False, name=None))
    if actual != expected or len(frame) != len(expected):
        raise ValueError(f"{name} must contain the exact declared frame-grid product")


def require_declared_modalities(frame: pd.DataFrame, *, message: str, scope: FrameScope) -> None:
    """Require every row's modality to equal its declared frame modality.

    Args:
        frame: Table with ``dataset``, ``clock`` and ``modality`` columns whose
            dataset-clock keys have already been checked against the declarations.
        message: Exact error text raised when a row's modality drifts.
        scope: Declared modality of every dataset-clock frame.

    Raises:
        RuntimeError: If any row's modality differs from its declaration.
    """
    if not _modalities_match_declarations(frame, scope):
        raise RuntimeError(message)


def _is_label(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def table_fixed_candidates(
    frame: pd.DataFrame,
    *,
    method_column: str,
    message: str,
    candidate_column: str = "candidate",
) -> dict[str, str]:
    """Return the one candidate label a validated table records for each fixed method.

    Stage 07 renders from figure source tables that Stage 06 checked against the
    fixed-attack configuration, so it reads the labels back from the table. Each fixed
    method must carry one nonblank candidate on every row and Original must be the
    identity, so a relabelled row or a per-frame best-of-k selection fails the check.

    Raises:
        ValueError: With ``message`` if any method or candidate breaks that contract.
    """
    pairs = frame[[method_column, candidate_column]].drop_duplicates()
    methods = pairs[method_column]
    if (
        not methods.isin(tuple(FIXED_STATE_METHODS.values())).all()
        or methods.duplicated().any()
        or not pairs[candidate_column].map(_is_label).all()
        or not pairs.loc[methods.eq("original"), candidate_column].eq(ORIGINAL_CANDIDATE).all()
    ):
        raise ValueError(message)
    return dict(pairs.itertuples(index=False, name=None))


def table_fixed_states(
    frame: pd.DataFrame,
    *,
    method_column: str,
    message: str,
    state_column: str = "score_state",
    candidate_column: str = "candidate",
) -> dict[str, tuple[str, str]]:
    """Return each fixed score state's ``(method, candidate)`` as a validated table records it.

    Every row's method must be its state's fixed method, and the candidates must meet
    the rules of :func:`table_fixed_candidates`.

    Raises:
        ValueError: With ``message`` if any state, method, or candidate breaks the contract.
    """
    if not frame[state_column].map(FIXED_STATE_METHODS).eq(frame[method_column]).all():
        raise ValueError(message)
    candidates = table_fixed_candidates(
        frame, method_column=method_column, message=message, candidate_column=candidate_column
    )
    return {
        state: (method, candidates[method])
        for state, method in FIXED_STATE_METHODS.items()
        if method in candidates
    }
