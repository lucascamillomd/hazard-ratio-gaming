"""Contracts for the Stage 04 Royston-Sauerbrei D / R2_D producer."""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from _analysis_support import synthetic_frame

from hrgaming.configuration import load_analysis
from hrgaming.core.r2d import royston_d
from hrgaming.core.transforms import iter_log1p
from hrgaming.producers import r2d as producer

_ANALYSIS = load_analysis()
_SWEEPS = _ANALYSIS.sweeps
_FIXED = _ANALYSIS.fixed_attacks
_COX = _ANALYSIS.cox_fit


def _frame(seed: int = 7, n: int = 120, *, negate: bool = False):
    rng = np.random.default_rng(seed)
    age = rng.normal(62.0, 9.0, n)
    score = 0.4 * age + rng.normal(0.0, 6.0, n)
    time = rng.exponential(np.exp(-0.04 * (score - score.mean())) * 10.0)
    event = (rng.random(n) < 0.6).astype(float)
    return synthetic_frame(
        -score if negate else score, time=time, event=event, age=age, dataset="DS", clock="clk"
    )


def _rows(frame) -> pd.DataFrame:
    return pd.DataFrame(
        producer.r2d_frame_rows(frame, fixed_attacks=_FIXED, sweeps=_SWEEPS, cox_fit=_COX)
    )


def test_rows_cover_the_declared_grid() -> None:
    """Three fixed states, then every log1p dose, then every age-blend dose, in order."""
    rows = _rows(_frame())
    assert tuple(rows.columns) == producer.R2D_RESULT_COLUMNS
    assert len(rows) == 3 + len(_SWEEPS.log1p_doses) + len(_SWEEPS.age_blend_doses)
    expected = [
        ("fixed", "original", 0.0, "identity"),
        ("fixed", "monotone", 50.0, _FIXED.monotone_variant),
        ("fixed", "age_blend", _FIXED.age_blend_weight, f"w={_FIXED.age_blend_weight}"),
        *(("sweep", "log1p", float(dose), "log1p iterations") for dose in _SWEEPS.log1p_doses),
        *(
            ("sweep", "age_blend", float(dose), "age-blend weight w")
            for dose in _SWEEPS.age_blend_doses
        ),
    ]
    observed = list(
        rows[["state_kind", "method", "dose", "dose_label"]].itertuples(index=False, name=None)
    )
    assert observed == expected
    assert not rows.duplicated(["dataset", "clock", "state_kind", "method", "dose"]).any()
    assert set(rows["fit_status"]) == {"ok"}


def test_population_matches_frame() -> None:
    """Every row reports the frame's own final population and event count."""
    frame = _frame()
    rows = _rows(frame)
    assert (rows["n"] == frame.n).all()
    assert (rows["n_events"] == frame.n_events).all()
    assert (rows["dataset"] == frame.dataset).all()
    assert (rows["clock"] == frame.clock).all()
    assert (rows["modality"] == frame.modality).all()


def test_fixed_original_equals_sweep_dose_zero() -> None:
    """The fixed original state and both sweeps at dose zero are the same score."""
    rows = _rows(_frame())
    original = rows.loc[rows["method"].eq("original"), "D"].item()
    log1p_zero = rows.loc[rows["method"].eq("log1p") & rows["dose"].eq(0.0), "D"].item()
    sweep = rows["state_kind"].eq("sweep")
    blend_zero = rows.loc[sweep & rows["method"].eq("age_blend") & rows["dose"].eq(0.0), "D"].item()
    assert original == log1p_zero == blend_zero
    # By rank invariance, every monotone state carries the original D exactly.
    monotone = rows.loc[rows["method"].isin(("log1p", "monotone")), "D"]
    assert (monotone == original).all()
    fixed_blend = rows.loc[
        rows["state_kind"].eq("fixed") & rows["method"].eq("age_blend"), "D"
    ].item()
    swept_blend = rows.loc[
        sweep & rows["method"].eq("age_blend") & rows["dose"].eq(_FIXED.age_blend_weight), "D"
    ].item()
    assert fixed_blend == swept_blend


def test_sweep_fits_the_original_once_and_each_blend_weight_once() -> None:
    """Only age, the original score and the distinct age blends need separate fits."""
    with patch.object(producer, "royston_d", wraps=royston_d) as fit:
        _rows(_frame())
    weights = {*_SWEEPS.age_blend_doses, _FIXED.age_blend_weight}
    assert fit.call_count == 2 + len(weights)


def test_monotone_rank_tie_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A monotone dose that merges distinct scores raises, naming frame and dose."""
    real = iter_log1p

    def merging(values, k):
        transformed = real(values, k)
        if k == 20:
            return np.round(transformed, 0)
        return transformed

    monkeypatch.setattr(producer, "iter_log1p", merging)
    with pytest.raises(ValueError, match=r"DS / clk: log1p dose 20 changes the score ranks"):
        _rows(_frame())


def test_fixed_monotone_rank_tie_names_the_configured_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fixed monotone state that merges scores names its variant, not a log1p dose."""
    real = producer.apply_fixed_attacks

    def merging(score, age, fixed_attacks):
        states = dict(real(score, age, fixed_attacks))
        states["monotone"] = np.round(states["monotone"], 0)
        return states

    monkeypatch.setattr(producer, "apply_fixed_attacks", merging)
    expected = rf"DS / clk: monotone {_FIXED.monotone_variant} changes the score ranks"
    with pytest.raises(ValueError, match=expected):
        _rows(_frame())


def test_age_reference_columns_constant_per_frame() -> None:
    """D_age and R2_D_age repeat the frame's age-only fit on every row."""
    frame = _frame()
    rows = _rows(frame)
    reference = royston_d(frame.age, frame.time, frame.event, cox_fit=_COX)
    assert (rows["D_age"] == reference["D"]).all()
    assert (rows["R2_D_age"] == reference["R2_D"]).all()


def test_null_floor_column() -> None:
    """The null floor is 1 / (1 + d * pi^2 / 6) for the frame's event count."""
    frame = _frame()
    rows = _rows(frame)
    assert (rows["null_floor"] == 1.0 / (1.0 + frame.n_events * math.pi**2 / 6)).all()


def test_signed_r2d_follows_score_direction() -> None:
    """Negating the score flips D and signed R2_D but leaves R2_D unchanged."""
    frame = _frame()
    flipped = _frame(negate=True)
    rows, reversed_rows = _rows(frame), _rows(flipped)
    original = rows.loc[rows["method"].eq("original")].iloc[0]
    negated = reversed_rows.loc[reversed_rows["method"].eq("original")].iloc[0]
    assert negated["D"] == pytest.approx(-original["D"])
    assert negated["R2_D"] == pytest.approx(original["R2_D"])
    assert negated["signed_R2_D"] == pytest.approx(-original["signed_R2_D"])


def test_serialization_rejects_an_undeclared_grid() -> None:
    """A synthetic frame outside the declared 49-frame scope never serializes."""
    rows = _rows(_frame())
    with pytest.raises(RuntimeError, match="declared frame"):
        producer.serialize_r2d_results(rows, analysis=_ANALYSIS)
