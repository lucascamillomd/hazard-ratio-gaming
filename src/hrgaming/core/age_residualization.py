"""Linear residualization of a score vector on chronological age."""

from __future__ import annotations

import numpy as np


def residualize_on_age(score: object, age: object) -> np.ndarray:
    """Return the OLS residuals of score regressed on an intercept and chronological age.

    The fit uses only the rows passed in. The residual vector keeps the input
    row order, has mean zero, and is orthogonal to the intercept and age
    columns up to numerical precision.

    Args:
        score: One finite score value per subject, with nonzero variance.
        age: One finite chronological age per subject, with nonzero variance.

    Raises:
        ValueError: If either input is malformed, nonfinite, shape-mismatched,
            constant, or too short to support the projection.
    """
    try:
        score_vector = np.asarray(score, dtype=float)
        age_vector = np.asarray(age, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("score and age must be numeric vectors") from None
    if score_vector.ndim != 1 or age_vector.ndim != 1:
        raise ValueError("score and age must be one-dimensional")
    if score_vector.shape != age_vector.shape:
        raise ValueError("score and age must have matching shapes")
    if len(score_vector) < 3:
        raise ValueError("age residualization requires at least three rows")
    if not np.isfinite(score_vector).all() or not np.isfinite(age_vector).all():
        raise ValueError("score and age must contain only finite values")
    if np.std(score_vector, ddof=0) <= 0.0:
        raise ValueError("score must have positive variance")
    if np.std(age_vector, ddof=0) <= 0.0:
        raise ValueError("age must have positive variance")

    design = np.column_stack((np.ones(len(age_vector)), age_vector))
    coefficients = np.linalg.lstsq(design, score_vector, rcond=None)[0]
    residual = score_vector - design @ coefficients
    residual -= residual.mean()
    residual_scale = float(np.std(residual, ddof=0))
    if not np.isfinite(residual_scale) or residual_scale <= 0.0:
        raise ValueError("score has no variation independent of age")
    return residual
