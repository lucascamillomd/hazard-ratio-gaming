"""Quantitative figure data for the conditional-percentile illustration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hrgaming.configuration import FigureIllustrationConfig, RobustHrConfig
from hrgaming.core.robust_hr_transform import conditional_percentile_details

ILLUSTRATION_COLUMNS = (
    "subject_index",
    "age",
    "score",
    "percentile",
    "z",
    "selected",
    "record_type",
    "level",
    "value",
)


def transform_illustration_data(
    *, config: RobustHrConfig, illustration: FigureIllustrationConfig
) -> pd.DataFrame:
    """Return the exact fitted curves and inversion knots in a tidy audit table."""
    age = np.linspace(illustration.age_min, illustration.age_max, illustration.n)
    index = np.arange(illustration.n)
    centered = age - illustration.age_center
    score = (
        illustration.linear_coefficient * centered
        + illustration.quadratic_coefficient * centered**2
        + illustration.sine_amplitude * np.sin(illustration.sine_frequency * index)
        + illustration.cosine_amplitude * np.cos(illustration.cosine_frequency * index)
    )
    fit = conditional_percentile_details(score, age, config=config)
    rows = []
    for i in index:
        common = {
            "subject_index": i,
            "age": age[i],
            "score": score[i],
            "percentile": fit.percentiles[i],
            "z": np.sqrt(12) * (fit.percentiles[i] - 0.5),
            "selected": i == illustration.selected_index,
        }
        for level, value in zip(fit.levels, fit.quantiles[i], strict=True):
            rows.append({**common, "record_type": "quantile", "level": level, "value": value})
        if i == illustration.selected_index:
            for level, value in zip(fit.knot_levels[i], fit.knots[i], strict=True):
                rows.append(
                    {**common, "record_type": "inversion_knot", "level": level, "value": value}
                )
    return pd.DataFrame(rows)


def validate_illustration_source(
    source: pd.DataFrame, *, config: RobustHrConfig, illustration: FigureIllustrationConfig
) -> pd.DataFrame:
    """Check every curve row, subject value and highlighted inversion before rendering."""
    if not isinstance(source, pd.DataFrame) or tuple(source.columns) != ILLUSTRATION_COLUMNS:
        raise ValueError("illustration source must have the exact declared columns")
    numeric = source.drop(columns=["selected", "record_type"])
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in numeric.dtypes):
        raise ValueError("illustration values must be numeric")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("illustration values must be finite")
    if not pd.api.types.is_bool_dtype(source.selected.dtype):
        raise ValueError("illustration selected flags must be boolean")
    if not source.record_type.isin(("quantile", "inversion_knot")).all():
        raise ValueError("illustration record type is invalid")
    curves = source.loc[source.record_type.eq("quantile")]
    knots = source.loc[source.record_type.eq("inversion_knot")]
    if curves.duplicated(["subject_index", "level"]).any():
        raise ValueError("illustration curves contain duplicate subject/quantile rows")
    expected_levels = np.linspace(config.quantile_min, config.quantile_max, config.quantile_count)
    subjects = curves.drop_duplicates("subject_index")
    if not np.array_equal(subjects.subject_index.to_numpy(), np.arange(illustration.n)):
        raise ValueError("illustration subject grid differs from configuration")
    expected_ages = np.linspace(illustration.age_min, illustration.age_max, illustration.n)
    if not np.allclose(subjects.age, expected_ages, rtol=0, atol=1e-12):
        raise ValueError("illustration ages differ from configuration")
    for _, group in source.groupby("subject_index", sort=False):
        if group[["age", "score", "percentile", "z", "selected"]].nunique().ne(1).any():
            raise ValueError("illustration subject metadata must agree across records")
    for _, group in curves.groupby("subject_index", sort=False):
        if len(group) != config.quantile_count or not np.allclose(
            group.level, expected_levels, rtol=0, atol=1e-14
        ):
            raise ValueError("illustration quantile grid differs from configuration")
        if (np.diff(group.value) < 0).any():
            raise ValueError("illustration quantiles must be pointwise rearranged")
    if not subjects.percentile.between(config.quantile_min, config.quantile_max).all():
        raise ValueError("illustration percentiles must respect configured clipping")
    if not np.allclose(subjects.z, np.sqrt(12) * (subjects.percentile - 0.5), rtol=0, atol=1e-12):
        raise ValueError("illustration Z must use fixed reference scaling")
    selected = subjects.loc[subjects.selected]
    if len(selected) != 1 or int(selected.iloc[0].subject_index) != illustration.selected_index:
        raise ValueError("illustration must highlight the configured subject")
    if knots.empty or not knots.subject_index.eq(illustration.selected_index).all():
        raise ValueError("illustration inversion knots must belong to the highlighted subject")
    if not (np.diff(knots.value) > 0).all() or not (np.diff(knots.level) > 0).all():
        raise ValueError("illustration inversion knots must increase strictly")
    if not knots.level.between(config.quantile_min, config.quantile_max).all():
        raise ValueError("illustration knot percentiles are outside the quantile grid")
    selected_curve = curves.loc[curves.subject_index.eq(illustration.selected_index)]
    start = 0
    for knot in knots.itertuples():
        stops = [
            stop
            for stop in range(start + 1, len(expected_levels) + 1)
            if np.isclose(expected_levels[start:stop].mean(), knot.level, rtol=0, atol=1e-12)
        ]
        if len(stops) != 1:
            raise ValueError("illustration knots must partition the fitted quantile grid")
        stop = stops[0]
        if not np.isclose(
            selected_curve.value.iloc[start:stop].mean(), knot.value, rtol=1e-12, atol=1e-12
        ):
            raise ValueError("illustration knot must average its fitted quantile plateau")
        start = stop
    if start != len(expected_levels):
        raise ValueError("illustration knots must cover every fitted quantile")
    subject = selected.iloc[0]
    percentile = np.interp(
        subject.score,
        knots.value,
        knots.level,
        left=config.quantile_min,
        right=config.quantile_max,
    )
    if not np.isclose(subject.percentile, percentile, rtol=0, atol=1e-12):
        raise ValueError("illustration highlighted percentile differs from its interpolation")
    return source.copy(deep=True)
