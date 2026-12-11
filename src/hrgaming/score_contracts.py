"""Contracts shared by the Stage 01-03 heavy producers and their Stage 04-05 readers.

The module has no dependencies, so the processed-checkpoint boundary and the light Stage 04-07
workers can read the pyaging fill reports, NHANES follow-up origins and heavy provenance records
without importing any scoring code.
"""

from __future__ import annotations

FILL_REPORT_COLUMNS: tuple[str, ...] = (
    "sample",
    "clock",
    "features_total",
    "features_filled_absent",
    "features_filled_median",
    "reference_sex",
)
"""Columns of the fill report, one row per sample and clock.

The report counts the clock's model features and those filled as absent or with the
median, and records the reference sex.
"""

TIME_ORIGIN_COLUMNS: tuple[str, ...] = ("sampleID", "time_origin")
"""Columns of the NHANES ``<name>_time_origin.csv`` file of follow-up origins."""

TIME_ORIGINS: tuple[str, ...] = ("examination", "interview")
"""Possible origins of NHANES ``time``, the examination or, if absent, the interview."""

HEAVY_RECORD_DIRECTORY = "results/reports/provenance"
"""Directory of the provenance records (output SHA-256) of the heavy Stage 01-03 rules."""
