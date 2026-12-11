"""Publish the privacy-preserving martingale source data outside Snakemake.

Run as a script, it does the same job as the workflow rule (``hrgaming.workflow_cli``)
and writes the same envelope. Imported, it exposes the frame builder with an injectable
diagnostic source for focused tests. Importing the module loads no data and writes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from hrgaming.analysis_frames import AnalysisFrame
from hrgaming.configuration import MartingaleConfig
from hrgaming.core.diagnostics import martingale_source as _production_martingale_source
from hrgaming.martingale_figure_data import (
    build_martingale_source_tables as _package_build_martingale_source_tables,
)

martingale_source = _production_martingale_source


def build_martingale_source_tables(
    frames: Iterable[AnalysisFrame], *, config: MartingaleConfig, max_workers: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build both martingale tables with this module's diagnostic source."""
    return _package_build_martingale_source_tables(
        frames,
        config=config,
        max_workers=max_workers,
        source=martingale_source,
        executor_factory=ProcessPoolExecutor,
    )


if __name__ == "__main__":
    # This wraps ``python -m hrgaming.workflow_cli martingale-source``. The job, its
    # inputs, seeded randomness, external boundary and report are the same as the
    # workflow rule's (``hrgaming.workflow_cli.martingale_source_context``).
    from hrgaming.workflow_cli import run_standalone_stage06

    run_standalone_stage06("martingale-source")
