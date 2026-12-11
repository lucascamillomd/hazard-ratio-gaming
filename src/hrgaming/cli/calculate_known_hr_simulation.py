#!/usr/bin/env python3
"""Publish the known-HR simulation tables, which use no study data.

The worker count is an execution setting (all cores by default). The log records it,
and it never changes the published tables.
"""

import argparse
import os
from pathlib import Path

from hrgaming.configuration import analysis_config_paths, load_analysis
from hrgaming.paths import LOGS, ROOT, TABLES
from hrgaming.producer_provenance import build_producer_context
from hrgaming.producers import analysis as producer
from hrgaming.sensitivity import known_hr_simulation as simulation
from hrgaming.stage_logging import run_stage


def _run(workers: int) -> None:
    analysis = load_analysis()
    context = build_producer_context(
        "05.calculate_known_hr_simulation",
        analysis,
        inputs=(),
        implementation_sources=(Path(__file__), Path(simulation.__file__)),
        package_names=("hrgaming", "numpy", "pandas", "lifelines", "scipy"),
        seed=analysis.known_hr_simulation.seed,
        randomness_scope="seeded",
    )
    producer.produce_known_hr_simulation(
        producer.KnownHrSimulationParams(
            analysis.known_hr_simulation,
            analysis.robust_hr,
            analysis.fixed_attacks,
            analysis.cox_fit,
        ),
        context,
        table_paths={role: TABLES / name for role, name in producer.KNOWN_HR_TABLES.items()},
        report_path=ROOT / "results/reports/stage_05_calculate_known_hr_simulation.json",
        workers=workers,
        log=print,
    )


def main(argv: list[str] | None = None) -> None:
    """Parse the worker count and run the simulation under standard stage logging."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    run_stage(
        "05-calculate-known-hr-simulation",
        lambda: _run(args.workers),
        log_dir=LOGS,
        config_paths=analysis_config_paths(ROOT),
        outputs=(TABLES,),
        invocation={"workers": args.workers},
    )


if __name__ == "__main__":
    main()
