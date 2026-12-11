"""Log sinks for the command-line producers that the heavy Snakemake rules call.

Each heavy rule passes ``--log`` and the ``run`` concern's ``--console-level`` and ``--file-level``.
:func:`rule_log` writes the run's records to that file and to the console, then removes both sinks.
"""

from __future__ import annotations

import argparse
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from loguru import logger

from hrgaming.paths import require_not_merge_owned


def add_log_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the required ``--log``, ``--console-level``, and ``--file-level`` options."""
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--console-level", required=True)
    parser.add_argument("--file-level", required=True)


@contextmanager
def rule_log(args: argparse.Namespace) -> Generator[None]:
    """Log to ``args.log`` at ``args.file_level`` and to the console inside the ``with`` block."""
    require_not_merge_owned(args.log, role="log")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    sinks = [
        logger.add(args.log, level=args.file_level),
        logger.add(lambda message: print(message, end=""), level=args.console_level),
    ]
    try:
        yield
    finally:
        for sink in sinks:
            logger.remove(sink)
