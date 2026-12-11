#!/usr/bin/env python3
"""Publish the main figure source data outside Snakemake, exactly as the workflow rule does.

This script wraps ``python -m hrgaming.workflow_cli figure-source``. The settings come
from the current configuration manifest. The job, its inputs (including external
deliveries), its envelope and its report path are the same as the rule's
(``hrgaming.workflow_cli.figure_source_context``).
"""

from hrgaming.workflow_cli import run_standalone_stage06

if __name__ == "__main__":
    run_standalone_stage06("figure-source")
