"""Shared pytest configuration.

This module pins Matplotlib's backend to Agg before any test imports pyplot, so the
figure smoke tests never open an interactive window and behave the same on macOS
and headless Linux CI.

`requires_processed_data` gates the tests that read the real cohort inputs under
data/processed. That tree is about 33 GB and is kept out of git (see .gitignore),
so it exists on a workstation that has run the data stage but never in CI.
The sentinel file is GSE224218_pheno.csv, the first phenotype the canonical frame
iterator loads, so its absence means the processed tree is unusable for these tests.

`requires_committed_results` gates the tests that read the committed results/ tree
(published tables, figure data, figures and reports), docs/FIGURE_CONTRACT.md or the
private Git history. The public copy of the repository has none of these.
"""

import matplotlib
import pytest

from hrgaming import paths

matplotlib.use("Agg", force=True)

requires_processed_data = pytest.mark.skipif(
    not (paths.PROCESSED / "GSE224218_pheno.csv").exists(),
    reason="needs data/processed (~33 GB, not in git); run locally, not in CI",
)

requires_committed_results = pytest.mark.skipif(
    not (paths.ROOT / "results/tables").is_dir()
    or not (paths.ROOT / "docs/FIGURE_CONTRACT.md").is_file(),
    reason="needs the committed results/ tree and figure contract, which the public copy omits",
)
