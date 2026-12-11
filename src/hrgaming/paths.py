"""Filesystem locations for the HR-gaming project.

Modules import paths from here instead of hard-coding relative strings, so the code
runs from any working directory. In a source checkout this module finds the repository
root from its own location. An installed package must set ``HRGAMING_ROOT`` to a
complete source repository, because a valid root must contain ``src/hrgaming``.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Literal


def resolve_repository_root(override: str | None) -> Path:
    """Return the resolved repository root after checking its sentinel paths.

    The sentinels are the regular file ``pyproject.toml`` and the directories
    ``config/analysis`` and ``src/hrgaming``. None may be a symlink or resolve outside
    the root. A wheel lacks ``src/hrgaming``, so an installed package passes
    ``HRGAMING_ROOT``, which gets the same checks as a source checkout.

    Args:
        override: Explicit repository path, or ``None`` to use the checkout that holds
            this module. The function does not read the environment itself.

    Raises:
        ValueError: If the override is not a non-empty string, or the candidate does
            not resolve, is not a directory, or lacks a sentinel.
    """
    if override is not None and (not isinstance(override, str) or not override.strip()):
        raise ValueError("repository root override must be a nonempty string path")
    raw_candidate = override if override is not None else str(Path(__file__).parents[2])
    candidate = Path(raw_candidate)
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"repository root candidate {candidate!s}: failed to resolve strictly; path must exist"
        ) from exc
    try:
        is_directory = resolved.is_dir()
    except OSError as exc:
        raise ValueError(
            f"repository root candidate {candidate!s}: sentinel inspection failed"
        ) from exc
    if not is_directory:
        raise ValueError(f"repository root candidate {candidate!s}: must be a real directory")
    sentinels = (
        ("pyproject.toml", "regular file", resolved / "pyproject.toml"),
        ("config/analysis", "directory", resolved / "config" / "analysis"),
        ("src/hrgaming", "directory", resolved / "src" / "hrgaming"),
    )
    for relative, kind, path in sentinels:
        try:
            mode = path.lstat().st_mode
            expected_type = stat.S_ISREG(mode) if kind == "regular file" else stat.S_ISDIR(mode)
            valid = expected_type and path.resolve(strict=True).is_relative_to(resolved)
        except FileNotFoundError:
            valid = False
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(
                f"repository root candidate {candidate!s}: sentinel inspection failed"
            ) from exc
        if not valid:
            raise ValueError(
                f"repository root candidate {candidate!s}: sentinel {relative} must be a "
                f"non-symlink {kind} contained under the canonical root"
            )
    return resolved


ROOT = resolve_repository_root(os.environ.get("HRGAMING_ROOT"))

# Environment variable naming this machine's figure validator directory, which the
# figure source audit authenticates. Without it, nature_figure_skill_dir returns a
# default under the home directory.
NATURE_FIGURE_SKILL_DIR_VARIABLE = "HRGAMING_NATURE_FIGURE_SKILL_DIR"


def nature_figure_skill_dir() -> Path:
    """Return the figure validator directory for this machine.

    ``HRGAMING_NATURE_FIGURE_SKILL_DIR`` selects the directory. When it is unset or
    empty, the function returns a default under the home directory. The function reads
    the variable on every call, so a change to the environment takes effect.
    """
    configured = os.environ.get(NATURE_FIGURE_SKILL_DIR_VARIABLE)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".codex/skills/nature-figure"


def registered_processed_path(dataset_id: str, name: str) -> str:
    """Return a registry file's canonical ``data/processed`` path from its dataset and name."""
    for value in (dataset_id, name):
        if (
            not isinstance(value, str)
            or not value.strip()
            or value in {".", ".."}
            or any(character in value for character in "/\\:")
            or any(ord(character) < 32 or ord(character) == 127 for character in value)
        ):
            raise ValueError("registry path identities must be safe basenames")
    directory = Path("data/processed")
    if dataset_id in {"NHANES_III", "NHANES_IV"}:
        directory /= "bloodchem"
    elif dataset_id == "MGH_COVID19":
        directory /= "proteomic"
    elif dataset_id == "NHANES_DNAM":
        directory /= dataset_id
    elif dataset_id in {"TCGA-SKCM", "TCGA-NORMAL"} and name != (
        f"{dataset_id}_transcriptomic_scores.csv"
    ):
        directory /= dataset_id
    return (directory / name).as_posix()


DEFAULT_DATASETS_PATH = ROOT / "config" / "datasets.yaml"
ANALYSIS_CONFIG_DIR = ROOT / "config" / "analysis"
ANALYSIS_SCHEMA_DIR = ROOT / "workflow" / "schemas" / "analysis"

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
BLOODCHEM = PROCESSED / "bloodchem"
PROTEOMIC = PROCESSED / "proteomic"

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURE_DATA = RESULTS / "figure_data"
FIGURE_INTERMEDIATES = RESULTS / "interim" / "figure_sources"
FIGURES = RESULTS / "figures"
REPORTS = RESULTS / "reports"
LOGS = ROOT / "logs"
REPOSITORY_TABLES = TABLES / "in_repository"
"""Directory where the Stage 04 and 05 producers write the in-repository per-frame tables."""
REPOSITORY_FIGURE_INTERMEDIATES = FIGURE_INTERMEDIATES / "in_repository"
"""Directory where the PH producer writes its in-repository Extended Data source projection."""


MERGE_STAGE = "05.merge_external_frames"
"""The only stage that may write the merged publication tables and the ED8 PH source."""
MERGED_TABLE_FILENAMES = (
    "all_gaming_results.csv",
    "gaming_sweeps.csv",
    "r2d_results.csv",
    "forest_hr_ci.csv",
    "ph_assumption_tests.csv",
    "robust_validation.csv",
)
MERGED_PH_SOURCE = FIGURE_INTERMEDIATES / "extended_data_figure_8_ph.csv"


def merge_owned_paths() -> tuple[Path, ...]:
    """Return the published paths only the Stage 05 merge may write."""
    return (*(TABLES / name for name in MERGED_TABLE_FILENAMES), MERGED_PH_SOURCE)


def _existing_ancestor(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return Path(path.anchor)


def _case_insensitive(path: Path) -> bool:
    """Return whether the volume holding ``path`` ignores letter case."""
    probe = _existing_ancestor(path)
    swapped = Path(str(probe).swapcase())
    if str(swapped) == str(probe):
        return False
    try:
        return swapped.exists() and os.path.samefile(probe, swapped)
    except OSError:
        return False


def same_location(first: Path, second: Path) -> bool:
    """Return whether two spellings name one filesystem location.

    The function resolves symlinks and compares existing targets by identity
    (``samefile``). On a case-insensitive volume it also compares the resolved paths
    case-folded, so a case alias of a file that does not exist yet still matches.
    """
    one, two = Path(first).resolve(), Path(second).resolve()
    if one == two:
        return True
    try:
        if one.exists() and two.exists() and os.path.samefile(one, two):
            return True
    except OSError:
        pass
    return _case_insensitive(one) and str(one).casefold() == str(two).casefold()


def require_not_merge_owned(path: Path, *, stage: str | None = None, role: str = "output") -> Path:
    """Refuse a job's write destination if any spelling of it names a merge-owned path.

    The check applies to every file a job opens for writing, including its outputs, its
    report or manifest, and its log. Only the Stage 05 merge may write a merge-owned path,
    and only as an output under that path's canonical spelling, so each published table
    receives its own payload. The merge also binds each output role to its table's path.

    Args:
        path: The destination about to be written.
        stage: The writing stage's identifier, or ``None`` for a writer outside any stage.
        role: ``"output"``, ``"manifest"`` (a stage report) or ``"log"``.

    Raises:
        ValueError: If ``path`` names a merged publication table or the ED8 PH source and
            the write is not the merge's own output to that exact path.
    """
    for owned in merge_owned_paths():
        if not same_location(path, owned):
            continue
        if (
            stage == MERGE_STAGE
            and role == "output"
            and (str(Path(path).resolve()) == str(owned.resolve()))
        ):
            return Path(path)
        raise ValueError(
            f"{path} is a merged publication table; only stage {MERGE_STAGE} may write it, "
            "as that table's own output"
        )
    return Path(path)


def require_repository_destination(directory: Path) -> Path:
    """Refuse ``results/tables`` or the figure-source directory as a per-frame destination.

    Only the Stage 05 merge (``hrgaming.producers.external_merge``) publishes the
    per-frame tables there. The in-repository writers publish under
    :data:`REPOSITORY_TABLES` or an isolated test directory. The check also refuses other
    spellings of those directories, such as a symlink or a case alias.

    Raises:
        ValueError: If ``directory`` is ``results/tables`` or the figure-source directory.
    """
    if any(same_location(directory, published) for published in (TABLES, FIGURE_INTERMEDIATES)):
        raise ValueError(
            f"{directory} holds the merged publication tables; in-repository per-frame "
            f"writers publish under {REPOSITORY_TABLES}"
        )
    return Path(directory)


DOCS = ROOT / "docs"


def _contained_path(root: Path, name: str, *, empty_message: str, containment_message: str) -> Path:
    """Return ``root/name`` after checking that the name stays inside ``root``."""
    if not isinstance(name, str) or not name.strip() or Path(name) == Path("."):
        raise ValueError(empty_message)
    relative = Path(name)
    if relative.is_absolute():
        raise ValueError(containment_message)
    resolved_root = root.resolve(strict=False)
    candidate = (resolved_root / relative).resolve(strict=False)
    if not candidate.is_relative_to(resolved_root):
        raise ValueError(containment_message)
    return candidate


def tcga_skcm_path(kind: Literal["raw", "interim", "processed"], name: str) -> Path:
    """Return the resolved path of ``name`` below ``data/<kind>/TCGA-SKCM`` without creating it.

    ``name`` may contain subdirectories.

    Raises:
        ValueError: If ``kind`` is unknown or ``name`` is empty, absolute, or
            resolves outside the declared dataset root (including via a live
            symlink).
    """
    roots = {"raw": RAW, "interim": INTERIM, "processed": PROCESSED}
    if kind not in roots:
        raise ValueError(f"TCGA-SKCM path kind must be one of {sorted(roots)}")
    return _contained_path(
        roots[kind] / "TCGA-SKCM",
        name,
        empty_message="TCGA-SKCM artifact name must be non-empty",
        containment_message="TCGA-SKCM artifact path must be contained in its dataset root",
    )


def tcga_normal_path(kind: Literal["raw", "interim", "processed"], name: str) -> Path:
    """Return a contained TCGA-NORMAL artifact path without creating directories."""
    roots = {"raw": RAW, "interim": INTERIM, "processed": PROCESSED}
    if kind not in roots:
        raise ValueError(f"TCGA-NORMAL path kind must be one of {sorted(roots)}")
    return _contained_path(
        roots[kind] / "TCGA-NORMAL",
        name,
        empty_message="TCGA-NORMAL artifact name must be non-empty",
        containment_message="TCGA-NORMAL artifact path must be contained in its dataset root",
    )


def ensure_dirs() -> None:
    """Create the output directories if they do not yet exist."""
    for d in (
        INTERIM,
        PROCESSED,
        BLOODCHEM,
        PROTEOMIC,
        TABLES,
        FIGURE_DATA,
        FIGURE_INTERMEDIATES,
        FIGURES,
        LOGS,
    ):
        d.mkdir(parents=True, exist_ok=True)


# Filename helpers. These functions are the only definition of the file naming convention.
def pheno_in(processed: Path, gse: str) -> Path:
    """Return the phenotype path ``<gse>_pheno.csv`` below an explicit processed root."""
    return processed / f"{gse}_pheno.csv"


def pheno(gse: str) -> Path:
    """Return the processed phenotype CSV for a GEO series accession."""
    return pheno_in(PROCESSED, gse)


def clock_predictions(gse: str) -> Path:
    """Return the DNAm clock prediction CSV for a GEO series accession."""
    return PROCESSED / f"{gse}_clock_predictions.csv"


def transcriptomic_scores(gse: str) -> Path:
    """Return the transcriptomic clock score CSV for a GEO series accession."""
    return PROCESSED / f"{gse}_transcriptomic_scores.csv"


def bloodchem(name: str) -> Path:
    """Return the blood-chemistry CSV for a table stem (no extension)."""
    return BLOODCHEM / f"{name}.csv"


def proteomic(name: str) -> Path:
    """Return the proteomic analysis CSV for a table stem (no extension)."""
    return PROTEOMIC / f"{name}.csv"


def precomputed_scores(name: str) -> Path:
    """Return ``data/processed/<name>/<name>.csv`` for a cohort with precomputed scores."""
    return PROCESSED / name / f"{name}.csv"
