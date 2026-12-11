"""Isolated worktree orchestration for figure reproducibility verification."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from hrgaming.cleanup import CleanupScope, clean_generated
from hrgaming.configuration import ANALYSIS_CONCERNS, load_analysis
from hrgaming.io import sha256_file
from hrgaming.processed_checkpoint import (
    ADOPTION_SCHEMA_VERSION,
    resolve_adopted_analysis_inputs,
)
from hrgaming.stage_provenance import InputIdentity
from hrgaming.workflow import (
    canonical_json,
    read_configuration_manifest,
    validate_recorded_configuration,
)

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]

_GIT_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
_REBUILT_STAGE_REPORT_PATTERN = re.compile(r"stage_(?:04|05|06|07)_[A-Za-z0-9_]+\.json")
_FIGURE_EXPORT_SECTIONS = (
    "fixed_attacks",
    "quartiles",
    "robust_hr",
    "sweeps",
    "figure_data",
    "figure_illustration",
    "martingale",
    "pyaging",
    "known_hr_simulation",
)
_DAG_CONSUMED_SECTIONS = {
    "04.calculate_gaming": ("tcga_skcm", "tcga_normal", "fixed_attacks", "cox_fit", "pyaging"),
    "04.calculate_gaming_sweeps": ("tcga_skcm", "tcga_normal", "cox_fit", "sweeps", "pyaging"),
    "04.calculate_forest_hr_ci": (
        "tcga_skcm",
        "tcga_normal",
        "fixed_attacks",
        "cox_fit",
        "pyaging",
    ),
    "04.calculate_r2d_results": (
        "tcga_skcm",
        "tcga_normal",
        "fixed_attacks",
        "sweeps",
        "cox_fit",
        "pyaging",
    ),
    "04.calculate_ph_tests": ("tcga_skcm", "tcga_normal", "fixed_attacks", "pyaging"),
    "05.calculate_robust_validation": (
        "tcga_skcm",
        "tcga_normal",
        "fixed_attacks",
        "robust_hr",
        "cox_fit",
        "pyaging",
    ),
    "05.merge_external_frames": ("fixed_attacks", "sweeps", "robust_hr", "pyaging"),
    "05.calculate_derived_tables": ("quartiles", "fixed_attacks", "pyaging"),
    "05.calculate_frame_diagnostics": (
        "tcga_skcm",
        "tcga_normal",
        "fixed_attacks",
        "cox_fit",
        "pyaging",
    ),
    "05.calculate_known_hr_simulation": (
        "known_hr_simulation",
        "robust_hr",
        "fixed_attacks",
        "cox_fit",
    ),
    "06.calculate_figure_source_data": (
        "tcga_skcm",
        "tcga_normal",
        "fixed_attacks",
        "cox_fit",
        "robust_hr",
        "quartiles",
        "sweeps",
        "figure_data",
        "figure_illustration",
        "pyaging",
        "known_hr_simulation",
    ),
    "06.calculate_martingale_source_data": (
        "tcga_skcm",
        "tcga_normal",
        "martingale",
        "figure_data",
        "pyaging",
    ),
    "07.export_main_figure_1_parts": _FIGURE_EXPORT_SECTIONS,
    "07.export_main_figure_2_parts": _FIGURE_EXPORT_SECTIONS,
    "07.export_extended_data_parts": _FIGURE_EXPORT_SECTIONS,
    "07.export_all_figure_parts": _FIGURE_EXPORT_SECTIONS,
}
_CONFIG_INPUTS = frozenset(
    {
        *(f"config/analysis/{name}.yaml" for name in ANALYSIS_CONCERNS),
        "results/reports/configuration_manifest.json",
    }
)
_REQUIRED_SNAPSHOT_STAGES = frozenset(_DAG_CONSUMED_SECTIONS)
_GIT_REDIRECT_ENVIRONMENT = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)


class CleanroomTeardownError(RuntimeError):
    """Raised when a disposable worktree or temporary root cannot be removed completely."""


def _cleanroom_environment(worktree: Path, temporary_root: Path, python: Path) -> dict[str, str]:
    """Bind uv to the verified Python while keeping its project venv disposable."""
    environment = os.environ.copy()
    environment.pop("VIRTUAL_ENV", None)
    environment.pop("UV_PROJECT_ENVIRONMENT", None)
    if "HRGAMING_ROOT" in environment:
        environment["HRGAMING_ROOT"] = str(worktree)
    environment["PYTHONPATH"] = str(worktree / "src")
    environment["MPLCONFIGDIR"] = str(temporary_root / "matplotlib")
    environment["UV_PYTHON"] = str(python)
    return environment


def _teardown_cleanroom(
    repository: Path,
    worktree: Path,
    temporary_root: Path,
    *,
    runner: CommandRunner,
) -> CleanroomTeardownError | None:
    """Remove only the exact attempted worktree and its private filesystem tree."""
    failure: CleanroomTeardownError | None = None
    try:
        runner(
            ("git", "worktree", "remove", "--force", str(worktree)),
            cwd=repository,
            check=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        failure = CleanroomTeardownError(
            "exact git worktree removal failed; targeted manual recovery required"
        )
    if worktree.exists():
        if failure is None:
            failure = CleanroomTeardownError("git worktree removal incomplete")
        try:
            shutil.rmtree(worktree)
        except OSError:
            if failure is None:
                failure = CleanroomTeardownError("worktree filesystem removal failed")
    if worktree.exists() and failure is None:
        failure = CleanroomTeardownError("worktree removal verification failed")
    if temporary_root.exists():
        try:
            shutil.rmtree(temporary_root)
        except OSError:
            if failure is None:
                failure = CleanroomTeardownError("temporary directory removal failed")
    return failure


def _finish_cleanroom(
    primary: BaseException | None, teardown: CleanroomTeardownError | None
) -> None:
    """Keep the primary failure and chain any teardown failure to it instead of hiding it."""
    if primary is not None:
        if teardown is not None:
            raise primary.with_traceback(primary.__traceback__) from teardown
        raise primary.with_traceback(primary.__traceback__)
    if teardown is not None:
        raise teardown


def _require_python(python: Path) -> None:
    """Require an existing absolute interpreter path without resolving its symlinks."""
    if not python.is_absolute() or not python.is_file():
        raise ValueError(f"python must be an existing absolute executable path: {python}")


def verification_commands(python: Path) -> tuple[tuple[str, ...], ...]:
    """Return the ordered commands executed inside the disposable worktree.

    Args:
        python: Absolute Python executable from the validated project environment.

    Returns:
        Commands for font preflight, one whole-package exporter, and final comparison.
    """
    _require_python(python)
    executable = str(python)
    return (
        (
            executable,
            "-m",
            "hrgaming.cli.verify_outputs",
            "--preflight-font-only",
        ),
        (executable, "-m", "hrgaming.cli.export_all_figure_parts"),
        (
            executable,
            "-m",
            "hrgaming.cli.verify_outputs",
            "--results",
            "results/figures",
            "--pixel-compare-rasters",
        ),
    )


# The clean room is a light-path rebuild, so only these rules may be planned in it.
_LIGHT_RULE_SOURCES = ("workflow/rules/analysis.smk", "workflow/rules/figures.smk")
_LIGHT_WORKFLOW_RULES = frozenset({"all", "configuration_manifest"})
_RULE_DEFINITION = re.compile(r"^(?:rule|checkpoint) (\w+):", re.MULTILINE)
_PLAN_ROW = re.compile(r"^(\w+)\s+(\d+)\s*$")


def light_rule_names(root: Path) -> frozenset[str]:
    """Return the rules a light rebuild may plan: analysis, figures, and the checkpoint."""
    names = set(_LIGHT_WORKFLOW_RULES)
    for relative in _LIGHT_RULE_SOURCES:
        names.update(_RULE_DEFINITION.findall((root / relative).read_text(encoding="utf-8")))
    return frozenset(names)


def require_light_only_plan(dry_run_output: str, root: Path) -> None:
    """Refuse a Snakemake dry-run plan that schedules any heavy or acquisition rule.

    The guard fails closed. Output with neither a job-stats table nor "Nothing to be done" counts as
    unreadable and raises.
    """
    lines = dry_run_output.splitlines()
    if "Job stats:" not in lines:
        if any(line.startswith("Nothing to be done") for line in lines):
            return
        raise ValueError("clean-room dry-run plan is unreadable")
    counts: dict[str, int] = {}
    total: int | None = None
    for line in lines[lines.index("Job stats:") + 3 :]:
        match = _PLAN_ROW.match(line)
        if match is None:
            raise ValueError(f"clean-room dry-run plan is unreadable: {line!r}")
        name, count = match.group(1), int(match.group(2))
        if name == "total":
            total = count
            break
        counts[name] = count
    if not counts or total is None or sum(counts.values()) != total:
        raise ValueError("clean-room dry-run plan is unreadable: job counts do not reach a total")
    planned = set(counts)
    forbidden = sorted(planned - light_rule_names(root))
    if forbidden:
        raise ValueError(
            "clean-room light rebuild would plan heavy or acquisition rules: "
            + ", ".join(forbidden)
        )


def cleanroom_build_environment(environment: Mapping[str, str], root: Path) -> dict[str, str]:
    """Return the clean-room ``make all`` environment, limited to the light rules.

    ``SNAKE_RULE_LIMIT`` (Makefile) expands to ``--allowed-rules <light rules> --``,
    the same set the plan guard enforces, so the build cannot schedule a heavy job
    even if one appears after the configuration checkpoint is re-evaluated.
    """
    limited = dict(environment)
    limited["SNAKE_RULE_LIMIT"] = " ".join(
        ("--allowed-rules", *sorted(light_rule_names(root)), "--")
    )
    return limited


def check_light_only_plan(root: Path) -> None:
    """Dry-run ``all`` in ``root`` and refuse any heavy or acquisition rule in the plan."""
    process = subprocess.run(
        (
            sys.executable,
            "-m",
            "snakemake",
            "--snakefile",
            "workflow/Snakefile",
            "--cores",
            "1",
            "--dry-run",
            "--quiet",
            "rules",
            "all",
        ),
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    require_light_only_plan(process.stdout + process.stderr, root)


def full_verification_commands(python: Path) -> tuple[tuple[str, ...], ...]:
    """Return the full build-and-compare plan for a disposable worktree."""
    _require_python(python)
    executable = str(python)
    return (
        (executable, "-m", "hrgaming.cli.verify_outputs", "--preflight-font-only"),
        (
            executable,
            "-c",
            "from pathlib import Path; "
            "from hrgaming.verification_cleanroom import check_light_only_plan; "
            "check_light_only_plan(Path.cwd())",
        ),
        ("make", "all"),
        (
            executable,
            "-m",
            "hrgaming.cli.verify_outputs",
            "--results",
            "results",
        ),
    )


def _checked_run(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    runner: CommandRunner = subprocess.run,
) -> subprocess.CompletedProcess[str]:
    """Run one clean-room command and fail immediately on a nonzero exit."""
    return runner(
        tuple(command),
        cwd=cwd,
        env=None if env is None else dict(env),
        check=True,
        text=True,
    )


def _run_in_disposable_worktree(
    root: Path,
    python: Path,
    *,
    prefix: str,
    runner: CommandRunner,
    body: Callable[[Path, Path, dict[str, str]], None],
) -> None:
    """Run ``body`` in a detached ``HEAD`` worktree, then tear it down on every exit.

    ``body`` receives the caller repository, the disposable worktree, and the
    cleanroom subprocess environment. A failure in ``body`` stays primary and any
    teardown failure is chained to it.
    """
    repository = root.resolve(strict=True)
    _require_python(python)
    if not (repository / ".git").exists():
        raise ValueError(f"clean-room verification requires a Git worktree: {repository}")
    temporary_root = Path(tempfile.mkdtemp(prefix=prefix))
    worktree = temporary_root / "repository"
    primary: BaseException | None = None
    try:
        _checked_run(
            ("git", "worktree", "add", "--detach", str(worktree), "HEAD"),
            cwd=repository,
            runner=runner,
        )
        body(repository, worktree, _cleanroom_environment(worktree, temporary_root, python))
    except BaseException as exc:
        primary = exc
    teardown = _teardown_cleanroom(repository, worktree, temporary_root, runner=runner)
    _finish_cleanroom(primary, teardown)


def verify_figures_in_disposable_worktree(
    root: Path,
    python: Path,
    *,
    runner: CommandRunner = subprocess.run,
) -> None:
    """Rebuild and compare figures without mutating the caller's worktree.

    A detached Git worktree at the caller's current ``HEAD`` supplies both the
    committed source data and the comparison baseline. Only that disposable tree's
    figure directory is removed before export. After either success or failure,
    exact-target teardown removes the worktree before returning or re-raising, so the
    repository being verified retains its complete committed figure package throughout.

    Args:
        root: Repository worktree whose current ``HEAD`` is being verified.
        python: Absolute executable from its locked Python environment.
        runner: Injectable subprocess boundary used by focused failure tests.

    Raises:
        ValueError: If ``root`` or ``python`` is not the required concrete path.
        subprocess.CalledProcessError: If Git, an exporter, or verification fails.
    """

    def rebuild_and_compare(_repository: Path, worktree: Path, environment: dict[str, str]) -> None:
        commands = verification_commands(python)
        _checked_run(commands[0], cwd=worktree, env=environment, runner=runner)
        clean_generated(CleanupScope.FIGURES, worktree)
        for command in commands[1:]:
            _checked_run(command, cwd=worktree, env=environment, runner=runner)

    _run_in_disposable_worktree(
        root, python, prefix="hrgaming-verify-ci-", runner=runner, body=rebuild_and_compare
    )


def _clear_disposable_output_tree(
    worktree: Path,
    relative: Path,
    suffixes: frozenset[str],
    *,
    preserved_names: frozenset[str] = frozenset(),
) -> None:
    """Remove declared regular files from one exact disposable result directory."""
    base = worktree / relative
    if not base.is_dir() or base.is_symlink():
        raise ValueError(f"disposable output directory is unsafe or missing: {base}")
    files = tuple(sorted(base.rglob("*")))
    for path in files:
        if path.is_symlink():
            raise ValueError(f"disposable output contains a symlink: {path}")
        if path.is_file() and path.name not in preserved_names and path.suffix not in suffixes:
            raise ValueError(f"undeclared disposable output: {path}")
        if not path.is_file() and not path.is_dir():
            raise ValueError(f"disposable output must be regular: {path}")
    for path in files:
        if path.is_file() and path.name not in preserved_names:
            path.unlink()
    for path in reversed(files):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


# Heavy (``make heavy``) outputs published under ``results/tables``. ``make all``
# cannot rebuild them, so the disposable tree keeps its accepted copies.
_HEAVY_TABLE_OUTPUTS = frozenset({"cpgpt_repeatability.csv", "cpgpt_repeatability.md"})
_DISPOSABLE_TABLE_SUFFIXES = frozenset({".csv", ".json"})


def _clear_disposable_tables(worktree: Path) -> None:
    """Remove the light-path tables from a disposable tree, keeping heavy outputs."""
    _clear_disposable_output_tree(
        worktree,
        Path("results/tables"),
        _DISPOSABLE_TABLE_SUFFIXES,
        preserved_names=_HEAVY_TABLE_OUTPUTS,
    )


def _copy_authenticated_input(
    repository: Path, worktree: Path, identity: InputIdentity, *, label: str
) -> None:
    """Copy one declared input into the worktree and re-check its recorded identity."""
    destination = worktree / identity.identifier
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / identity.identifier, destination)
    except OSError as exc:
        raise RuntimeError(f"cleanroom {label} materialization failed") from exc
    if (
        destination.is_symlink()
        or destination.stat().st_size != identity.size_bytes
        or sha256_file(destination) != identity.sha256
    ):
        raise RuntimeError(f"cleanroom {label} materialization identity mismatch")


def _materialize_analysis_inputs(repository: Path, worktree: Path) -> None:
    """Copy the exact adopted processed checkpoint into private cleanroom storage."""
    adoption = repository / "results/reports/processed_checkpoint_adoption.json"
    identities = resolve_adopted_analysis_inputs(repository, adoption)
    for identity in identities:
        relative = Path(identity.identifier)
        if relative.parts[:2] != ("data", "processed"):
            raise ValueError("cleanroom input inventory must contain only processed data")
        _copy_authenticated_input(repository, worktree, identity, label="input")


def _support_input_identity(
    repository: Path,
    identifier: object,
    expected_sha256: object,
    expected_size: object | None,
    *,
    allowed_prefix: tuple[str, ...],
    role: str,
) -> InputIdentity:
    """Validate one declared checkpoint-support input without following links."""
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("cleanroom support input path must be a nonempty string")
    relative = Path(identifier)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.parts[: len(allowed_prefix)] != allowed_prefix
    ):
        raise ValueError(
            f"cleanroom support input path is outside its declared class: {identifier}"
        )
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
    ):
        raise ValueError(f"cleanroom support input SHA-256 is invalid: {identifier}")
    source = repository / relative
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"cleanroom support input is missing or unsafe: {identifier}")
    observed_size = source.stat().st_size
    if expected_size is not None and (
        type(expected_size) is not int or expected_size < 0 or expected_size != observed_size
    ):
        raise ValueError(f"cleanroom support input size drift: {identifier}")
    if sha256_file(source) != expected_sha256:
        raise ValueError(f"cleanroom support input identity drift: {identifier}")
    return InputIdentity(identifier, expected_sha256, observed_size, role)


def _materialize_checkpoint_support_inputs(repository: Path, worktree: Path) -> None:
    """Copy the standalone score blocks a pre-pyaging (schema 2) adoption binds.

    A schema-3 adoption binds every Stage 04 input in its inventory, which
    :func:`_materialize_analysis_inputs` copies, and has no support inputs.
    """
    reports = repository / "results/reports"
    try:
        adoption = json.loads(
            (reports / "processed_checkpoint_adoption.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("cleanroom support-input inventory is unreadable") from exc
    if isinstance(adoption, dict) and adoption.get("schema_version") == ADOPTION_SCHEMA_VERSION:
        return
    if not isinstance(adoption, dict) or not isinstance(
        adoption.get("geo_transcriptomic_reconciliation"), list
    ):
        raise ValueError("cleanroom checkpoint reconciliation inventory is invalid")

    identities: dict[str, InputIdentity] = {}

    def register(identity: InputIdentity) -> None:
        previous = identities.get(identity.identifier)
        if previous is not None and previous != identity:
            raise ValueError(f"conflicting cleanroom support identities: {identity.identifier}")
        identities[identity.identifier] = identity

    for row in adoption["geo_transcriptomic_reconciliation"]:
        if not isinstance(row, dict) or not isinstance(row.get("blocks"), dict):
            raise ValueError("cleanroom checkpoint reconciliation row is invalid")
        for block in row["blocks"].values():
            if not isinstance(block, dict):
                raise ValueError("cleanroom checkpoint reconciliation block is invalid")
            register(
                _support_input_identity(
                    repository,
                    block.get("standalone_path"),
                    block.get("standalone_sha256"),
                    block.get("standalone_size"),
                    allowed_prefix=("data", "processed"),
                    role="checkpoint_scoring_output",
                )
            )
    if not identities:
        raise ValueError("cleanroom support-input inventory is empty")

    for identity in identities.values():
        _copy_authenticated_input(repository, worktree, identity, label="support-input")


def _decoded_stage_manifest(payload: bytes, path: Path) -> dict[str, object]:
    """Decode the minimum immutable contract of one rebuilt standard envelope."""

    def reject_constant(value: str) -> object:
        raise ValueError(f"unsupported JSON constant: {value}")

    try:
        document = json.loads(payload, parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"cleanroom stage manifest is invalid JSON: {path}") from exc
    required = {"schema_version", "stage_identifier", "producing_git_commit", "outputs"}
    stage_identifier = document.get("stage_identifier") if isinstance(document, dict) else None
    if (
        not isinstance(document, dict)
        or not required.issubset(document)
        or document.get("schema_version") != 1
        or not isinstance(stage_identifier, str)
        or re.fullmatch(r"(?:04|05|06|07)\.[A-Za-z0-9_.-]+", stage_identifier) is None
        or not isinstance(document.get("outputs"), list)
        or not path.name.startswith(f"stage_{stage_identifier[:2]}_")
    ):
        raise ValueError(f"cleanroom stage manifest has an invalid schema: {path}")
    return document


def _capture_rebuilt_stage_manifests(worktree: Path) -> dict[Path, bytes]:
    """Capture the standard Stage 04-07 envelopes that the full command plan rebuilds."""
    reports = worktree / "results/reports"
    if not reports.is_dir() or reports.is_symlink():
        raise ValueError(f"cleanroom report directory is unsafe or missing: {reports}")
    captured: dict[Path, bytes] = {}
    for path in sorted(reports.iterdir()):
        if _REBUILT_STAGE_REPORT_PATTERN.fullmatch(path.name) is None:
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"cleanroom stage manifest is unsafe or non-regular: {path}")
        payload = path.read_bytes()
        _decoded_stage_manifest(payload, path)
        captured[path] = payload
    return captured


def _sanitized_git_environment() -> dict[str, str]:
    """Disable repository redirection while preserving ordinary process state."""
    environment = {
        key: value for key, value in os.environ.items() if key not in _GIT_REDIRECT_ENVIRONMENT
    }
    environment["GIT_GRAFT_FILE"] = os.devnull
    environment["GIT_NO_REPLACE_OBJECTS"] = "1"
    return environment


def _cleanroom_head(worktree: Path) -> str:
    """Resolve exact detached HEAD without trusting Git redirect variables."""
    completed = subprocess.run(
        ("git", "rev-parse", "--verify", "HEAD^{commit}"),
        cwd=worktree,
        check=False,
        capture_output=True,
        env=_sanitized_git_environment(),
        text=True,
    )
    commit = completed.stdout.strip()
    if completed.returncode != 0 or _GIT_COMMIT_PATTERN.fullmatch(commit) is None:
        raise ValueError("cleanroom stage comparison could not resolve exact HEAD")
    return commit


def _input_drift_detail(accepted: object, regenerated: object) -> str:
    """Summarize manifest input drift by identifier without exposing input content."""

    def index(values: object) -> tuple[list[str], dict[str, object]] | None:
        if not isinstance(values, list):
            return None
        order: list[str] = []
        records: dict[str, object] = {}
        for value in values:
            identifier = value.get("identifier") if isinstance(value, dict) else None
            if not isinstance(identifier, str) or not identifier or identifier in records:
                return None
            order.append(identifier)
            records[identifier] = value
        return order, records

    accepted_index = index(accepted)
    regenerated_index = index(regenerated)
    if accepted_index is None or regenerated_index is None:
        return "input_drift=unstructured"
    accepted_order, accepted_records = accepted_index
    regenerated_order, regenerated_records = regenerated_index
    accepted_identifiers = accepted_records.keys()
    regenerated_identifiers = regenerated_records.keys()
    missing = sorted(accepted_identifiers - regenerated_identifiers)
    unexpected = sorted(regenerated_identifiers - accepted_identifiers)
    changed = sorted(
        identifier
        for identifier in accepted_identifiers & regenerated_identifiers
        if accepted_records[identifier] != regenerated_records[identifier]
    )
    order_only = (
        not missing and not unexpected and not changed and accepted_order != regenerated_order
    )
    return (
        f"input_drift=missing_from_rebuild={missing}, "
        f"unexpected_in_rebuild={unexpected}, changed={changed}, order_only={order_only}"
    )


def _current_consumed_by_stage(worktree: Path) -> dict[str, dict[str, object]]:
    """Derive rule parameter scopes independently of historical report contents."""
    analysis = load_analysis(worktree / "config/analysis")
    values = json.loads(analysis.canonical_json())
    result = {}
    for stage, sections in _DAG_CONSUMED_SECTIONS.items():
        consumed = {name: values[name] for name in (*sections, "run")}
        if stage in {"04.calculate_gaming_sweeps", "04.calculate_r2d_results"}:
            consumed["sweeps"] = {
                name: values["sweeps"][name] for name in ("log1p_doses", "age_blend_doses")
            }
        result[stage] = consumed
    return result


def _normalize_authenticated_configuration(
    accepted: dict[str, object],
    rebuilt: dict[str, object],
    *,
    current_consumed: Mapping[str, object],
    current_manifest: Mapping[str, object],
    worktree: Path,
) -> None:
    """Replace only identities authenticated by both stage snapshots."""
    validate_recorded_configuration(accepted, current_consumed=current_consumed)
    validate_recorded_configuration(rebuilt, current_consumed=current_consumed)
    snapshot = cast(dict[str, Any], rebuilt["configuration_snapshot"])
    if canonical_json(snapshot["manifest"]) != canonical_json(current_manifest):
        raise ValueError("rebuilt stage snapshot differs from the current configuration manifest")
    sources = cast(dict[str, dict[str, Any]], current_manifest["sources"])
    recorded = {
        **sources["analysis"]["files"],
        sources["datasets"]["identifier"]: sources["datasets"]["sha256"],
    }
    for identifier, digest in recorded.items():
        if sha256_file(worktree / identifier) != digest:
            raise ValueError("rebuilt stage configuration source differs from current bytes")
    rebuilt_inputs = cast(list[dict[str, Any]], rebuilt["inputs"])
    for identifier in _CONFIG_INPUTS:
        path = worktree / identifier
        matches = [item for item in rebuilt_inputs if item.get("identifier") == identifier]
        if (
            len(matches) != 1
            or matches[0].get("sha256") != sha256_file(path)
            or matches[0].get("size_bytes") != path.stat().st_size
        ):
            raise ValueError(
                f"rebuilt stage configuration input differs from current bytes: {identifier}"
            )
    accepted["configuration_snapshot"] = rebuilt["configuration_snapshot"]
    for field in ("canonical_config_sha256", "effective_config_sha256"):
        accepted[field] = rebuilt[field]
    accepted_inputs = accepted["inputs"]
    if not isinstance(accepted_inputs, list):
        raise ValueError("accepted stage inputs are invalid")
    accepted_inputs = cast(list[dict[str, Any]], accepted_inputs)
    current_inputs = {
        item["identifier"]: item
        for item in rebuilt_inputs
        if item.get("identifier") in _CONFIG_INPUTS
    }
    accepted["inputs"] = [
        current_inputs[item["identifier"]]
        if isinstance(item, dict) and item.get("identifier") in _CONFIG_INPUTS
        else item
        for item in accepted_inputs
    ]


def _verify_and_restore_stage_manifests(worktree: Path, accepted: Mapping[Path, bytes]) -> None:
    """Compare rebuilt envelopes after authenticating declared configuration scopes.

    A producing commit cannot equal the later commit that first records its manifest. This
    comparator proves that the accepted commit is an ancestor of the clean-room ``HEAD``, requires
    the rebuilt manifest to name that exact ``HEAD``, and compares every other scientific and input
    field exactly. Configuration-derived identities may change only when both snapshots prove the
    same current rule parameters. The accepted bytes are restored only after every comparison
    succeeds.
    """
    regenerated = _capture_rebuilt_stage_manifests(worktree)
    if set(regenerated) != set(accepted):
        missing = sorted(str(path) for path in set(accepted) - set(regenerated))
        unexpected = sorted(str(path) for path in set(regenerated) - set(accepted))
        raise ValueError(
            f"cleanroom stage manifest inventory drift; missing={missing}, unexpected={unexpected}"
        )
    current = _cleanroom_head(worktree)
    accepted_documents = {
        path: _decoded_stage_manifest(payload, path) for path, payload in accepted.items()
    }
    regenerated_documents = {
        path: _decoded_stage_manifest(payload, path) for path, payload in regenerated.items()
    }
    scopes: dict[str, dict[str, object]] | None = None
    current_manifest: Mapping[str, object] | None = None
    for path in sorted(accepted):
        accepted_document = accepted_documents[path]
        regenerated_document = regenerated_documents[path]
        stage = cast(str, accepted_document["stage_identifier"])
        if stage != regenerated_document["stage_identifier"]:
            raise ValueError(f"rebuilt stage identifier differs: {path}")
        accepted_snapshot = "configuration_snapshot" in accepted_document
        rebuilt_snapshot = "configuration_snapshot" in regenerated_document
        if stage in _REQUIRED_SNAPSHOT_STAGES and not accepted_snapshot:
            raise ValueError(f"DAG stage configuration snapshot is missing: {path}")
        if accepted_snapshot != rebuilt_snapshot:
            raise ValueError(f"stage configuration snapshot is missing from one envelope: {path}")
        if accepted_snapshot:
            if stage not in _DAG_CONSUMED_SECTIONS:
                raise ValueError(f"stage configuration snapshot has no declared rule scope: {path}")
            if scopes is None:
                scopes = _current_consumed_by_stage(worktree)
            if current_manifest is None:
                current_manifest = read_configuration_manifest(
                    worktree / "results/reports/configuration_manifest.json",
                    consumed=scopes[stage],
                )
            _normalize_authenticated_configuration(
                accepted_document,
                regenerated_document,
                current_consumed=scopes[stage],
                current_manifest=current_manifest,
                worktree=worktree,
            )
        recorded = accepted_document.get("producing_git_commit")
        rebuilt = regenerated_document.get("producing_git_commit")
        if not isinstance(recorded, str) or _GIT_COMMIT_PATTERN.fullmatch(recorded) is None:
            raise ValueError(f"accepted stage manifest has an invalid producing commit: {path}")
        ancestry = subprocess.run(
            ("git", "merge-base", "--is-ancestor", recorded, current),
            cwd=worktree,
            check=False,
            capture_output=True,
            env=_sanitized_git_environment(),
            text=True,
        )
        if ancestry.returncode != 0:
            raise ValueError(
                f"accepted stage manifest commit is unknown or not an ancestor: {path}"
            )
        if rebuilt != current:
            raise ValueError(f"rebuilt stage manifest does not name cleanroom HEAD: {path}")
        accepted_document["producing_git_commit"] = current

    manifest_paths = {path.relative_to(worktree).as_posix(): path for path in accepted_documents}
    validated: set[Path] = set()
    active: set[Path] = set()

    def validate(path: Path) -> None:
        if path in validated:
            return
        if path in active:
            raise ValueError(f"cleanroom stage manifest dependency cycle: {path}")
        active.add(path)
        accepted_document = accepted_documents[path]
        regenerated_document = regenerated_documents[path]
        accepted_outputs = accepted_document.get("outputs")
        if isinstance(accepted_outputs, list):
            normalized_outputs: list[object] = []
            for output in accepted_outputs:
                normalized = output
                if isinstance(output, dict):
                    destination = output.get("destination")
                    child = (
                        manifest_paths.get(destination) if isinstance(destination, str) else None
                    )
                    if child is not None:
                        validate(child)
                        accepted_child_payload = accepted[child]
                        if output.get("sha256") != sha256(
                            accepted_child_payload
                        ).hexdigest() or output.get("size_bytes") != len(accepted_child_payload):
                            raise ValueError(
                                "accepted nested stage manifest identity is stale: "
                                f"{path} -> {child}"
                            )
                        child_payload = regenerated[child]
                        normalized = {
                            **output,
                            "sha256": sha256(child_payload).hexdigest(),
                            "size_bytes": len(child_payload),
                        }
                normalized_outputs.append(normalized)
            accepted_document["outputs"] = normalized_outputs
        if accepted_document != regenerated_document:
            accepted_fields = accepted_document.keys()
            regenerated_fields = regenerated_document.keys()
            differing_fields = sorted(
                (accepted_fields ^ regenerated_fields)
                | {
                    key
                    for key in accepted_fields & regenerated_fields
                    if accepted_document[key] != regenerated_document[key]
                }
            )
            detail = ""
            if "inputs" in differing_fields:
                detail = "; " + _input_drift_detail(
                    accepted_document.get("inputs"), regenerated_document.get("inputs")
                )
            raise ValueError(
                "rebuilt stage manifest differs beyond producing commit; "
                f"differing_fields={differing_fields}{detail}: {path}"
            )
        active.remove(path)
        validated.add(path)

    for path in sorted(accepted):
        validate(path)
    for path, payload in accepted.items():
        path.write_bytes(payload)


def verify_full_in_disposable_worktree(
    root: Path,
    python: Path,
    *,
    runner: CommandRunner = subprocess.run,
) -> None:
    """Rebuild the complete light result path away from accepted current outputs.

    The detached worktree receives private copies of the exact adopted processed
    checkpoint and only the raw, external, and processed scoring files named by its
    authenticated provenance. It never links live data. All generated tables, source
    data, and figures are removed only inside the disposable tree; the caller's accepted
    result package remains byte-identical on every exit.
    """

    def rebuild_and_compare(repository: Path, worktree: Path, environment: dict[str, str]) -> None:
        _materialize_analysis_inputs(repository, worktree)
        _materialize_checkpoint_support_inputs(repository, worktree)
        accepted_stage_manifests = _capture_rebuilt_stage_manifests(worktree)
        for path in accepted_stage_manifests:
            path.unlink()

        commands = full_verification_commands(python)
        _checked_run(commands[0], cwd=worktree, env=environment, runner=runner)
        clean_generated(CleanupScope.FIGURES, worktree)
        table_suffixes = _DISPOSABLE_TABLE_SUFFIXES
        _clear_disposable_tables(worktree)
        _clear_disposable_output_tree(
            worktree,
            Path("results/figure_data"),
            table_suffixes,
            preserved_names=frozenset({"README.md"}),
        )
        intermediates = worktree / "results/interim/figure_sources"
        if intermediates.exists() or intermediates.is_symlink():
            _clear_disposable_output_tree(
                worktree, Path("results/interim/figure_sources"), table_suffixes
            )
        build_environment = cleanroom_build_environment(environment, worktree)
        for command in commands[1:-1]:
            _checked_run(
                command,
                cwd=worktree,
                env=build_environment if command == ("make", "all") else environment,
                runner=runner,
            )
        _verify_and_restore_stage_manifests(worktree, accepted_stage_manifests)
        _checked_run(commands[-1], cwd=worktree, env=environment, runner=runner)

    _run_in_disposable_worktree(
        root, python, prefix="hrgaming-verify-full-", runner=runner, body=rebuild_and_compare
    )
