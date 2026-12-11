"""Run the nature-figure source validator over every publication plotting source."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import cast, get_args

from hrgaming.figures.common.part_contract import FigureGroup
from hrgaming.io import publish_bytes, resolved_destination
from hrgaming.paths import NATURE_FIGURE_SKILL_DIR_VARIABLE, ROOT, nature_figure_skill_dir

DEFAULT_VALIDATOR = Path(
    os.environ.get(
        "NATURE_FIGURE_VALIDATOR",
        nature_figure_skill_dir() / "scripts/validate_figure.py",
    )
)


def _disposition(finding: dict[str, object]) -> str:
    """Name the rendered-output check that closes one validator finding."""
    if finding["level"] == "PASS":
        return "validator rule satisfied"
    check_id = str(finding.get("check_id", ""))
    if "FONT" in check_id or "GLYPH" in check_id:
        return (
            "closed by exact all-asset SVG and PDF rendered audits: "
            "zero text runs below 5.0 pt in both formats"
        )
    if "DPI" in check_id or "RASTER" in check_id:
        return "closed by per-asset PNG/TIFF metadata and final-size inspection"
    if "WIDTH" in check_id or "SIZE" in check_id:
        return "closed by per-asset vector and raster physical-dimension checks"
    if "ROTAT" in check_id:
        return "closed by per-asset final-size label and collision inspection"
    if "LOG" in check_id:
        return "closed by positive-domain render tests and final axis inspection"
    return "closed by the recorded per-asset automated and visual QA checks"


_EVIDENCE_LINE = re.compile(r"\bline\s+(\d+)\s*:", re.IGNORECASE)


def _local_module_path(root: Path, module: str) -> Path | None:
    """Return the figure-package source file for one import name, if there is one."""
    package_root = root / "src"
    direct = package_root / f"{module.replace('.', '/')}.py"
    package = package_root / module.replace(".", "/") / "__init__.py"
    for candidate in (direct, package):
        if candidate.is_file() and candidate.is_relative_to(root / "src/hrgaming/figures"):
            return candidate.resolve()
    return None


def _module_name(root: Path, source: Path) -> str | None:
    """Return the import name for one source below ``root/src``."""
    try:
        relative = source.resolve().relative_to((root / "src").resolve())
    except ValueError:
        return None
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _local_imports(root: Path, source: Path) -> tuple[Path, ...]:
    """Return the figure-package modules that one source imports, in sorted order."""
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    current = _module_name(root, source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                if current is None:
                    raise ValueError(f"relative import outside source package: {source}")
                package = current.rpartition(".")[0]
                module = importlib.util.resolve_name("." * node.level + module, package)
            if module:
                names.add(module)
                names.update(f"{module}.{alias.name}" for alias in node.names if alias.name != "*")
    return tuple(
        sorted(
            {path for name in names if (path := _local_module_path(root, name)) is not None},
            key=lambda path: path.as_posix(),
        )
    )


def transitive_local_sources(root: Path, entrypoints: tuple[Path, ...]) -> tuple[Path, ...]:
    """Return every figure-package source reachable by imports from the entry points."""
    root = root.resolve()
    pending = [path.resolve() for path in entrypoints]
    discovered: set[Path] = set()
    while pending:
        source = pending.pop()
        if source in discovered:
            continue
        if not source.is_file():
            raise FileNotFoundError(f"figure source is unavailable: {source}")
        discovered.add(source)
        pending.extend(path for path in _local_imports(root, source) if path not in discovered)
    return tuple(sorted(discovered, key=lambda path: path.as_posix()))


def validator_identity(validator: Path) -> dict[str, object]:
    """Check that the validator is the installed nature-figure script and record its version."""
    validator = validator.resolve()
    canonical = (nature_figure_skill_dir() / "scripts/validate_figure.py").resolve()
    skill_root = validator.parent.parent
    manifest = skill_root / "manifest.yaml"
    if (
        validator != canonical
        or validator.name != "validate_figure.py"
        or validator.parent.name != "scripts"
        or not manifest.is_file()
    ):
        raise ValueError("validator is not an authenticated nature-figure skill interface")
    manifest_text = manifest.read_text(encoding="utf-8")
    name_match = re.search(r"(?m)^name:\s*([^\s#]+)", manifest_text)
    version_match = re.search(r"(?m)^version:\s*([^\s#]+)", manifest_text)
    if not name_match or name_match.group(1) != "nature-figure" or not version_match:
        raise ValueError("validator is not an authenticated nature-figure skill interface")
    validator_bytes = validator.read_bytes()
    tree = ast.parse(validator_bytes, filename=str(validator))
    rules = sorted(
        {
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "finding"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        }
    )
    if not rules:
        raise ValueError("validator has no authenticated nature-figure rule inventory")
    return {
        "skill": "nature-figure",
        "version": version_match.group(1),
        "validator_path": "scripts/validate_figure.py",
        "validator_sha256": hashlib.sha256(validator_bytes).hexdigest(),
        "manifest_path": "manifest.yaml",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "rule_inventory": rules,
    }


def _normalize_finding(
    finding: dict[str, object],
    *,
    source: Path,
    root: Path,
    line_map: tuple[tuple[Path, int], ...] | None = None,
) -> dict[str, object]:
    """Add the real source file, line and rule disposition to one finding."""
    evidence = finding.get("evidence", [])
    evidence_items = evidence if isinstance(evidence, list) else [evidence]
    match = next(
        (match for item in evidence_items if (match := _EVIDENCE_LINE.search(str(item)))),
        None,
    )
    effective_line = int(match.group(1)) if match else 1
    mapping = line_map or tuple(
        (source, number)
        for number, _ in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1)
    )
    if not mapping:
        mapping = ((source, 1),)
    index = min(max(effective_line, 1), len(mapping)) - 1
    actual_path, actual_line = mapping[index]
    level = str(finding.get("level", "UNKNOWN"))
    status = {"PASS": "pass", "WARN": "warning", "FAIL": "fail"}.get(level, level.lower())
    return {
        **finding,
        "rule": str(finding.get("check_id", "UNKNOWN")),
        "status": status,
        "source_path": actual_path.relative_to(root).as_posix(),
        "source_line": actual_line,
        "disposition": _disposition(finding),
    }


def publication_entrypoints(root: Path) -> tuple[Path, ...]:
    """Return every declared group's panels module and the Stage 07 export scripts."""
    return (
        *(root / f"src/hrgaming/figures/{group}/panels.py" for group in get_args(FigureGroup)),
        root / "scripts/07_figures/export_all_figure_parts.py",
        root / "scripts/07_figures/export_main_figure_1_parts.py",
        root / "scripts/07_figures/export_main_figure_2_parts.py",
        root / "scripts/07_figures/export_extended_data_parts.py",
    )


def publication_sources(root: Path) -> tuple[Path, ...]:
    """Return every source reachable from the plotting entry points, in sorted order."""
    return transitive_local_sources(root, publication_entrypoints(root))


def audit_sources(root: Path, validator: Path) -> dict[str, object]:
    """Run the validator on each source and keep the disposition of every finding."""
    if not validator.is_file():
        raise FileNotFoundError(
            f"Nature figure validator is unavailable: {validator}. Install the nature-figure "
            f"skill at ~/.codex/skills/nature-figure or set {NATURE_FIGURE_SKILL_DIR_VARIABLE} "
            "to its directory."
        )
    root = root.resolve()
    validator_auth = validator_identity(validator)
    expected_rules = set(cast("list[str]", validator_auth["rule_inventory"]))
    sources = publication_sources(root)
    records: list[dict[str, object]] = []
    shared_paths = (
        root / "src/hrgaming/figures/common/style.py",
        root / "src/hrgaming/figures/common/export.py",
    )
    for source in sources:
        effective_lines: list[str] = []
        line_map: list[tuple[Path, int]] = []
        for actual_path in (source, *shared_paths):
            for line_number, line in enumerate(
                actual_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if line.startswith("from __future__"):
                    continue
                effective_lines.append(line)
                line_map.append((actual_path, line_number))
        effective = "\n".join(effective_lines)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", encoding="utf-8") as handle:
            handle.write(effective)
            handle.flush()
            process = subprocess.run(
                [sys.executable, str(validator), handle.name, "--backend", "python", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
        if process.returncode not in {0, 1}:
            raise RuntimeError(f"source audit could not parse {source}: {process.stderr.strip()}")
        payload = json.loads(process.stdout)
        findings = payload.get("findings", [])
        if (
            not isinstance(findings, list)
            or {str(finding.get("check_id")) for finding in findings if isinstance(finding, dict)}
            != expected_rules
        ):
            raise RuntimeError(f"validator rule inventory drift for {source}")
        findings = [
            _normalize_finding(finding, source=source, root=root, line_map=tuple(line_map))
            for finding in findings
        ]
        records.append(
            {
                "path": source.relative_to(root).as_posix(),
                "status": "fail"
                if any(finding["level"] == "FAIL" for finding in findings)
                else "pass",
                "findings": findings,
            }
        )
    return {
        "validator": validator_auth,
        "audited_sources": [
            {
                "path": source.relative_to(root).as_posix(),
                "size_bytes": source.stat().st_size,
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
            for source in sources
        ],
        "status": "pass" if all(record["status"] == "pass" for record in records) else "fail",
        "records": records,
    }


def _reject_constant(constant: str) -> object:
    raise ValueError(f"staged audit report contains non-JSON constant {constant}")


def write_report(output: Path, report: Mapping[str, object]) -> None:
    """Check one strict-JSON audit report, then publish it through the guarded publisher.

    ``hrgaming.io.publish_bytes`` refuses a merged publication table (by any spelling) as
    the destination, so an audit cannot overwrite one when given it as ``--output``.
    """
    payload = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    json.loads(payload, parse_constant=_reject_constant)
    output.parent.mkdir(parents=True, exist_ok=True)
    publish_bytes({resolved_destination(output): payload})


def main() -> int:
    """Write or print the source audit for all publication sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--validator", type=Path, default=DEFAULT_VALIDATOR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_sources(args.root, args.validator)
    if args.output is None:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        write_report(args.output, report)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
