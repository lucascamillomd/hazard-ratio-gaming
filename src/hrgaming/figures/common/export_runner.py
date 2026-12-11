"""Build, stage and publish the figures that the export registries declare."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_FORMATS = ("svg", "pdf", "tiff", "png")


@dataclass(frozen=True)
class ExportGroup:
    """Pair an ordered part-specification mapping with its figure builder."""

    specs: Mapping[str, Any]
    builder: Callable[..., Any]


def _declared_paths(groups: tuple[ExportGroup, ...], root: Path) -> set[Path]:
    """Return the four delivery paths of every grouped part specification."""
    return {
        root / spec.group / format_name / f"{spec.key}.{format_name}"
        for group in groups
        for spec in group.specs.values()
        for format_name in _FORMATS
    }


def _managed_files(groups: tuple[ExportGroup, ...], root: Path) -> set[Path]:
    """Return files beneath only the output groups managed by the registry."""
    managed_groups = {spec.group for group in groups for spec in group.specs.values()}
    return {
        path
        for managed_group in managed_groups
        for path in (root / managed_group).rglob("*")
        if path.is_file()
    }


def preflight_managed_inventory(groups: tuple[ExportGroup, ...], root: Path) -> set[Path]:
    """Return declared outputs after rejecting undeclared files in managed groups."""
    root = Path(root)
    expected_paths = _declared_paths(groups, root)
    undeclared = _managed_files(groups, root) - expected_paths
    if undeclared:
        relative_paths = sorted(path.relative_to(root).as_posix() for path in undeclared)
        raise ValueError(f"undeclared managed figure files: {relative_paths!r}")
    return expected_paths


def export_groups(
    groups: tuple[ExportGroup, ...],
    *,
    frames: Mapping[str, Any],
    root: Any,
    transaction: Any,
    declared_inputs: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]],
    exporter: Callable[..., Any],
    closer: Callable[[Any], None],
    commit: bool = True,
) -> dict[str, Any]:
    """Build and stage declared figures, committing only after all succeed."""
    outputs: dict[str, Any] = {}
    try:
        for group in groups:
            for key, spec in group.specs.items():
                fig = group.builder(key, **declared_inputs(spec.sources, frames))
                try:
                    outputs[key] = exporter(
                        fig,
                        spec,
                        root=root,
                        transaction=transaction,
                    )
                finally:
                    closer(fig)
        if commit:
            transaction.commit()
    except BaseException:
        transaction.rollback()
        raise
    return outputs


def export_atomic_package(
    groups: tuple[ExportGroup, ...],
    *,
    analysis: Any,
    figure_data_dir: Path,
    root: Path,
    expected_paths: set[Path],
    package_name: str,
    transaction_factory: Callable[[], Any],
    exporter: Callable[..., Any],
    closer: Callable[[Any], None],
    publisher: Callable[[Mapping[Path, bytes]], object] | None = None,
    verify_published: bool = True,
) -> dict[str, Any]:
    """Export every group, with each renderer reading only its own atomic CSV."""
    from hrgaming.figures.atomic_data import (
        load_atomic_part_inputs,
        validate_shared_atomic_scales,
    )

    root = Path(root)
    figure_data_dir = Path(figure_data_dir)
    specs = {key: spec for group in groups for key, spec in group.specs.items()}
    validate_shared_atomic_scales(specs, figure_data_dir, analysis=analysis)

    def declared_inputs(sources: tuple[str, ...], _available: Mapping[str, Any]) -> dict[str, Any]:
        if not sources:
            return {"atomic": True}
        if len(sources) != 1:
            raise ValueError(f"{package_name} requires one source per quantitative asset")
        reference = Path(sources[0])
        if len(reference.parts) != 2 or reference.suffix != ".csv":
            raise ValueError(f"invalid atomic source reference: {sources[0]!r}")
        path = figure_data_dir / reference
        inputs = load_atomic_part_inputs(reference.stem, path, analysis=analysis)
        if "illustration" in inputs:
            inputs["illustration_source"] = inputs.pop("illustration")
        return {**inputs, "atomic": True}

    transaction = transaction_factory()
    try:
        outputs = export_groups(
            groups,
            frames={},
            root=root,
            transaction=transaction,
            declared_inputs=declared_inputs,
            exporter=exporter,
            closer=closer,
            commit=publisher is None,
        )
        if publisher is not None:
            payloads = transaction.payloads()
            if set(payloads) != expected_paths:
                raise RuntimeError(f"staged {package_name} export inventory drift")
            publisher(payloads)
            transaction.rollback()
    except BaseException:
        transaction.rollback()
        raise
    if verify_published and _managed_files(groups, root) != expected_paths:
        raise RuntimeError(f"managed {package_name} export did not produce the exact inventory")
    return outputs
