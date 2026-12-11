"""Central method and mechanism metadata for publication figures."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from matplotlib.colors import is_color_like, to_hex

from hrgaming.figures.common.part_contract import (
    FigureIdentifierMapping,
    FigurePartSpec,
    load_figure_identifier_mapping,
)
from hrgaming.figures.main_figure_1.mechanisms import (
    MechanismRenderer,
    render_age_blend_combined,
    render_age_blend_equation,
    render_monotone_combined,
    render_monotone_equation,
)


@dataclass(frozen=True)
class MethodSpec:
    """Display and dose metadata for a registered gaming method."""

    key: str
    family: str
    label: str
    short_label: str
    dose_method: str
    main_eligible: bool
    color: str = "#777777"


@dataclass(frozen=True)
class MechanismFamily:
    """A scientifically distinct gaming mechanism shown as one figure card."""

    key: str
    title: str
    priority: int
    member_methods: tuple[str, ...]
    equation_renderer: MechanismRenderer
    schematic_renderer: MechanismRenderer
    equation_part_key: str
    schematic_part_key: str
    equation_sources: tuple[str, ...]
    schematic_sources: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the equation and schematic asset keys and their source lists."""
        part_keys = (self.equation_part_key, self.schematic_part_key)
        if any(
            not isinstance(part_key, str) or re.fullmatch(r"[a-z0-9_]+", part_key) is None
            for part_key in part_keys
        ):
            raise ValueError("mechanism part keys must be safe lowercase asset keys")
        if len(set(part_keys)) != 2:
            raise ValueError("mechanism equation and schematic part keys must be distinct")
        for sources in (self.equation_sources, self.schematic_sources):
            if (
                not isinstance(sources, tuple)
                or any(not isinstance(source, str) or not source.strip() for source in sources)
                or len(set(sources)) != len(sources)
            ):
                raise ValueError("mechanism part sources must be unique nonblank tuples")

    def clone(self, **changes: object) -> MechanismFamily:
        """Return a copy with the supplied fields replaced."""
        return replace(self, **changes)


FAMILIES = MappingProxyType(
    {
        "value_reparameterization": MechanismFamily(
            key="value_reparameterization",
            title="Monotone hack",
            priority=1,
            member_methods=("monotone",),
            equation_renderer=render_monotone_equation,
            schematic_renderer=render_monotone_combined,
            equation_part_key="mf1_monotone_formula",
            schematic_part_key="mf1_monotone_schematic",
            equation_sources=(),
            schematic_sources=(),
        ),
        "age_blend": MechanismFamily(
            key="age_blend",
            title="Age-blend hack",
            priority=2,
            member_methods=("age_blend",),
            equation_renderer=render_age_blend_equation,
            schematic_renderer=render_age_blend_combined,
            equation_part_key="mf1_age_blend_formula",
            schematic_part_key="mf1_age_blend_schematic",
            equation_sources=(),
            schematic_sources=(),
        ),
    }
)

METHODS = MappingProxyType(
    {
        "monotone": MethodSpec(
            key="monotone",
            family="value_reparameterization",
            label="Monotone",
            short_label="Monotone",
            dose_method="log1p",
            main_eligible=True,
            color="#0072B2",
        ),
        "age_blend": MethodSpec(
            key="age_blend",
            family="age_blend",
            label="Age blend",
            short_label="Age blend",
            dose_method="age_blend",
            main_eligible=True,
            color="#D55E00",
        ),
    }
)

_SCOPE_INDEPENDENT_ASSETS = 63
"""Number of assets fixed by the figure design, by figure.

MF1 10, MF2 7, ED1 1, ED2 16, ED3 10, ED4 8, ED5 5, ED6 2 and ED8 4.
"""
_NONQUANTITATIVE_ASSETS = 6
"""Number of schematic and recommendation assets with no figure-data CSV (MF1 5, MF2 1)."""
_PUBLICATION_FORMAT_COUNT = 4
"""Number of export formats per asset (png, svg, pdf and tiff)."""


def expected_publication_assets() -> int:
    """Return the semantic atomic assets the publication registry must hold.

    Beyond the scope-independent assets, Extended Data Figure 7 has one interval
    panel per declared cohort and Extended Data Figure 9 one martingale panel per
    analysis frame, so the declared cohort order and ``config/analysis/scope.yaml``
    (read through :func:`hrgaming.analysis_frames.declared_scope`) set the total.
    """
    from hrgaming.analysis_frames import declared_dataset_order, declared_scope

    return (
        _SCOPE_INDEPENDENT_ASSETS + len(declared_dataset_order()) + declared_scope().expected_frames
    )


def expected_publication_formats() -> int:
    """Return the exported figure files: every asset in png, svg, pdf, and tiff."""
    return _PUBLICATION_FORMAT_COUNT * expected_publication_assets()


def expected_figure_data_files() -> int:
    """Return the unique atomic figure-data CSV files the identifier mapping declares."""
    return expected_publication_assets() - _NONQUANTITATIVE_ASSETS


def publication_part_registry() -> Mapping[str, FigurePartSpec]:
    """Return the exhaustive semantic registry for the eleven atomic figure groups.

    The imports are local because the panel modules import the method registry above,
    so module-level imports here would create a cycle. The returned mapping is ordered by
    manuscript group and then each group's declaration order.
    """
    from hrgaming.figures.extended_data_figure_1.panels import EXTENDED_DATA_1_PART_SPECS
    from hrgaming.figures.extended_data_figure_2.panels import EXTENDED_DATA_2_PART_SPECS
    from hrgaming.figures.extended_data_figure_3.panels import EXTENDED_DATA_3_PART_SPECS
    from hrgaming.figures.extended_data_figure_4.panels import EXTENDED_DATA_4_PART_SPECS
    from hrgaming.figures.extended_data_figure_5.panels import EXTENDED_DATA_5_PART_SPECS
    from hrgaming.figures.extended_data_figure_6.panels import EXTENDED_DATA_6_PART_SPECS
    from hrgaming.figures.extended_data_figure_7.panels import EXTENDED_DATA_7_PART_SPECS
    from hrgaming.figures.extended_data_figure_8.panels import EXTENDED_DATA_8_PART_SPECS
    from hrgaming.figures.extended_data_figure_9.panels import extended_data_9_part_specs
    from hrgaming.figures.main_figure_1.panels import MAIN_FIGURE_1_PART_SPECS
    from hrgaming.figures.main_figure_2.panels import MAIN_FIGURE_2_PART_SPECS

    groups = (
        MAIN_FIGURE_1_PART_SPECS,
        MAIN_FIGURE_2_PART_SPECS,
        EXTENDED_DATA_1_PART_SPECS,
        EXTENDED_DATA_2_PART_SPECS,
        EXTENDED_DATA_3_PART_SPECS,
        EXTENDED_DATA_4_PART_SPECS,
        EXTENDED_DATA_5_PART_SPECS,
        EXTENDED_DATA_6_PART_SPECS,
        EXTENDED_DATA_7_PART_SPECS,
        EXTENDED_DATA_8_PART_SPECS,
        extended_data_9_part_specs(),
    )
    registry: dict[str, FigurePartSpec] = {}
    for specs in groups:
        for key, spec in specs.items():
            if re.fullmatch(r"[a-z0-9_]+", key) is None or key != spec.key:
                raise RuntimeError("figure asset keys must be safe matching semantic names")
            if key in registry:
                raise RuntimeError(f"duplicate atomic figure asset key: {key!r}")
            registry[key] = spec
    expected = expected_publication_assets()
    if len(registry) != expected:
        raise RuntimeError(
            f"publication registry must contain {expected} assets, found {len(registry)}"
        )
    return MappingProxyType(registry)


def publication_identifier_mapping() -> FigureIdentifierMapping:
    """Return the figure identifier mapping, checked against the part registry."""
    return load_figure_identifier_mapping()


def main_eligible_methods(
    methods: Mapping[str, MethodSpec] = METHODS,
) -> Mapping[str, MethodSpec]:
    """Return the methods eligible for main figures, in insertion order, after validation."""
    if not isinstance(methods, Mapping) or not methods:
        raise ValueError("methods must be a nonempty method mapping")
    eligible: dict[str, MethodSpec] = {}
    for key, method in methods.items():
        if not isinstance(key, str) or not isinstance(method, MethodSpec) or method.key != key:
            raise ValueError("methods must map keys to matching MethodSpec values")
        if method.main_eligible:
            eligible[key] = method
    if not eligible:
        raise ValueError("methods must contain at least one main-eligible method")
    colors = [method.color for method in eligible.values()]
    if any(not isinstance(color, str) or not is_color_like(color) for color in colors):
        raise ValueError("main-eligible methods must declare valid colours")
    if len({to_hex(color).lower() for color in colors}) != len(colors):
        raise ValueError("main-eligible methods must declare distinct colours")
    return MappingProxyType(eligible)


def _validate_current_registry() -> None:
    """Raise at import if families lack a renderer, share a key or do not partition the methods."""
    declared: list[str] = []
    part_keys: list[str] = []
    for family in FAMILIES.values():
        if not family.member_methods:
            raise RuntimeError(f"mechanism family {family.key!r} has no declared member methods")
        if not callable(family.equation_renderer) or not callable(family.schematic_renderer):
            raise RuntimeError(f"mechanism family {family.key!r} must declare two renderers")
        part_keys.extend((family.equation_part_key, family.schematic_part_key))
        for method_key in family.member_methods:
            method = METHODS.get(method_key)
            if method is None or method.family != family.key:
                raise RuntimeError(
                    f"mechanism family {family.key!r} declares inconsistent method {method_key!r}"
                )
            declared.append(method_key)
    if len(declared) != len(set(declared)) or set(declared) != set(METHODS):
        raise RuntimeError("mechanism family members must partition the current method registry")
    if len(part_keys) != len(set(part_keys)):
        raise RuntimeError("mechanism family atomic asset keys must be globally unique")


_validate_current_registry()


def mechanism_cards(
    methods: Iterable[MethodSpec],
    families: Mapping[str, MechanismFamily] | None = None,
    *,
    limit: int | None = 3,
) -> list[MechanismFamily]:
    """Return distinct method families in display-priority order.

    Args:
        methods: Methods whose scientific mechanisms should be represented.
        families: Family catalogue to use in place of :data:`FAMILIES`.
        limit: Maximum number returned, or ``None`` to return every distinct family.

    Returns:
        Ordered mechanism-family specifications.
    """
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer or None")
    method_values = list(methods)
    methods_by_key = {method.key: method for method in method_values}
    if len(methods_by_key) != len(method_values):
        raise ValueError("methods must have unique keys")
    catalog = FAMILIES if families is None else families
    selected: dict[str, MechanismFamily] = {}
    for method in method_values:
        try:
            family = catalog[method.family]
        except KeyError as error:
            raise ValueError(
                f"method {method.key!r} references unknown family {method.family!r}"
            ) from error
        if not callable(family.equation_renderer) or not callable(family.schematic_renderer):
            raise ValueError(f"mechanism family {family.key!r} must declare two renderers")
        selected.setdefault(method.family, family)
    for family in selected.values():
        for member_key in family.member_methods:
            member = methods_by_key.get(member_key)
            if member is None or member.family != family.key:
                raise ValueError(
                    f"mechanism family {family.key!r} has inconsistent declared member "
                    f"{member_key!r}"
                )
    ordered = sorted(selected.values(), key=lambda family: (family.priority, family.key))
    return ordered if limit is None else ordered[:limit]
