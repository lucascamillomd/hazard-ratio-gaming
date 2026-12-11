"""Offline, editable vector rendering of the vendored MIT Tabler icons."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path as FilePath
from xml.etree import ElementTree as ET

from fontTools.pens.basePen import BasePen
from fontTools.svgLib.path import SVGPath
from matplotlib.axes import Axes
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, Transform

ICON_ROOT = FilePath(__file__).resolve().parents[1] / "assets" / "icons" / "tabler"


class _PathPen(BasePen):
    """Convert SVG path commands to native Matplotlib vector segments."""

    def __init__(self):
        super().__init__(None)
        self.vertices = []
        self.codes = []

    def _moveTo(self, pt):
        self.vertices.append(pt)
        self.codes.append(Path.MOVETO)

    def _lineTo(self, pt):
        self.vertices.append(pt)
        self.codes.append(Path.LINETO)

    def _curveToOne(self, pt1, pt2, pt3):
        self.vertices.extend((pt1, pt2, pt3))
        self.codes.extend((Path.CURVE4,) * 3)

    def _qCurveToOne(self, pt1, pt2):
        self.vertices.extend((pt1, pt2))
        self.codes.extend((Path.CURVE3,) * 2)

    def _closePath(self):
        self.vertices.append((0, 0))
        self.codes.append(Path.CLOSEPOLY)

    def _endPath(self):
        pass


@lru_cache(maxsize=8)
def icon_path(name: str) -> Path:
    """Read one local 24-unit outline icon without network access or raster conversion."""
    if name not in {
        "clipboard-list",
        "stethoscope",
        "calculator",
        "chart-line",
        "alert-triangle",
        "user",
        "clock",
        "calendar",
    }:
        raise ValueError(f"unknown vendored icon: {name}")
    root = ET.parse(ICON_ROOT / f"{name}.svg").getroot()
    for element in list(root):
        if element.get("stroke") == "none":
            root.remove(element)
    pen = _PathPen()
    SVGPath.fromstring(ET.tostring(root)).draw(pen)
    return Path(pen.vertices, pen.codes, readonly=True)


def draw_icon(
    ax: Axes,
    name: str,
    bounds: tuple[float, float, float, float],
    *,
    color: str = "#293F50",
    linewidth: float = 0.65,
    transform: Transform | None = None,
    flip_y: bool = False,
) -> PathPatch:
    """Place an outline icon in data or supplied coordinates as an editable vector path."""
    x, y, width, height = bounds
    placement = Affine2D().scale(width / 24, (-height if flip_y else height) / 24)
    placement.translate(x, y + (height if flip_y else 0))
    patch = PathPatch(
        icon_path(name),
        transform=placement + (ax.transData if transform is None else transform),
        facecolor="none",
        edgecolor=color,
        linewidth=linewidth,
        capstyle="round",
        joinstyle="round",
        zorder=4,
        gid=f"icon:tabler:{name}",
    )
    ax.add_patch(patch)
    return patch


def icon_asset_paths(root: FilePath) -> tuple[FilePath, ...]:
    """Return the local SVG, licence and manifest files that export and QA record as inputs."""
    return tuple(
        sorted(p for p in (root / "src/hrgaming/figures/assets/icons").rglob("*") if p.is_file())
    )
