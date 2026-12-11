"""Publication export bundle for Matplotlib figures."""

from __future__ import annotations

import base64
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl

from hrgaming import paths
from hrgaming.figures.common.rendered_qa import audit_pdf_bytes, audit_svg_bytes
from hrgaming.figures.common.style import FONT_FAMILY, FONT_STACK, MATHTEXT_RC, SCRIPT_GLYPH_PT
from hrgaming.paths import require_not_merge_owned

if TYPE_CHECKING:
    from matplotlib.figure import Figure


# The suffixes are written out because the figure source check finds each export by its
# literal file suffix in this file. Building them from the format name would hide them.
_FORMAT_SUFFIXES = {"svg": ".svg", "pdf": ".pdf", "tiff": ".tiff", "png": ".png"}
_FORMATS = tuple(_FORMAT_SUFFIXES)

# The resolutions at which the raster deliverables are rendered. Geometry tests import
# these names to measure a figure at the DPI it ships at. Text is hinted to the device
# pixel grid, so the width of a label, and with it whether two labels collide, depends
# on the DPI. A measurement at screen DPI says nothing about the delivered file.
TIFF_DELIVERY_DPI = 600
PNG_DELIVERY_DPI = 300


@dataclass(frozen=True)
class _StagedFile:
    """One same-filesystem staged file awaiting atomic promotion."""

    format_name: str
    staged: Path
    final: Path


def _atomic_replace(source: Path, destination: Path) -> None:
    """Atomically replace one path, refusing any spelling of a merged publication table."""
    require_not_merge_owned(destination)
    os.replace(source, destination)


def _temporary_path(directory: Path, *, prefix: str, suffix: str) -> Path:
    """Reserve and return a unique path on the destination filesystem."""
    descriptor, raw_path = tempfile.mkstemp(dir=directory, prefix=prefix, suffix=suffix)
    os.close(descriptor)
    return Path(raw_path)


def _validate_staged_file(path: Path, format_name: str) -> None:
    """Reject empty, missing, or clearly malformed staged delivery files."""
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"staged {format_name} export is missing or empty")
    with path.open("rb") as handle:
        prefix = handle.read(1024)
    valid = {
        "svg": b"<svg" in prefix,
        "pdf": prefix.startswith(b"%PDF"),
        "tiff": prefix.startswith((b"II*\x00", b"MM\x00*")),
        "png": prefix.startswith(b"\x89PNG\r\n\x1a\n"),
    }[format_name]
    if not valid:
        raise RuntimeError(f"staged {format_name} export has an invalid file signature")


def _normalize_svg(path: Path) -> None:
    """Rewrite one editable SVG in place so its text sizes, spacing and fonts are explicit.

    The function drops the external DTD, writes each text size as a ``font-size``
    attribute, preserves layout spaces, embeds the code font when it is used, and strips
    line-end whitespace.
    """
    # Matplotlib's SVG tree is self-contained and does not use its external DTD.
    # Dropping the declaration lets strict XML parsers that refuse external DTDs read the file.
    text = re.sub(
        r'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN"\s+'
        r'"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">\s*',
        "",
        path.read_text(encoding="utf-8"),
    )

    # Matplotlib's viewBox is in points. A numeric font-size presentation attribute gives
    # the size in those user units, without the CSS conversion from px to physical units.
    def font_size_attribute(match: re.Match[str]) -> str:
        tag = match.group()
        size = re.search(r"font-size: ([0-9.]+)px;?\s*", tag)
        if size is None:
            return tag
        tag = tag[: size.start()] + tag[size.end() :]
        return tag.replace(match[1], match[1] + f' font-size="{size[1]}"', 1)

    text = re.sub(r"<(text|tspan)\b[^>]*>", font_size_attribute, text)

    # SVG collapses leading, trailing and repeated spaces in text content unless the
    # element preserves them. Matplotlib writes each code-cell token, and a few labels,
    # with spaces that carry the layout ("for t in taus", indented continuation lines).
    def preserve_spaces(match: re.Match[str]) -> str:
        opening, tag, content = match[1], match[2], match[3]
        if (content == content.strip(" ") and "  " not in content) or "xml:space=" in opening:
            return match[0]
        return f'{opening[:-1]} xml:space="preserve">{content}</{tag}>'

    text = re.sub(r"(<(text|tspan)\b[^>]*>)([^<]*)</\2>", preserve_spaces, text)
    if "DejaVu Sans Mono" in text and "data:font/ttf;base64," not in text:
        from matplotlib.font_manager import FontProperties, findfont

        from hrgaming.figures.common.code_cell import CODE_FONT

        encoded = base64.b64encode(
            Path(findfont(FontProperties(family=CODE_FONT))).read_bytes()
        ).decode("ascii")
        font_face = (
            '<style type="text/css">@font-face {font-family: "DejaVu Sans Mono"; '
            f'src: url("data:font/ttf;base64,{encoded}") format("truetype");}}</style>'
        )
        text = text.replace("<defs>", "<defs>" + font_face, 1)
    normalized = "\n".join(line.rstrip() for line in text.splitlines())
    path.write_text(f"{normalized}\n", encoding="utf-8")


def _validate_vector_glyph_floor(
    path: Path, format_name: str, minimum_pt: float = SCRIPT_GLYPH_PT
) -> None:
    """Reject below-floor editable vector text without mutating rendered bytes."""
    data = path.read_bytes()
    audit = (
        audit_svg_bytes(data, minimum_pt=minimum_pt)
        if format_name == "svg"
        else audit_pdf_bytes(data, minimum_pt=minimum_pt)
    )
    if not audit.auditable or audit.warnings or audit.below_minimum_count:
        raise RuntimeError(
            f"staged {format_name.upper()} failed the rendered {minimum_pt:g}-point text audit"
        )


class FigureExportTransaction:
    """Stage one or more figure bundles and promote them as one transaction."""

    def __init__(self) -> None:
        """Create an empty active export transaction."""
        self._entries: list[_StagedFile] = []
        self._final_paths: set[Path] = set()
        self._created_directories: set[Path] = set()
        self._finished = False

    def _require_active(self) -> None:
        if self._finished:
            raise RuntimeError("figure export transaction is no longer active")

    def _ensure_directory(self, directory: Path) -> None:
        """Create a format directory and remember every newly created ancestor."""
        missing: list[Path] = []
        cursor = directory
        while not cursor.exists():
            missing.append(cursor)
            if cursor.parent == cursor:  # pragma: no cover - filesystem root always exists
                break
            cursor = cursor.parent
        directory.mkdir(parents=True, exist_ok=True)
        self._created_directories.update(missing)

    def stage_figure(
        self,
        fig: Figure,
        stem: str,
        *,
        root: str | Path | None = None,
        dpi: int = TIFF_DELIVERY_DPI,
    ) -> dict[str, Path]:
        """Render all four formats to validated same-filesystem temporary files."""
        self._require_active()
        directories = _export_directories(root)
        for directory in directories.values():
            self._ensure_directory(directory)
        outputs = {
            format_name: directory / f"{stem}{_FORMAT_SUFFIXES[format_name]}"
            for format_name, directory in directories.items()
        }
        if any(path in self._final_paths for path in outputs.values()):
            raise ValueError("a figure output path was staged more than once")

        staged_now: list[_StagedFile] = []
        save_rc = {
            # Apply the declared font stack here as well as at draw time. finalize_part
            # releases its rc_context before export_part runs, so without these two
            # entries savefig would use Matplotlib's defaults and set every asset in
            # DejaVu Sans instead of Arial.
            "font.family": FONT_FAMILY,
            "font.sans-serif": list(FONT_STACK),
            **MATHTEXT_RC,
            "svg.fonttype": "none",
            "svg.hashsalt": "hrgaming-v1",
            # Hinting snaps each glyph's advance to the pixel grid of the export resolution,
            # so a line of text grows or shrinks with the dpi (about 0.5 mm over a 42 mm bold
            # title between the 300-dpi PNG and the 600-dpi TIFF). Unhinted glyph advances
            # do not depend on resolution, so both rasters set the same text at the same
            # positions, as the vector formats (which ignore hinting) do.
            "text.hinting": "no_hinting",
            "pdf.fonttype": 42,
            "pdf.compression": 0,
            "savefig.bbox": None,
            "savefig.pad_inches": 0.0,
            "savefig.transparent": False,
            "savefig.facecolor": "white",
        }
        canvas_options = {
            "bbox_inches": None,
            "pad_inches": 0.0,
            "transparent": False,
            "facecolor": "white",
        }
        try:
            with mpl.rc_context(save_rc):
                for format_name in _FORMATS:
                    staged = _temporary_path(
                        directories[format_name],
                        prefix=f".{stem}.stage-",
                        suffix=_FORMAT_SUFFIXES[format_name],
                    )
                    entry = _StagedFile(format_name, staged, outputs[format_name])
                    staged_now.append(entry)
                    options = dict(canvas_options)
                    options["format"] = format_name
                    if format_name == "svg":
                        options["metadata"] = {"Date": None}
                    elif format_name == "pdf":
                        options["metadata"] = {"CreationDate": None, "ModDate": None}
                    elif format_name == "tiff":
                        options["dpi"] = dpi
                        options["pil_kwargs"] = {"compression": "tiff_lzw"}
                    else:
                        options["dpi"] = PNG_DELIVERY_DPI
                        options["metadata"] = {"Software": "hrgaming"}
                    fig.savefig(staged, **options)
                    if format_name == "svg":
                        _normalize_svg(staged)
                    if format_name in {"svg", "pdf"}:
                        _validate_vector_glyph_floor(staged, format_name)
                    _validate_staged_file(staged, format_name)
        except BaseException:
            for entry in staged_now:
                entry.staged.unlink(missing_ok=True)
            self._remove_empty_created_directories()
            raise

        self._entries.extend(staged_now)
        self._final_paths.update(outputs.values())
        return outputs

    def _remove_empty_created_directories(self) -> None:
        for directory in sorted(
            self._created_directories,
            key=lambda path: len(path.parts),
            reverse=True,
        ):
            try:
                directory.rmdir()
            except OSError:
                pass

    def rollback(self) -> None:
        """Discard every staged file without touching final outputs."""
        if self._finished:
            return
        for entry in self._entries:
            entry.staged.unlink(missing_ok=True)
        self._entries.clear()
        self._final_paths.clear()
        self._remove_empty_created_directories()
        self._finished = True

    def payloads(self) -> dict[Path, bytes]:
        """Return every validated staged asset as exact bytes without promotion."""
        self._require_active()
        payloads: dict[Path, bytes] = {}
        for entry in self._entries:
            _validate_staged_file(entry.staged, entry.format_name)
            payloads[entry.final] = entry.staged.read_bytes()
        if set(payloads) != self._final_paths:
            raise RuntimeError("staged figure payload inventory drift")
        return payloads

    def commit(self) -> None:
        """Atomically promote all staged files, restoring prior files on failure."""
        self._require_active()
        backups: dict[Path, Path] = {}
        promoted: set[Path] = set()
        try:
            for entry in self._entries:
                if entry.final.exists():
                    backup = _temporary_path(
                        entry.final.parent,
                        prefix=f".{entry.final.name}.backup-",
                        suffix=".bak",
                    )
                    backup.unlink()
                    _atomic_replace(entry.final, backup)
                    backups[entry.final] = backup
            for entry in self._entries:
                _atomic_replace(entry.staged, entry.final)
                promoted.add(entry.final)
        except BaseException:
            for final in promoted:
                final.unlink(missing_ok=True)
            for final, backup in backups.items():
                if backup.exists():
                    _atomic_replace(backup, final)
            for entry in self._entries:
                entry.staged.unlink(missing_ok=True)
            for backup in backups.values():
                backup.unlink(missing_ok=True)
            self._remove_empty_created_directories()
            self._finished = True
            raise

        for backup in backups.values():
            backup.unlink(missing_ok=True)
        self._entries.clear()
        self._final_paths.clear()
        self._finished = True


def _export_directories(root: str | Path | None) -> dict[str, Path]:
    """Resolve the four format directories without creating them."""
    if root is None:
        root = paths.FIGURES
    figure_root = Path(root)
    return {format_name: figure_root / format_name for format_name in _FORMATS}


def export_figure(
    fig: Figure,
    stem: str,
    root: str | Path | None = None,
    dpi: int = TIFF_DELIVERY_DPI,
) -> dict[str, Path]:
    """Export a deterministic, editable publication bundle.

    Args:
        fig: Matplotlib figure to export.
        stem: Output filename stem without an extension.
        root: Optional figure-root directory containing format subdirectories.
        dpi: Resolution of the TIFF delivery file.

    Returns:
        Paths keyed by ``svg``, ``pdf``, ``tiff``, and ``png``.
    """
    if (
        not stem
        or not stem.strip()
        or stem in {".", ".."}
        or Path(stem).name != stem
        or "/" in stem
        or "\\" in stem
    ):
        raise ValueError("stem must be a non-empty basename")

    transaction = FigureExportTransaction()
    try:
        outputs = transaction.stage_figure(fig, stem, root=root, dpi=dpi)
        transaction.commit()
    except BaseException:
        transaction.rollback()
        raise
    return outputs
