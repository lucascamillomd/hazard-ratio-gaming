"""Text-size audits of rendered PDF and SVG figures and the expected delivery inventory."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from hrgaming.figures.common.style import SCRIPT_GLYPH_PT

_STREAM_START = re.compile(rb"stream\r?\n")
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
_SVG_LENGTH = re.compile(rf"^\s*({_NUMBER})\s*([A-Za-z%]*)\s*$")
_SVG_TRANSFORM = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")
_Matrix = tuple[float, float, float, float, float, float]
_IDENTITY: _Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


@dataclass(frozen=True)
class PdfTextRun:
    """One rendered PDF text-show operation."""

    stream: int
    font: str
    size_pt: float


@dataclass(frozen=True)
class PdfAudit:
    """Result of scanning every supported PDF content stream."""

    auditable: bool
    minimum_required_pt: float
    minimum_found_pt: float | None
    text_run_count: int
    below_minimum_count: int
    below_minimum: tuple[PdfTextRun, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SvgTextRun:
    """One editable SVG text fragment at its effective rendered point size."""

    element: str
    text: str
    size_pt: float


@dataclass(frozen=True)
class SvgAudit:
    """Result of scanning every editable SVG text and tspan fragment."""

    auditable: bool
    minimum_required_pt: float
    minimum_found_pt: float | None
    text_run_count: int
    below_minimum_count: int
    below_minimum: tuple[SvgTextRun, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _PdfToken:
    kind: str
    value: str | bytes


def _decoded_streams(data: bytes) -> tuple[list[bytes], list[str]]:
    streams: list[bytes] = []
    warnings: list[str] = []
    cursor = 0
    number = 0
    while True:
        match = _STREAM_START.search(data, cursor)
        if match is None:
            break
        number += 1
        end = data.find(b"endstream", match.end())
        if end < 0:
            warnings.append(f"stream {number} has no endstream marker")
            break
        payload = data[match.end() : end]
        header = data[max(0, match.start() - 2048) : match.start()]
        dictionary_start = header.rfind(b"<<")
        dictionary = header[dictionary_start:] if dictionary_start >= 0 else header
        length_entry = re.search(rb"/Length\s+(\d+)(?:\s+(\d+)\s+R)?", dictionary)
        declared_length: int | None = None
        if length_entry is not None and length_entry.group(2) is None:
            declared_length = int(length_entry.group(1))
        elif length_entry is not None:
            object_number, generation = length_entry.group(1), length_entry.group(2)
            indirect = re.search(
                rb"(?:^|[\r\n])"
                + object_number
                + rb"\s+"
                + generation
                + rb"\s+obj\s+(\d+)\s+endobj\b",
                data,
            )
            if indirect is not None:
                declared_length = int(indirect.group(1))
        if declared_length is not None:
            declared_end = match.end() + declared_length
            marker_start = declared_end
            while marker_start < len(data) and data[marker_start] in b"\r\n":
                marker_start += 1
            if not data.startswith(b"endstream", marker_start):
                warnings.append(f"stream {number} declared Length does not reach endstream")
                cursor = end + len(b"endstream")
                continue
            payload = data[match.end() : declared_end]
        if b"/FlateDecode" in dictionary:
            try:
                payload = zlib.decompress(payload)
            except zlib.error as exc:
                warnings.append(f"stream {number} FlateDecode failed: {exc}")
                cursor = end + len(b"endstream")
                continue
        elif b"/Filter" in dictionary:
            warnings.append(f"stream {number} uses an unsupported PDF filter")
            cursor = end + len(b"endstream")
            continue
        if any(marker in payload for marker in (b" Tf", b" Tj", b" TJ", b"BT")):
            if declared_length is None:
                warnings.append(f"stream {number} text has an unresolved Length")
                cursor = end + len(b"endstream")
                continue
            if b"/Subtype /Form" in dictionary:
                warnings.append(f"stream {number} text is inside an unsupported Form XObject")
                cursor = end + len(b"endstream")
                continue
        streams.append(payload)
        cursor = end + len(b"endstream")
    return streams, warnings


def _pdf_tokens(data: bytes) -> list[_PdfToken]:
    tokens: list[_PdfToken] = []
    index = 0
    delimiters = b"()<>[]{}/%"
    while index < len(data):
        byte = data[index]
        if byte in b"\x00\t\n\x0c\r ":
            index += 1
            continue
        if byte == ord("%"):
            newline = data.find(b"\n", index)
            index = len(data) if newline < 0 else newline + 1
            continue
        if byte == ord("/"):
            end = index + 1
            while end < len(data) and data[end] not in b"\x00\t\n\x0c\r " + delimiters:
                end += 1
            if end == index + 1:
                raise ValueError("empty PDF name")
            tokens.append(_PdfToken("name", data[index + 1 : end].decode("latin-1")))
            index = end
            continue
        if byte == ord("("):
            depth, end = 1, index + 1
            value = bytearray()
            while end < len(data) and depth:
                current = data[end]
                if current == ord("\\"):
                    if end + 1 >= len(data):
                        raise ValueError("unterminated PDF string escape")
                    value.extend(data[end : end + 2])
                    end += 2
                    continue
                if current == ord("("):
                    depth += 1
                elif current == ord(")"):
                    depth -= 1
                    if depth == 0:
                        end += 1
                        break
                if depth:
                    value.append(current)
                end += 1
            if depth:
                raise ValueError("unterminated PDF literal string")
            tokens.append(_PdfToken("string", bytes(value)))
            index = end
            continue
        if byte == ord("<") and not data.startswith(b"<<", index):
            end = data.find(b">", index + 1)
            if end < 0:
                raise ValueError("unterminated PDF hexadecimal string")
            compact = re.sub(rb"\s+", b"", data[index + 1 : end])
            if not re.fullmatch(rb"[0-9A-Fa-f]*", compact):
                raise ValueError("invalid PDF hexadecimal string")
            if len(compact) % 2:
                compact += b"0"
            tokens.append(_PdfToken("string", bytes.fromhex(compact.decode("ascii"))))
            index = end + 1
            continue
        if byte in b"[]":
            tokens.append(_PdfToken("array", chr(byte)))
            index += 1
            continue
        if data.startswith(b"<<", index) or data.startswith(b">>", index):
            tokens.append(_PdfToken("delimiter", data[index : index + 2].decode()))
            index += 2
            continue
        end = index
        while end < len(data) and data[end] not in b"\x00\t\n\x0c\r " + delimiters:
            end += 1
        if end == index:
            raise ValueError(f"unsupported PDF delimiter {chr(byte)!r}")
        word = data[index:end].decode("latin-1")
        tokens.append(_PdfToken("number" if re.fullmatch(_NUMBER, word) else "operator", word))
        index = end
    return tokens


def _matrix_multiply(left: _Matrix, right: _Matrix) -> _Matrix:
    a, b, c, d, e, f = left
    g, h, i, j, k, ell = right
    return (
        a * g + c * h,
        b * g + d * h,
        a * i + c * j,
        b * i + d * j,
        a * k + c * ell + e,
        b * k + d * ell + f,
    )


def _minimum_scale(matrix: _Matrix) -> float:
    a, b, c, d, _, _ = matrix
    squared_sum = a * a + b * b + c * c + d * d
    determinant = a * d - b * c
    discriminant = max(0.0, squared_sum * squared_sum - 4.0 * determinant * determinant)
    return math.sqrt(max(0.0, (squared_sum - math.sqrt(discriminant)) / 2.0))


def _pdf_number(token: _PdfToken) -> float:
    if token.kind != "number":
        raise ValueError("expected a finite PDF number")
    value = float(token.value)
    if not math.isfinite(value):
        raise ValueError("expected a finite PDF number")
    return value


def _audit_pdf_stream(stream: bytes, stream_index: int) -> tuple[list[PdfTextRun], list[str]]:
    if not any(marker in stream for marker in (b" Tf", b" Tj", b" TJ", b"BT")):
        return [], []
    try:
        tokens = _pdf_tokens(stream)
    except ValueError as exc:
        return [], [f"stream {stream_index} is malformed: {exc}"]
    runs: list[PdfTextRun] = []
    warnings: list[str] = []
    operands: list[_PdfToken | list[_PdfToken]] = []
    graphics = _IDENTITY
    graphics_stack = []
    in_text = False
    text_matrix = _IDENTITY
    font: str | None = None
    font_size: float | None = None
    horizontal_scale = 1.0

    def warn(operator: str, reason: str) -> None:
        warnings.append(f"stream {stream_index} {operator}: {reason}")

    def numeric(count: int, operator: str) -> list[float] | None:
        if len(operands) != count or any(not isinstance(item, _PdfToken) for item in operands):
            warn(operator, "malformed operands")
            return None
        try:
            return [_pdf_number(item) for item in operands if isinstance(item, _PdfToken)]
        except ValueError as exc:
            warn(operator, str(exc))
            return None

    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.kind == "array" and token.value == "[":
            array: list[_PdfToken] = []
            index += 1
            while index < len(tokens) and not (
                tokens[index].kind == "array" and tokens[index].value == "]"
            ):
                if tokens[index].kind not in {"number", "string"}:
                    warn("TJ", "unsupported or malformed array member")
                array.append(tokens[index])
                index += 1
            if index >= len(tokens):
                warn("TJ", "unterminated array")
            operands.append(array)
            index += 1
            continue
        if token.kind in {"number", "name", "string"}:
            operands.append(token)
            index += 1
            continue
        if token.kind != "operator":
            warn("content", f"unsupported token {token.value!r}")
            operands.clear()
            index += 1
            continue
        operator = str(token.value)
        if operator == "q" and not in_text:
            if operands:
                warn(operator, "unexpected operands")
            graphics_stack.append(graphics)
        elif operator == "Q" and not in_text:
            if operands or not graphics_stack:
                warn(operator, "unbalanced graphics state")
            elif graphics_stack:
                graphics = graphics_stack.pop()
        elif operator == "cm" and not in_text:
            values = numeric(6, operator)
            if values is not None:
                graphics = _matrix_multiply(graphics, cast("_Matrix", tuple(values)))
        elif operator == "BT":
            if operands or in_text:
                warn(operator, "nested text object or unexpected operands")
            in_text = True
            text_matrix = _IDENTITY
            font, font_size, horizontal_scale = None, None, 1.0
        elif operator == "ET":
            if operands or not in_text:
                warn(operator, "unbalanced text object")
            in_text = False
        elif in_text and operator == "Tf":
            if (
                len(operands) != 2
                or not isinstance(operands[0], _PdfToken)
                or operands[0].kind != "name"
                or not isinstance(operands[1], _PdfToken)
            ):
                warn(operator, "malformed font name or size")
            else:
                try:
                    parsed_size = _pdf_number(operands[1])
                    if parsed_size <= 0:
                        raise ValueError("font size must be positive")
                    font, font_size = str(operands[0].value), parsed_size
                except ValueError as exc:
                    warn(operator, str(exc))
        elif in_text and operator == "Tm":
            values = numeric(6, operator)
            if values is not None:
                text_matrix = cast("_Matrix", tuple(values))
        elif in_text and operator == "Tz":
            values = numeric(1, operator)
            if values is not None and values[0] > 0:
                horizontal_scale = values[0] / 100.0
            elif values is not None:
                warn(operator, "horizontal scale must be positive")
        elif in_text and operator in {"Tj", "TJ", "'", '"'}:
            if operator in {"Tj", "'"}:
                valid = (
                    len(operands) == 1
                    and isinstance(operands[0], _PdfToken)
                    and operands[0].kind == "string"
                )
            elif operator == "TJ":
                array_operand = (
                    cast(list[_PdfToken], operands[0])
                    if len(operands) == 1 and isinstance(operands[0], list)
                    else []
                )
                valid = bool(array_operand) and any(
                    item.kind == "string" and bool(item.value) for item in array_operand
                )
            else:
                valid = (
                    len(operands) == 3
                    and all(isinstance(item, _PdfToken) for item in operands)
                    and isinstance(operands[-1], _PdfToken)
                    and operands[-1].kind == "string"
                )
            if not valid or font is None or font_size is None:
                warn(operator, "text cannot be resolved to a current font and geometry")
            else:
                geometry = _matrix_multiply(
                    _matrix_multiply(graphics, text_matrix),
                    (horizontal_scale, 0.0, 0.0, 1.0, 0.0, 0.0),
                )
                effective = font_size * _minimum_scale(geometry)
                if not math.isfinite(effective) or effective <= 0:
                    warn(operator, "effective glyph size is non-positive or non-finite")
                else:
                    runs.append(PdfTextRun(stream_index, font, effective))
        elif in_text and operator not in {
            "Tc",
            "Tw",
            "TL",
            "Tr",
            "Ts",
            "Td",
            "TD",
            "T*",
            "g",
            "G",
            "rg",
            "RG",
            "k",
            "K",
            "cs",
            "CS",
            "sc",
            "SC",
            "scn",
            "SCN",
        }:
            warn(operator, "unsupported operator inside text object")
        operands.clear()
        index += 1
    if in_text:
        warn("BT", "text object has no closing ET")
    if graphics_stack:
        warn("q", "graphics state has no matching Q")
    return runs, warnings


def audit_pdf_bytes(data: bytes, *, minimum_pt: float = SCRIPT_GLYPH_PT) -> PdfAudit:
    """Audit effective sizes for every decodable PDF text-show operation."""
    if not data.startswith(b"%PDF-"):
        raise ValueError("input is not a PDF")
    if not math.isfinite(minimum_pt) or minimum_pt <= 0:
        raise ValueError("minimum_pt must be positive and finite")
    streams, warnings = _decoded_streams(data)
    runs: list[PdfTextRun] = []
    for stream_index, stream in enumerate(streams, 1):
        stream_runs, stream_warnings = _audit_pdf_stream(stream, stream_index)
        runs.extend(stream_runs)
        warnings.extend(stream_warnings)
    if not runs and not warnings:
        warnings.append("PDF contains no auditable rendered text")
    below = tuple(run for run in runs if run.size_pt < minimum_pt)
    return PdfAudit(
        auditable=bool(runs) and not warnings,
        minimum_required_pt=minimum_pt,
        minimum_found_pt=min((run.size_pt for run in runs), default=None),
        text_run_count=len(runs),
        below_minimum_count=len(below),
        below_minimum=below,
        warnings=tuple(warnings),
    )


def _svg_physical_points(value: str) -> float:
    match = _SVG_LENGTH.fullmatch(value)
    if match is None:
        raise ValueError(f"malformed SVG length {value!r}")
    number, unit = float(match.group(1)), match.group(2) or "px"
    factors = {"px": 0.75, "pt": 1.0, "pc": 12.0, "in": 72.0, "cm": 72.0 / 2.54, "mm": 72.0 / 25.4}
    if unit not in factors or not math.isfinite(number) or number <= 0:
        raise ValueError(f"unsupported or non-positive SVG length {value!r}")
    return number * factors[unit]


def _svg_transform(value: str) -> _Matrix:
    matrix, cursor = _IDENTITY, 0
    for match in _SVG_TRANSFORM.finditer(value):
        if value[cursor : match.start()].strip(" ,\t\r\n"):
            raise ValueError("malformed transform list")
        name = match.group(1)
        try:
            numbers = [float(item) for item in re.split(r"[\s,]+", match.group(2).strip()) if item]
        except ValueError as exc:
            raise ValueError(f"malformed {name} transform") from exc
        if not all(math.isfinite(item) for item in numbers):
            raise ValueError(f"non-finite {name} transform")
        if name == "matrix" and len(numbers) == 6:
            operation = cast("_Matrix", tuple(numbers))
        elif name == "translate" and len(numbers) in {1, 2}:
            operation = (1.0, 0.0, 0.0, 1.0, numbers[0], numbers[-1] if len(numbers) == 2 else 0.0)
        elif name == "scale" and len(numbers) in {1, 2}:
            operation = (numbers[0], 0.0, 0.0, numbers[-1], 0.0, 0.0)
        elif name == "rotate" and len(numbers) in {1, 3}:
            angle = math.radians(numbers[0])
            rotation = (
                math.cos(angle),
                math.sin(angle),
                -math.sin(angle),
                math.cos(angle),
                0.0,
                0.0,
            )
            if len(numbers) == 3:
                cx, cy = numbers[1:]
                operation = _matrix_multiply(
                    _matrix_multiply((1.0, 0.0, 0.0, 1.0, cx, cy), rotation),
                    (1.0, 0.0, 0.0, 1.0, -cx, -cy),
                )
            else:
                operation = rotation
        elif name in {"skewX", "skewY"} and len(numbers) == 1:
            tangent = math.tan(math.radians(numbers[0]))
            operation = (
                (1.0, tangent, 0.0, 1.0, 0.0, 0.0)
                if name == "skewY"
                else (1.0, 0.0, tangent, 1.0, 0.0, 0.0)
            )
        else:
            raise ValueError(f"unsupported or malformed {name} transform")
        matrix = _matrix_multiply(matrix, operation)
        cursor = match.end()
    if not value.strip() or value[cursor:].strip(" ,\t\r\n"):
        raise ValueError("malformed transform list")
    return matrix


def _svg_font_size(
    value: str, inherited: float | None, root_size: float | None, root_scale: float
) -> float:
    match = _SVG_LENGTH.fullmatch(value)
    if match is None:
        raise ValueError(f"malformed font-size {value!r}")
    number, unit = float(match.group(1)), match.group(2) or "px"
    if not math.isfinite(number) or number <= 0:
        raise ValueError("font-size must be positive and finite")
    if unit in {"", "px"}:
        return number
    if unit in {"pt", "pc", "in", "cm", "mm"}:
        return _svg_physical_points(f"{number}{unit}") / root_scale
    if unit in {"em", "%"}:
        if inherited is None:
            raise ValueError(f"relative font-size {value!r} has no inherited size")
        return inherited * (number if unit == "em" else number / 100.0)
    if unit == "rem":
        if root_size is None:
            raise ValueError(f"relative font-size {value!r} has no root size")
        return root_size * number
    raise ValueError(f"unsupported font-size unit in {value!r}")


def audit_svg_bytes(data: bytes, *, minimum_pt: float = SCRIPT_GLYPH_PT) -> SvgAudit:
    """Audit every rendered editable SVG fragment with inherited geometry applied."""
    if not math.isfinite(minimum_pt) or minimum_pt <= 0:
        raise ValueError("minimum_pt must be positive and finite")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError("input is not parseable SVG") from exc
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ValueError("input is not SVG")
    runs: list[SvgTextRun] = []
    warnings: list[str] = []
    ids = {node.attrib["id"]: node for node in root.iter() if "id" in node.attrib}
    try:
        width_pt, height_pt = (
            _svg_physical_points(root.attrib["width"]),
            _svg_physical_points(root.attrib["height"]),
        )
        viewbox = [float(item) for item in re.split(r"[\s,]+", root.attrib["viewBox"].strip())]
        if (
            len(viewbox) != 4
            or viewbox[2] <= 0
            or viewbox[3] <= 0
            or not all(map(math.isfinite, viewbox))
        ):
            raise ValueError("viewBox must contain four finite values with positive extents")
        sx, sy = width_pt / viewbox[2], height_pt / viewbox[3]
        preserve = root.attrib.get("preserveAspectRatio", "xMidYMid meet").strip()
        if preserve == "none":
            root_matrix = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        else:
            parts = preserve.split()
            valid_align = {
                f"x{x}Y{y}" for x in ("Min", "Mid", "Max") for y in ("Min", "Mid", "Max")
            }
            if (
                parts[0] not in valid_align
                or (len(parts) > 1 and parts[1] not in {"meet", "slice"})
                or len(parts) > 2
            ):
                raise ValueError("unsupported preserveAspectRatio")
            scale = max(sx, sy) if len(parts) > 1 and parts[1] == "slice" else min(sx, sy)
            root_matrix = (scale, 0.0, 0.0, scale, 0.0, 0.0)
        root_scale = _minimum_scale(root_matrix)
        if root_scale <= 0:
            raise ValueError("SVG viewport has a non-positive effective scale")
    except (KeyError, ValueError) as exc:
        warnings.append(f"svg viewport cannot be resolved: {exc}")
        root_matrix, root_scale = _IDENTITY, 1.0
    if any(
        node.tag.rsplit("}", 1)[-1] == "style"
        and re.search(r"(?:^|[;{])\s*font(?:-size)?\s*:", node.text or "", re.IGNORECASE)
        for node in root.iter()
    ):
        warnings.append("stylesheet font sizing is unsupported for fail-closed text auditing")

    def visit(node, matrix, inherited_size, root_size, use_stack, *, referenced=False):
        tag = node.tag.rsplit("}", 1)[-1]
        if tag in {"defs", "symbol"} and not referenced:
            return
        local = _IDENTITY
        if "transform" in node.attrib:
            try:
                local = _svg_transform(node.attrib["transform"])
            except ValueError as exc:
                warnings.append(f"{tag} has {exc}")
        current_matrix = _matrix_multiply(matrix, local)
        style_values = {}
        style = node.attrib.get("style")
        if style is not None:
            for declaration in style.split(";"):
                if not declaration.strip():
                    continue
                if ":" not in declaration:
                    warnings.append(f"{tag} has a malformed style declaration")
                    continue
                key, value = declaration.split(":", 1)
                style_values[key.strip()] = value.strip()
        size = inherited_size
        raw_size = style_values.get("font-size", node.attrib.get("font-size"))
        if raw_size is not None:
            try:
                size = _svg_font_size(raw_size, inherited_size, root_size, root_scale)
            except ValueError as exc:
                warnings.append(f"{tag} has {exc}")
                size = None
        current_root_size = root_size if root_size is not None else size
        if tag == "use":
            href = node.attrib.get("href", node.attrib.get("{http://www.w3.org/1999/xlink}href"))
            if not href or not href.startswith("#") or href[1:] not in ids:
                warnings.append("use element has an unresolved local reference")
                return
            identifier = href[1:]
            if identifier in use_stack:
                warnings.append("use element contains a cyclic reference")
                return
            try:
                x, y = float(node.attrib.get("x", "0")), float(node.attrib.get("y", "0"))
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError
                translation = (1.0, 0.0, 0.0, 1.0, x, y)
            except ValueError:
                warnings.append("use element has unsupported x/y geometry")
                translation = _IDENTITY
            visit(
                ids[identifier],
                _matrix_multiply(current_matrix, translation),
                size,
                current_root_size,
                use_stack | {identifier},
                referenced=True,
            )
            return
        text = node.text or ""
        if tag in {"text", "tspan", "textPath"} and text.strip():
            if size is None:
                warnings.append(f"{tag} text fragment lacks an effective font-size")
            else:
                effective = size * _minimum_scale(current_matrix)
                if not math.isfinite(effective) or effective <= 0:
                    warnings.append(f"{tag} text fragment has unresolved effective geometry")
                else:
                    runs.append(SvgTextRun(tag, text.strip(), effective))
        for child in node:
            visit(child, current_matrix, size, current_root_size, use_stack, referenced=referenced)
            if child.tail and child.tail.strip() and tag in {"text", "tspan", "textPath"}:
                if size is None:
                    warnings.append(f"{tag} tail text lacks an effective font-size")
                else:
                    effective = size * _minimum_scale(current_matrix)
                    if effective <= 0 or not math.isfinite(effective):
                        warnings.append(f"{tag} tail text has unresolved effective geometry")
                    else:
                        runs.append(SvgTextRun(tag, child.tail.strip(), effective))

    visit(root, root_matrix, None, None, frozenset())
    if not runs and not warnings:
        warnings.append("SVG contains no auditable rendered text")
    below = tuple(run for run in runs if run.size_pt < minimum_pt)
    return SvgAudit(
        auditable=bool(runs) and not warnings,
        minimum_required_pt=minimum_pt,
        minimum_found_pt=min((run.size_pt for run in runs), default=None),
        text_run_count=len(runs),
        below_minimum_count=len(below),
        below_minimum=below,
        warnings=tuple(warnings),
    )


def canonical_figure_inventory(root: Path) -> tuple[Path, ...]:
    """Return the output path of every mapped asset in each of the four formats."""
    from hrgaming.figures.common.part_contract import load_figure_identifier_mapping

    mapping = load_figure_identifier_mapping()
    return tuple(
        Path(root) / relative
        for asset in mapping.assets
        for relative in asset.format_paths.values()
    )
