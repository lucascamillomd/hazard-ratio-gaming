"""Read the published TCGA-CDR worksheet using the standard-library OOXML reader."""

import posixpath
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd

CDR_COLUMNS = (
    "bcr_patient_barcode",
    "type",
    "age_at_initial_pathologic_diagnosis",
    "gender",
    "OS",
    "OS.time",
    "ajcc_pathologic_tumor_stage",
)
_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_MISSING = {"", "NA", "N/A", "[Not Available]", "[Not Applicable]", "[Unknown]", "[Discrepancy]"}


def read_cdr(path: Path) -> pd.DataFrame:
    """Read TCGA-CDR, retaining extra columns for descriptive availability audits.

    Workbook relationships identify the worksheet; shared, inline and numeric
    cells retain their column positions even when empty cells are absent in XML.
    Values stay as strings until endpoint resolution performs numeric validation.
    """
    with ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheets = workbook.findall("s:sheets/s:sheet", _NS)
        sheet = next((s for s in sheets if s.get("name") == "TCGA-CDR"), None)
        if sheet is None:
            raise ValueError("CDR workbook must contain the TCGA-CDR worksheet")
        rel_id = sheet.attrib[
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        ]
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relation = next(r for r in relationships if r.get("Id") == rel_id)
        if relation.get("TargetMode") == "External":
            raise ValueError("CDR worksheet must be internal")
        target = relation.attrib["Target"]
        target = (
            target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
        )
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = [
                "".join(node.itertext())
                for node in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", _NS)
            ]
        sheet_xml = ET.fromstring(archive.read(target))
        rows = []
        for row in sheet_xml.findall("s:sheetData/s:row", _NS):
            cells = {}
            for cell in row.findall("s:c", _NS):
                match = re.fullmatch(r"([A-Z]+)[0-9]+", cell.attrib["r"])
                if match is None:
                    raise ValueError("invalid CDR cell reference")
                index = 0
                for letter in match[1]:
                    index = index * 26 + ord(letter) - ord("A") + 1
                node = cell.find("s:v", _NS)
                value = (node.text or "") if node is not None else ""
                if cell.get("t") == "s":
                    value = strings[int(value)]
                elif cell.get("t") == "inlineStr":
                    inline = cell.find("s:is", _NS)
                    value = "".join(inline.itertext()) if inline is not None else ""
                cells[index - 1] = value
            if cells:
                rows.append(cells)
    if not rows:
        raise ValueError("CDR worksheet is empty")
    header = [rows[0].get(i, "") for i in range(max(rows[0]) + 1)]
    if len(set(header)) != len(header) or not set(CDR_COLUMNS).issubset(header):
        raise ValueError("CDR worksheet has duplicate or missing required columns")
    frame = pd.DataFrame(
        [[row.get(i, "") for i in range(len(header))] for row in rows[1:]], columns=pd.Index(header)
    )
    frame = frame.replace(list(_MISSING), pd.NA)
    if frame.bcr_patient_barcode.isna().any() or frame.bcr_patient_barcode.duplicated().any():
        raise ValueError("CDR bcr_patient_barcode must be nonmissing and unique")
    return frame
