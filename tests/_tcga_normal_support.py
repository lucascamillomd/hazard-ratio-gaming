"""Small TCGA normal manifests and real OOXML workbooks for cohort tests."""

from dataclasses import replace
from pathlib import Path
from uuid import UUID
from xml.sax.saxutils import escape
from zipfile import ZipFile

from hrgaming.tcga_normal.manifest import load_tcga_normal_manifest

FIXTURE = Path(__file__).parent / "fixtures/tcga_normal/manifest.json"
COLUMNS = [
    "bcr_patient_barcode",
    "type",
    "age_at_initial_pathologic_diagnosis",
    "gender",
    "OS",
    "OS.time",
    "ajcc_pathologic_tumor_stage",
]


def manifest_rows(n=2):
    """Return distinct cases, samples and files with known TCGA barcodes."""
    base = load_tcga_normal_manifest(FIXTURE)
    rows = tuple(
        replace(
            base.records[0],
            case_id=str(UUID(int=i)),
            sample_id=str(UUID(int=100 + i)),
            file_id=str(UUID(int=200 + i)),
            file_name=f"{i}.tsv",
            submitter_id=f"TCGA-AB-{i:04d}",
        )
        for i in range(1, n + 1)
    )
    return replace(base, records=rows)


def write_cdr(path, rows=None, columns=COLUMNS):
    """Write sparse inline OOXML cells with a workbook relationship to sheet 2."""
    if rows is None:
        rows = [
            ["TCGA-AB-0001", "BRCA", 0, "FEMALE", 1, 10, "Stage II"],
            ["TCGA-AB-0002", "BRCA", 45, None, 0, 20, "[Not Available]"],
        ]
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    xml = []
    for i, row in enumerate([columns, *rows], 1):
        cells = []
        for j, value in enumerate(row):
            if value is not None:
                cells.append(
                    f'<c r="{chr(65 + j)}{i}" t="inlineStr">'
                    f"<is><t>{escape(str(value))}</t></is></c>"
                )
        xml.append("<row>" + "".join(cells) + "</row>")
    with ZipFile(path, "w") as z:
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{ns}" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="TCGA-CDR" sheetId="2" r:id="rId2"/></sheets></workbook>',
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId2" Target="worksheets/sheet2.xml" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"/>'
            "</Relationships>",
        )
        z.writestr(
            "xl/worksheets/sheet2.xml",
            f'<worksheet xmlns="{ns}"><sheetData>' + "".join(xml) + "</sheetData></worksheet>",
        )
    return path
