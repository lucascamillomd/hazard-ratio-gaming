"""Every file write in src/ and scripts/ goes through the published-destination guard.

Writers publish through ``hrgaming.io.publish_bytes`` (or ``publish_stage``), which refuse a
merged publication table by any spelling. The scan below finds low-level writes (replace,
rename, link, open or fdopen for writing, write_text/write_bytes, to_csv/to_parquet/save to
a path, savefig, shutil copies) and requires each to be on a reviewed allowlist: either it
is itself guarded by ``require_not_merge_owned`` in the same function, or it writes only a
private temporary or disposable location, with the reason recorded.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from runner_loader import load_runner

from hrgaming.paths import ROOT, TABLES

WRITE = re.compile(
    r"os\.replace\(|os\.rename\(|os\.link\(|os\.fdopen\([^)]*['\"][wax]b?\+?['\"]"
    r"|\.write_text\(|\.write_bytes\(|\bopen\([^)]*['\"][wax]b?\+?['\"]"
    r"|\.to_csv\((?!index=|\))|\.to_parquet\((?!buffer)|\.save\((?!buffer)|savefig\("
    r"|shutil\.(?:move|copy|copyfile|copy2|copytree)\(|to_excel\(|np\.save|json\.dump\("
    r"|\.symlink_to\(|\.touch\(|(?<!\w)Path\([^)]*\)\.rename\("
)
GUARDED = "guarded by require_not_merge_owned in the same function"
ALLOWLIST: dict[tuple[str, str], str] = {
    ("src/hrgaming/io.py", 'stream = os.fdopen(descriptor, "wb")'): (
        "stage_bytes: a private mkstemp temporary beside a destination it has guarded"
    ),
    ("src/hrgaming/io.py", "os.replace("): (
        "publish_bytes promotion; every destination is guarded before staging"
    ),
    ("src/hrgaming/acquisition.py", 'with os.fdopen(descriptor, "wb") as stream:'): (
        "a private mkstemp download temporary, promoted only by the guarded os.link"
    ),
    ("src/hrgaming/acquisition.py", "os.link(staged, destination)"): GUARDED,
    ("src/hrgaming/figures/common/export.py", "os.replace(source, destination)"): GUARDED,
    (
        "src/hrgaming/figures/common/export.py",
        'path.write_text(f"{normalized}\\n", encoding="utf-8")',
    ): ("normalizes a staged SVG temporary in place; promotion is the guarded replace"),
    ("src/hrgaming/figures/common/export.py", "fig.savefig(staged, **options)"): (
        "renders into a staged temporary; promotion is the guarded replace"
    ),
    ("src/hrgaming/scoring/cpgpt.py", "shutil.copyfile(file.path, target)"): GUARDED,
    (
        "src/hrgaming/verification_cleanroom.py",
        "shutil.copyfile(repository / identity.identifier, destination)",
    ): ("copies inputs into the disposable verification worktree it created"),
    ("src/hrgaming/verification_cleanroom.py", "path.write_bytes(payload)"): (
        "writes into the disposable verification worktree it created"
    ),
}


def _write_sites() -> list[tuple[str, int, str]]:
    sites = []
    for directory in ("src", "scripts"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                text = line.strip()
                if WRITE.search(text) and not text.startswith("#"):
                    sites.append((path.relative_to(ROOT).as_posix(), number, text))
    return sites


def test_every_low_level_write_is_reviewed() -> None:
    """A new raw write fails until it is routed through the guard or reviewed here."""
    sites = _write_sites()
    unreviewed = [site for site in sites if (site[0], site[2]) not in ALLOWLIST]
    assert unreviewed == []
    stale = set(ALLOWLIST) - {(path, text) for path, _, text in sites}
    assert stale == set()


def test_guarded_sites_call_the_guard_in_their_function() -> None:
    """Allowlisted 'guarded' sites really check the destination before writing."""
    for (relative, text), reason in ALLOWLIST.items():
        if reason != GUARDED:
            continue
        lines = (ROOT / relative).read_text(encoding="utf-8").splitlines()
        index = next(number for number, line in enumerate(lines) if line.strip() == text)
        start = max(
            number for number in range(index + 1) if lines[number].lstrip().startswith("def ")
        )
        assert any("require_not_merge_owned(" in line for line in lines[start:index]), relative


@pytest.mark.parametrize(
    "script",
    [
        "scripts/08_verification/audit_figure_sources.py",
        "scripts/08_verification/audit_pdf_glyphs.py",
    ],
)
def test_audit_reports_cannot_overwrite_a_published_table(script, tmp_path) -> None:
    """Given a published table (or a symlink to it) as --output, the audits refuse."""
    module = load_runner(script)
    published = TABLES / "forest_hr_ci.csv"
    before = published.read_bytes() if published.is_file() else None
    alias = tmp_path / "alias"
    alias.symlink_to(TABLES, target_is_directory=True)
    for output in (published, alias / "forest_hr_ci.csv"):
        with pytest.raises(ValueError, match="merged publication table"):
            module.write_report(output, {"status": "pass"})
    if before is not None:
        assert published.read_bytes() == before
    module.write_report(tmp_path / "audit.json", {"status": "pass"})
    assert Path(tmp_path / "audit.json").read_text(encoding="utf-8").startswith("{")


@pytest.mark.parametrize(
    "script",
    [
        "scripts/08_verification/audit_figure_sources.py",
        "scripts/08_verification/audit_pdf_glyphs.py",
    ],
)
def test_audit_reports_accept_a_relative_output(script, tmp_path, monkeypatch) -> None:
    """The Makefile passes a relative --output; it is resolved before publication."""
    module = load_runner(script)
    monkeypatch.chdir(tmp_path)
    module.write_report(Path("audit.json"), {"status": "pass"})
    assert (tmp_path / "audit.json").is_file()
