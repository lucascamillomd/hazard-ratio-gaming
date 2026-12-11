"""Compare SVGs allowing only matplotlib's path-serializer whitespace delta.

`git diff --ignore-all-space` is unsafe here because it also ignores whitespace
inside rendered <text>, so a change from `Age blend` to `Ageblend` would read as
clean. These figures carry real labels, so that exemption could hide a visible change.

The comparison normalizes only trailing whitespace on lines inside a `d="..."`
attribute. Everything else must match exactly.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

# The pattern needs the lookbehind. A bare `d="..."` pattern also matches attributes
# whose names end in d (`id="..."`, `stroke-dasharray`), so an id that differs only
# in trailing whitespace would pass unreported. These figures set meaningful gids
# (e.g. "legend:age_stratum"), so that would be a real false pass.
_D_ATTR = re.compile(r'(?<![a-zA-Z-])d="([^"]*)"', re.DOTALL)


def _normalize_path_data(svg: str) -> str:
    """Strip trailing spaces from each line inside every d="..." attribute only."""

    def _strip(match: re.Match[str]) -> str:
        data = "\n".join(line.rstrip() for line in match.group(1).split("\n"))
        return f'd="{data}"'

    return _D_ATTR.sub(_strip, svg)


def svg_differs_semantically(old: str, new: str) -> bool:
    """Return True if the two SVGs differ by anything but path-data trailing space."""
    return _normalize_path_data(old) != _normalize_path_data(new)


def main() -> int:
    """Prove every changed SVG differs only by path-data trailing whitespace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/figures", type=Path)
    parser.add_argument("--expect-changed", type=int, default=None)
    args = parser.parse_args()

    changed = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--", str(args.results)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()

    non_svg = [name for name in changed if not name.endswith(".svg")]
    if non_svg:
        print(f"FAIL: {len(non_svg)} non-SVG file(s) changed:")
        for name in non_svg:
            print(f"  {name}")
        return 1

    semantic = []
    for name in changed:
        old = subprocess.run(
            ["git", "show", f"HEAD:{name}"], capture_output=True, text=True, check=True
        ).stdout
        if svg_differs_semantically(old, Path(name).read_text()):
            semantic.append(name)

    if semantic:
        print(f"FAIL: {len(semantic)} SVG(s) differ semantically, not just in path whitespace:")
        for name in semantic:
            print(f"  {name}")
        return 1

    if args.expect_changed is not None and len(changed) != args.expect_changed:
        print(f"FAIL: expected {args.expect_changed} changed SVGs, found {len(changed)}")
        return 1

    print(f"OK: {len(changed)} SVGs differ only by path-data trailing whitespace.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
