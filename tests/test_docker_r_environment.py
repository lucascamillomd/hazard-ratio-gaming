"""Contracts for the R container's identity and its dependency lock.

The image is the only place the R clocks run, so its identity has to be
reproducible: a digest-pinned base (the ``RELEASE_3_19`` tag is a moving pointer
within its release line) and a lockfile recording the R package versions the
build actually produced. These tests read files only and never invoke Docker,
so they run in CI where no daemon exists.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCKERFILE = ROOT / "docker/r/Dockerfile.r"
DIGEST_RECORD = ROOT / "docker/r/BASE_IMAGE_DIGEST"
RENV_LOCK = ROOT / "docker/r/renv.lock"
SNAPSHOT = ROOT / "docker/r/snapshot_renv.R"
DOCKERFILE_TEXT = DOCKERFILE.read_text(encoding="utf-8")

DIGEST_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")


def _digest_record() -> dict[str, str]:
    """Parse docker/r/BASE_IMAGE_DIGEST into a key/value mapping."""
    record = {}
    for line in DIGEST_RECORD.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, value = line.partition("=")
        record[key.strip()] = value.strip()
    return record


def test_base_image_is_pinned_by_digest_not_by_a_moving_tag():
    """FROM names the recorded immutable index digest, which resolves to both platforms."""
    from_lines = [line for line in DOCKERFILE_TEXT.splitlines() if line.strip().startswith("FROM ")]
    assert len(from_lines) == 1, from_lines
    reference = from_lines[0].split(maxsplit=1)[1].strip()
    assert "@sha256:" in reference, reference
    repository, digest = reference.split("@", 1)
    assert DIGEST_PATTERN.match(digest), digest
    record = _digest_record()
    assert repository == record["repository"]
    assert digest == record["index"]
    for key in ("index", "linux/amd64", "linux/arm64"):
        assert DIGEST_PATTERN.match(record[key]), key
    assert len({record["index"], record["linux/amd64"], record["linux/arm64"]}) == 3
    assert record["tag"] == "RELEASE_3_19"


def test_pinned_cran_versions_agree_with_the_lock():
    """A version pinned in the Dockerfile must equal the version in the lock."""
    lock = json.loads(RENV_LOCK.read_text(encoding="utf-8"))
    pinned = dict(
        re.findall(r'install_version\("([A-Za-z0-9.]+)",\s*version="([^"]+)"', DOCKERFILE_TEXT)
    )
    assert pinned, "no version-pinned CRAN installs found in the Dockerfile"
    for package, version in pinned.items():
        assert lock["Packages"][package]["Version"] == version, package


@pytest.mark.parametrize(
    "drift", ["missing from image", "version mismatch", "installed but not in lock"]
)
def test_verification_reports_every_drift_direction(drift):
    """The checker must fail on absent, changed and unrecorded packages alike."""
    source = SNAPSHOT.read_text(encoding="utf-8")
    assert drift in source
    assert 'quit(save="no", status=1)' in source


def _r_image_available() -> bool:
    """Report whether a Docker daemon with the pinned R image is reachable."""
    try:
        probe = subprocess.run(
            ["docker", "image", "inspect", "hrgaming-r:latest"],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _run_check(lock: dict[str, object], tmp_path: Path) -> subprocess.CompletedProcess[bytes]:
    """Run the real drift checker in the pinned image against ``lock``."""
    staged = tmp_path / "lock"
    staged.mkdir(exist_ok=True)
    (staged / "snapshot_renv.R").write_text(SNAPSHOT.read_text(encoding="utf-8"), encoding="utf-8")
    (staged / "renv.lock").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{staged}:/lock:ro",
            "hrgaming-r:latest",
            "Rscript",
            "/lock/snapshot_renv.R",
            "--check",
            "/lock/renv.lock",
        ],
        capture_output=True,
        timeout=600,
        check=False,
    )


@pytest.mark.skipif(not _r_image_available(), reason="needs a Docker daemon with hrgaming-r:latest")
@pytest.mark.parametrize("drift", ["version", "missing_from_image", "absent_from_lock"])
def test_the_drift_checker_actually_exits_non_zero_on_drift(drift, tmp_path):
    """Run the drift checker on a corrupted lockfile and require a non-zero exit.

    ``test_verification_reports_every_drift_direction`` reads snapshot_renv.R as
    text and asserts that three message fragments and the literal
    ``quit(status=1)`` appear somewhere in it. That test still passes if the
    comparison stops populating ``problems`` and the quit becomes unreachable, in
    which case the checker accepts every lockfile. This test corrupts a real
    lockfile in each direction and requires a non-zero process exit.

    It is skipped where no Docker daemon exists. CI runs the passing case through
    ``make test-r``, whose ``renv-check`` prerequisite is this same checker.
    """
    lock = json.loads(RENV_LOCK.read_text(encoding="utf-8"))
    if drift == "version":
        lock["Packages"]["BioAge"]["Version"] = "0.0.0-forged"
    elif drift == "missing_from_image":
        lock["Packages"]["notInstalledOnPurpose"] = {
            "Package": "notInstalledOnPurpose",
            "Version": "1.0.0",
            "Source": "Repository",
        }
    else:
        del lock["Packages"]["BioAge"]

    result = _run_check(lock, tmp_path)
    output = (result.stdout + result.stderr).decode()
    assert result.returncode != 0, f"the checker accepted {drift} drift:\n{output}"
    assert "renv-check FAILED" in output, output


@pytest.mark.skipif(not _r_image_available(), reason="needs a Docker daemon with hrgaming-r:latest")
def test_the_drift_checker_accepts_the_committed_lock(tmp_path):
    """The checker accepts the committed lock, so the failures above are not vacuous."""
    lock = json.loads(RENV_LOCK.read_text(encoding="utf-8"))
    result = _run_check(lock, tmp_path)
    output = (result.stdout + result.stderr).decode()
    assert result.returncode == 0, f"the committed lock no longer matches the image:\n{output}"
    assert "renv-check OK" in output, output
