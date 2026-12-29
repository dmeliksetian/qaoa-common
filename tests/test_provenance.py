"""provenance(): version from the checkout, git commit and dirty flag."""
import subprocess
import tomllib
from pathlib import Path

from qaoa_common import provenance
from qaoa_common.provenance import PACKAGE_DIR


def test_version_comes_from_the_checkout_pyproject():
    p = provenance()
    pyproject = PACKAGE_DIR.parent / "pyproject.toml"
    if pyproject.exists():
        want = tomllib.loads(pyproject.read_text())["project"]["version"]
        assert p["version"] == want and p["version_source"] == "pyproject"
    else:
        assert p["version_source"] in ("metadata", None)


def test_commit_and_dirty_match_git():
    p = provenance()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        assert p["commit"] is None and p["dirty"] is None
        return
    assert p["commit"] == head and isinstance(p["dirty"], bool)
