"""
Which qaoa-common produced a result: version, git commit and uncommitted changes.

The installed metadata of an editable install keeps the version it was installed
at (0.3.0 here until a reinstall, while the code was 0.5.0), so the version is
read from the checkout's pyproject.toml when the package runs from a source
checkout, and from the metadata otherwise. The commit and the dirty flag come
from git when the package directory is inside a repository.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent


def _checkout_version() -> str | None:
    pyproject = PACKAGE_DIR.parent / "pyproject.toml"
    if not pyproject.exists():
        return None
    import tomllib
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    if data.get("project", {}).get("name") != "qaoa-common":
        return None
    return data["project"].get("version")


def _git(*args) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=PACKAGE_DIR, capture_output=True, text=True,
                             check=True, timeout=10)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def provenance() -> dict:
    """{'version', 'version_source', 'commit', 'dirty'} of the running qaoa-common.
    commit and dirty are None outside a git checkout; dirty ignores untracked files."""
    version, source = _checkout_version(), "pyproject"
    if version is None:
        from importlib.metadata import PackageNotFoundError, version as meta_version
        try:
            version, source = meta_version("qaoa-common"), "metadata"
        except PackageNotFoundError:
            version, source = None, None
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no") if commit else None
    return dict(version=version, version_source=source, commit=commit,
                dirty=None if status is None else bool(status))
