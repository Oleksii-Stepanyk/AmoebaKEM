"""Run metadata (results/metadata.json) shared by run_stats and fix_report.

metadata.json is one JSON object with one section per tool, e.g.
    {"run_stats": {...}, "fix_report": {...}}
so the two tools can write into the same output directory without clobbering
each other.  Each section records the master seed, the key count, the exact
command line, package versions and the git commit the run was made from.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from importlib import metadata as importlib_metadata

PACKAGES = ("numpy", "scipy", "matplotlib", "pytest")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=_REPO, capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    """Package versions + git state of the code that is running right now."""
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    porcelain = _git("status", "--porcelain")
    return {
        "python": platform.python_version(),
        "packages": versions,
        "git_commit": _git("rev-parse", "HEAD"),
        # True when tracked/untracked changes exist, i.e. the commit hash alone
        # does NOT identify the code that ran.
        "git_dirty": None if porcelain is None else bool(porcelain),
    }


def check_not_overwriting(out_dir: str, filenames: list[str], overwrite: bool) -> None:
    """Refuse to clobber an earlier run's CSVs unless --overwrite was given."""
    existing = [f for f in filenames if os.path.exists(os.path.join(out_dir, f))]
    if existing and not overwrite:
        sys.exit(f"refusing to overwrite {', '.join(existing)} in {out_dir!r}: "
                 "pass a fresh --out directory (or --overwrite to replace them).")


def write_section(out_dir: str, tool: str, info: dict) -> str:
    """Merge `info` (plus environment + argv) into out_dir/metadata.json under `tool`."""
    path = os.path.join(out_dir, "metadata.json")
    data: dict = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    section = dict(info)
    section.setdefault("command", " ".join(sys.argv))
    section.update(environment())
    data[tool] = section
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    return path
