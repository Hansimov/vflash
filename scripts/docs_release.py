"""Identify the package version and source revision served by this documentation build."""

import json
import os
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    revision = (
        os.environ.get("GITHUB_SHA")
        or subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    )
    marker = {
        "package": project["name"],
        "version": project["version"],
        "revision": revision or None,
    }
    target = ROOT / "docs/.vitepress/dist/release.json"
    target.write_text(json.dumps(marker, indent=2) + "\n")


if __name__ == "__main__":
    main()
