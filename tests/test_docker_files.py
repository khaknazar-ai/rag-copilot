"""Every file the Dockerfile copies must exist in the repository."""

import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def copied_paths() -> list[str]:
    paths = []
    for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        if line.startswith("COPY "):
            paths.extend(line.split()[1:-1])
    return paths


@pytest.mark.parametrize("path", copied_paths())
def test_copied_path_is_tracked_by_git(path):
    result = subprocess.run(
        ["git", "ls-files", "--", path], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip(), f"{path} is copied by the Dockerfile but is not in git"
