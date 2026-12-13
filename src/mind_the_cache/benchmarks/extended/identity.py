"""Record the checkout when available. The source digests also cover installed wheels."""

import subprocess
from pathlib import Path


def revision(root):
    if not (Path(root).parents[1] / ".git").exists():
        return None
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
