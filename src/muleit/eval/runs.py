"""Run IDs, so every published number can be traced to the code that made it."""

import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def start_run(kind: str) -> dict:
    """Describe a run that is about to start. Call it before doing the work."""
    commit = _git("rev-parse", "HEAD")
    return {
        "run_id": f"{kind}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{commit[:7]}",
        "commit": commit,
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
    }


def save_run(folder: Path, record: dict) -> Path:
    """Save a finished run. Never overwrites an earlier one."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['run_id']}.json"
    with path.open("x") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    return path


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()
