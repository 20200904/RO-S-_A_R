"""Provenance and safe writes for the once-only final scoring (scripts/eval_p0.py, eval_learned.py)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALL_FINAL_SPLITS = ("test", "test_hard", "test_shift_scene", "test_shift_camera", "test_shift_depth")


def git_state() -> dict:
    """Commit of the code that scores (read-only git). Tracked files must be unchanged, so the
    commit identifies the code exactly; untracked results files do not matter."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    return {"git_commit": commit, "tracked_files_modified": bool(dirty)}


def require_clean_commit() -> dict:
    g = git_state()
    if g["tracked_files_modified"]:
        raise SystemExit("tracked files differ from the commit: commit first, so the results name the exact code")
    return g


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json_atomic(path: Path, obj: dict) -> None:
    """Write to a temporary file, flush to disk, then rename: the file is either the old or the new
    version, never half-written."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def split_record(summary: dict, git: dict, model_files: dict) -> dict:
    return {**summary, "provenance": {**git, "model_files_sha256": model_files,
                                      "scored_at": time.strftime("%Y-%m-%d %H:%M:%S")}}
