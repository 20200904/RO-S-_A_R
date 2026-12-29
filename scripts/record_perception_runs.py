"""Record the trained perception runs (checkpoints are git-ignored) in results/perception_runs.json:
file hashes, how the run's config differs from configs/perception.yaml, and its training curve
summary. Simulated Franka Panda (MuJoCo) human-detection models.

  .venv/bin/python scripts/record_perception_runs.py [--expect P1_jitter/best.pt=<sha256> ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.scene import load_config  # noqa: E402

RUNS = {  # name -> folder under train.run_dir, and status
    "P1": ("P1", "official: fixed loader (persistent_workers=False), colour_jitter 0.0"),
    "P1_jitter": ("P1_jitter", "ablation: fixed loader, colour_jitter 0.25 (set a priori)"),
    "P1_buggy_loader": ("P1_buggy_loader", "superseded: workers did not reshuffle per epoch; not scored on test"),
}
FILES = ("best.pt", "last.pt", "curves.json", "norm.json")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def config_diff(a: dict, b: dict, prefix: str = "") -> dict:
    out = {}
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if isinstance(x, dict) and isinstance(y, dict):
            out.update(config_diff(x, y, prefix + k + "."))
        elif x != y:
            out[prefix + k] = {"run": x, "repo": y}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", nargs="*", default=[], help="RUN/FILE=SHA256 to check, e.g. from the Colab log")
    a = ap.parse_args()
    cfg = load_config("perception.yaml")
    base = ROOT / cfg["train"]["run_dir"]
    expect = dict(x.split("=", 1) for x in a.expect)
    out, bad = {}, []
    for name, (folder, status) in RUNS.items():
        d = base / folder
        if not (d / "best.pt").exists():
            out[name] = {"status": status, "present": False}
            continue
        files = {f: sha(d / f) for f in FILES if (d / f).exists()}
        for k, v in expect.items():
            run, f = k.split("/", 1)
            if run == name and files.get(f) != v:
                bad.append(f"{k}: expected {v}, found {files.get(f)}")
        c = json.loads((d / "curves.json").read_text())
        rows = c.get("curves") or c.get("rows")
        best = max(rows, key=lambda r: r["val_pooled_iou@0.5"])
        out[name] = {"status": status, "present": True, "folder": str(d.relative_to(ROOT)), "sha256": files,
                     "device": c.get("device"), "params": c.get("params"), "epochs": len(rows),
                     "train_minutes": sum(r["epoch_s"] for r in rows) / 60,
                     "best_epoch": best["epoch"], "best_val_pooled_iou@0.5": best["val_pooled_iou@0.5"],
                     "config_differs_from_repo": config_diff(c["config"], cfg)}
    p = [x for x in out.values() if x.get("present")]
    norms = {x["sha256"].get("norm.json") for x in p}
    res = {"runs": out, "norm_json_identical_across_runs": len(norms) == 1, "expected_hashes_checked": sorted(expect),
           "hash_mismatches": bad}
    (ROOT / "results" / "perception_runs.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    if bad:
        raise SystemExit("hash mismatch")


if __name__ == "__main__":
    main()
