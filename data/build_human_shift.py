"""Generate the distribution-shift test splits (configs/human_shift.yaml) for the human safety
layer, simulated Franka Panda (MuJoCo). Same episode format, resume and hashing as
data/build_human_dataset.py, in its own folder and manifest; the M2 dataset is not touched.

  .venv/bin/python data/build_human_shift.py [--jobs 2] [--only shift_scene shift_camera ...]
      writes data/human_shift_splits.json (from the config alone) and, when all requested
      splits are built, data/human_shift_manifest.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.build_human_dataset import build_episodes  # noqa: E402
from sim.human import HUMAN_TYPES  # noqa: E402
from sim.scene import GROUP_CLUTTER, load_config  # noqa: E402

MANIFEST = ROOT / "data" / "human_shift_manifest.json"
SPLITS = ROOT / "data" / "human_shift_splits.json"


def shift_plan(cfg: dict, domains=None) -> list[dict]:
    out = []
    for dom in domains or cfg["shifts"]:
        tag = dom.split("_", 1)[1]
        for h, kind in enumerate(HUMAN_TYPES):
            for j in range(cfg["counts"].get(kind, 0)):
                out.append({"id": f"{kind}_{tag}_{j:03d}", "human_type": kind, "domain": dom,
                            "index": cfg["index_base"][dom] + 1000 * h + j})
    return out


def shift_configs(human: dict, cfg: dict) -> dict:
    """The training (main) human config, with the layer on, clutter slots and the clutter group
    visible to the safety camera. Clutter is parked out of view unless the split moves it in."""
    c = copy.deepcopy(human)
    c["enabled"] = True
    c["clutter_slots"] = cfg["shifts"]["shift_scene"]["boxes"][1]
    c["safety_camera"]["visible_groups"] = sorted(set(c["safety_camera"]["visible_groups"]) | {GROUP_CLUTTER})
    return {"base": c, **{d: c for d in cfg["shifts"]}}


def write_splits(cfg: dict) -> dict:
    s = {cfg["splits"][d]: sorted(e["id"] for e in shift_plan(cfg, [d])) for d in cfg["shifts"]}
    SPLITS.write_text(json.dumps({"description": "distribution-shift test splits, simulated Franka Panda (MuJoCo)",
                                  "counts": cfg["counts"], "splits": s}, indent=1) + "\n")
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", nargs="+", default=None, help="shift domains to build (default: all)")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--rebuild-stale", action="store_true")
    a = ap.parse_args()
    cfg = load_config("human_shift.yaml")
    write_splits(cfg)
    human = load_config("human.yaml")
    doms = a.only or list(cfg["shifts"])
    manifest = a.manifest or (MANIFEST if a.only is None else ROOT / "data" / f"human_shift_manifest_{'_'.join(doms)}.json")
    build_episodes(shift_plan(cfg, doms), shift_configs(human, cfg), cfg["shifts"], "base",
                   cfg["seed"], {"human_shift": cfg, "human": human},
                   "Distribution-shift test episodes (human safety layer), simulated Franka Panda (MuJoCo)",
                   ROOT / cfg["out_dir"], manifest, a.jobs, rebuild_stale=a.rebuild_stale)
