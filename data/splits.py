"""Episode-level splits (never by timestep) for the simulated Franka Panda (MuJoCo) dataset.

  * test_heldout_pos: episodes whose hole offset lies in a held-out region; never in train/val.
  * standard: remaining episodes, train/val/test stratified by fault type (fixed seed).
  * lofo/<F>: leave-one-fault-type-out. train/val = standard train/val without F;
              test = standard test plus every non-held-out F episode from train/val.
Writes data/splits.json including the nominal minutes per split (N0 episodes plus the
pre-onset part of faulty episodes).

  .venv/bin/python data/splits.py [--manifest data/manifest.json] [--out data/splits.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.faults import ALL_TYPES  # noqa: E402


def in_heldout(ep: dict, region: dict) -> bool:
    dx, dy = ep["hole_offset_xy"]
    return dx > region["dx_min"] and dy > region["dy_min"]


def split_summary(ids: list[str], by_id: dict) -> dict:
    eps = [by_id[i] for i in ids]
    counts = {k: sum(e["fault_type"] == k for e in eps) for k in ALL_TYPES}
    return {"n_episodes": len(eps), "per_type": {k: v for k, v in counts.items() if v},
            "nominal_minutes": sum(e["nominal_seconds"] for e in eps) / 60.0,
            "nominal_minutes_N0_only": sum(e["nominal_seconds"] for e in eps if e["fault_type"] == "N0") / 60.0}


def make_splits(manifest: dict, cfg: dict) -> dict:
    eps = manifest["episodes"]
    by_id = {e["id"]: e for e in eps}
    sc = cfg["splits"]
    rng = np.random.default_rng(sc["seed"])
    held = sorted(e["id"] for e in eps if in_heldout(e, sc["heldout_region"]))
    held_set = set(held)
    std = {"train": [], "val": [], "test": []}
    for kind in ALL_TYPES:
        ids = sorted(e["id"] for e in eps if e["fault_type"] == kind and e["id"] not in held_set)
        ids = [ids[i] for i in rng.permutation(len(ids))]
        n_tr, n_va = int(round(sc["train"] * len(ids))), int(round(sc["val"] * len(ids)))
        std["train"] += ids[:n_tr]
        std["val"] += ids[n_tr:n_tr + n_va]
        std["test"] += ids[n_tr + n_va:]
    std = {k: sorted(v) for k, v in std.items()}
    lofo = {}
    for kind in ALL_TYPES[1:]:
        f = {i for i in by_id if by_id[i]["fault_type"] == kind}
        lofo[kind] = {"train": [i for i in std["train"] if i not in f],
                      "val": [i for i in std["val"] if i not in f],
                      "test": sorted(set(std["test"]) | {i for i in std["train"] + std["val"] if i in f})}
    summary = {name: split_summary(ids, by_id) for name, ids in
               [("train", std["train"]), ("val", std["val"]), ("test", std["test"]), ("test_heldout_pos", held)]}
    return {"description": "episode-level splits, simulated Franka Panda (MuJoCo) dataset",
            "dataset_sha256": manifest["dataset_sha256"], "config": sc,
            "standard": std, "test_heldout_pos": held, "lofo": lofo, "summary": summary}


def check_no_leakage(splits: dict) -> None:
    sets = [("standard", splits["standard"] | {"test_heldout_pos": splits["test_heldout_pos"]})]
    sets += [(f"lofo/{k}", v | {"test_heldout_pos": splits["test_heldout_pos"]}) for k, v in splits["lofo"].items()]
    for name, s in sets:
        seen: dict = {}
        for part, ids in s.items():
            assert len(ids) == len(set(ids)), f"{name}/{part} has duplicates"
            for i in ids:
                assert i not in seen, f"{i} in both {seen[i]} and {part} of {name}"
                seen[i] = part


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "splits.json")
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(ROOT / "configs" / "dataset.yaml"))
    s = make_splits(json.loads(a.manifest.read_text()), cfg)
    check_no_leakage(s)
    a.out.write_text(json.dumps(s, indent=1))
    print("no episode ID appears in two splits of any split set")
    print(json.dumps(s["summary"], indent=1))
