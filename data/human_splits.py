"""Episode-level splits for the human-detection dataset (simulated Franka Panda, MuJoCo).

Computed from configs/human_dataset.yaml alone, so they are fixed before any data are generated
or any model is trained.
  * train / val / test: the `main` episodes, stratified by H type (fixed seed).
  * test_hard: every `hard` episode (randomisation outside the training ranges).

  .venv/bin/python data/human_splits.py        # writes data/human_splits.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.human import HUMAN_TYPES  # noqa: E402
from sim.scene import load_config  # noqa: E402

SPLITS = ("train", "val", "test", "test_hard")
SPLITS_PATH = ROOT / "data" / "human_splits.json"


def human_episode_plan(cfg: dict) -> list[dict]:
    """Every episode of the dataset: id, H type, domain (main/hard) and global seed index."""
    out = []
    for domain in ("main", "hard"):
        for h, kind in enumerate(HUMAN_TYPES):
            n = cfg["counts"][domain].get(kind, 0)
            if n > 1000:
                raise ValueError("at most 1000 episodes per type (index blocks)")
            for j in range(n):
                tag = f"{kind}_{j:03d}" if domain == "main" else f"{kind}_hard_{j:03d}"
                out.append({"id": tag, "human_type": kind, "domain": domain,
                            "index": cfg["index_base"][domain] + 1000 * h + j})
    return out


def make_human_splits(cfg: dict) -> dict:
    sc, plan = cfg["splits"], human_episode_plan(cfg)
    out: dict = {k: [] for k in SPLITS}
    for h, kind in enumerate(HUMAN_TYPES):
        rng = np.random.default_rng([sc["seed"], h])        # own stream: independent of other counts
        ids = [e["id"] for e in plan if e["domain"] == "main" and e["human_type"] == kind]
        ids = [ids[i] for i in rng.permutation(len(ids))]
        n_tr, n_va = int(round(sc["train"] * len(ids))), int(round(sc["val"] * len(ids)))
        out["train"] += ids[:n_tr]
        out["val"] += ids[n_tr:n_tr + n_va]
        out["test"] += ids[n_tr + n_va:]
    out["test_hard"] = [e["id"] for e in plan if e["domain"] == "hard"]
    out = {k: sorted(v) for k, v in out.items()}
    flat = [i for v in out.values() for i in v]
    if len(flat) != len(set(flat)) or set(flat) != {e["id"] for e in plan}:
        raise AssertionError("splits overlap or miss episodes")
    return out


def main() -> None:
    cfg = load_config("human_dataset.yaml")
    s = make_human_splits(cfg)
    SPLITS_PATH.write_text(json.dumps(
        {"description": "episode-level splits, human-detection dataset, simulated Franka Panda (MuJoCo)",
         "config": cfg["splits"], "counts": cfg["counts"], "splits": s}, indent=1) + "\n")
    print({k: len(v) for k, v in s.items()}, "->", SPLITS_PATH)


if __name__ == "__main__":
    main()
