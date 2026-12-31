"""Stage A of the M3 post-hoc analysis: per-frame predictions of the final models, with the
settings frozen in results/perception_<model>_final.json (simulated Franka Panda, MuJoCo).

Not a re-scoring: the final JSONs are only read. Each split's summary is recomputed from the dumped
frames and compared with the final JSON; any difference stops the analysis.

  .venv/bin/python scripts/posthoc_dump_predictions.py --model P0|P1|P1_jitter|P3
Writes runs/posthoc/<model>/<split>.npz (+ .json sidecar); resumable per split.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc_common import RUNS, ROOT, SPLITS, final_json, pack, provenance, write_json  # noqa: E402

import numpy as np  # noqa: E402

from perception.data import HumanData  # noqa: E402
from perception.metrics import Records, summarise  # noqa: E402
from sim.scene import load_config  # noqa: E402

CKPT = {"P1": "runs/perception/P1/best.pt", "P1_jitter": "runs/perception/P1_jitter/best.pt"}


def same(a, b, path="") -> list[str]:
    """Differences between two summaries (ints exact, floats to 1e-12)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += same(a.get(k), b.get(k), f"{path}.{k}")
        return out
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or abs(float(a) - float(b)) > 1e-12:
            return [f"{path}: {a} vs {b}"]
        return []
    return [] if a == b else [f"{path}: {a} vs {b}"]


def predictor(model: str, fin: dict):
    """Returns (masks(episode, frames) -> (F,H,W) bool, model-file hashes)."""
    import torch
    torch.set_num_threads(load_config("perception.yaml")["evaluation"]["timing_threads"])
    s = fin["chosen_on_val"]
    if model == "P0":
        from scripts.eval_p0 import P0Runner, detect
        hd = HumanData(load_config("perception.yaml"))
        run, close = P0Runner(hd), load_config("perception.yaml")["P0"]["close_px"]

        def masks(e, f):
            f2, bg, rds = run.episode(e)
            return np.stack([detect(f2["depth"][k], bg, rds[k], s, run.noise_k, close) for k in range(len(rds))])
        return masks, {"checkpoint": None}
    from scripts.eval_learned import P3Predictor, UNetPredictor
    pred = P3Predictor() if model == "P3" else UNetPredictor(ROOT / CKPT[model])
    files = {"pretrained_weights": pred.info["p3"]["sha256"]} if model == "P3" else \
        {"checkpoint": pred.info["checkpoint"]["sha256"]}
    return (lambda e, f: pred.masks(f, [s])[0]), files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["P0", "P1", "P1_jitter", "P3"])
    a = ap.parse_args()
    prov = provenance()                       # refuses if tracked files differ from the commit
    fin = final_json(a.model)
    masks_fn, files = predictor(a.model, fin)
    if files != fin["provenance"]["model_files_sha256"]:
        raise SystemExit(f"model files {files} differ from the final run's {fin['provenance']['model_files_sha256']}")
    hd = HumanData(load_config("perception.yaml"))
    out_dir = RUNS / a.model
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        side = out_dir / f"{split}.json"
        if side.exists() and json.loads(side.read_text()).get("consistent"):
            print(f"{a.model} {split}: already dumped, skipped", flush=True)
            continue
        t0 = time.time()
        rec = Records(1)
        cols = {k: [] for k in ("episode", "frame", "htype", "zone", "gt_px", "pred_px", "inter", "union")}
        packed = {}
        eps = hd.episodes(split)
        for i, e in enumerate(eps):
            f = hd.load_frames(e["id"])
            gt = f["mask"].astype(bool)
            m = masks_fn(e, f).astype(bool)
            rec.add(e["id"], e["human_type"], f["gt_zone"], gt, m[None])
            F = len(gt)
            g2, m2 = gt.reshape(F, -1), m.reshape(F, -1)
            cols["episode"] += [e["id"]] * F
            cols["frame"].append(np.arange(F))
            cols["htype"] += [e["human_type"]] * F
            cols["zone"].append(np.asarray(f["gt_zone"], np.int8))
            cols["gt_px"].append(g2.sum(1))
            cols["pred_px"].append(m2.sum(1))
            cols["inter"].append((g2 & m2).sum(1))
            cols["union"].append((g2 | m2).sum(1))
            packed[f"m_{e['id']}"] = pack(m)
            if (i + 1) % 10 == 0:
                print(f"  {a.model} {split}: {i + 1}/{len(eps)} episodes", flush=True)
        s = summarise(rec.arrays(), 0, fin["present_px"])
        ref = {k: v for k, v in fin[split].items() if k != "provenance"}
        diffs = same(s, ref)
        arrays = {k: (np.array(v) if isinstance(v[0], str) else np.concatenate(v)) for k, v in cols.items()}
        np.savez_compressed(out_dir / f"{split}.npz", **arrays, **packed,
                            shape=np.array(gt.shape[1:]), present_px=np.array(fin["present_px"]))
        write_json(side, {**prov, "model": a.model, "split": split, "chosen_on_val": fin["chosen_on_val"],
                          "present_px": fin["present_px"], "model_files_sha256": files,
                          "final_json_provenance": fin[split]["provenance"], "consistent": not diffs,
                          "differences": diffs[:50], "n_differences": len(diffs), "wall_s": time.time() - t0})
        if diffs:
            raise SystemExit(f"{a.model} {split}: dumped frames do not reproduce the final summary "
                             f"({len(diffs)} differences, e.g. {diffs[0]}); analysis stopped")
        print(f"{a.model} {split}: dumped, summary reproduced exactly ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
