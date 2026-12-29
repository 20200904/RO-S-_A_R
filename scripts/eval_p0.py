"""P0 (classical depth baseline) on the human-detection dataset, simulated Franka Panda (MuJoCo).

  default : search configs/perception.yaml P0.grid on VAL, pick the setting with the best pooled
            IoU, set the "human present" rule on val (false-present-rate target), time it on CPU,
            save results/perception_P0_val.json and a val failure sheet.
  --final : score test and test_hard ONCE with the setting chosen on val
            (results/perception_P0_final.json; refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from perception.data import HumanData  # noqa: E402
from perception.failures import failure_sheet  # noqa: E402
from perception.metrics import Records, pooled_iou, present_threshold, summarise  # noqa: E402
from perception.p0_depth import P0Renderer, detect, detect_grid, param_grid  # noqa: E402
from sim.scene import build_scene, load_config  # noqa: E402

RESULTS = ROOT / "results"
Q = [f"q_reported_{i}" for i in range(7)]


def calibrated_pose(e: dict):
    """The camera pose the system believes: the calibrated pose. In the M2 data the camera was
    calibrated as mounted (calibrated = true pose); test_shift_camera bumps it afterwards."""
    h = e["human"]
    return h.get("calib_cam_pos", h["true_cam_pos"]), h.get("calib_cam_quat", h["true_cam_quat"])


class P0Runner:
    def __init__(self, hd: HumanData):
        self.hd = hd
        h = dict(hd.manifest["configs"]["human"])
        h["enabled"] = True
        self.cam_cfg, self.noise_k = h["safety_camera"], h["safety_camera"]["noise_k"]
        self.R = P0Renderer(build_scene(human_cfg=h), self.cam_cfg)

    def episode(self, e: dict):
        """Yields (frame index, depth, background, robot depth) for one episode."""
        self.R.set_camera(*calibrated_pose(e))
        bg = self.R.background()
        f = self.hd.load_frames(e["id"])
        q = pd.read_parquet(self.hd.path(e["id"], ".parquet"), columns=Q).to_numpy()
        return f, bg, [self.R.robot(q[r]) for r in f["row"]]


def score(run: P0Runner, eps: list[dict], params: list[dict] | None, grid: dict | None, close_px: int) -> tuple[Records, list]:
    """Per-frame counts for every setting (masks are never stored)."""
    rec, settings = None, params
    for i, e in enumerate(eps):
        f, bg, rds = run.episode(e)
        gt = f["mask"].astype(bool)
        pp, ii, uu = [], [], []
        for k in range(len(f["row"])):
            if grid is not None:
                settings, m = detect_grid(f["depth"][k], bg, rds[k], grid, run.noise_k, close_px)
            else:
                m = np.stack([detect(f["depth"][k], bg, rds[k], p, run.noise_k, close_px) for p in params])
            m = m.reshape(len(m), -1)
            g = gt[k].ravel()
            pp.append(m.sum(1))
            ii.append(m[:, g].sum(1))
            uu.append(m.sum(1) + g.sum() - ii[-1])
        if rec is None:
            rec = Records(len(settings))
        rec.add_counts(e["id"], e["human_type"], f["gt_zone"], gt.reshape(len(gt), -1).sum(1), pp, ii, uu)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(eps)} episodes", flush=True)
    return rec, settings


def predict_fn(run: P0Runner, p: dict, close_px: int):
    def fn(e):
        f, bg, rds = run.episode(e)
        return f, np.stack([detect(f["depth"][k], bg, rds[k], p, run.noise_k, close_px) for k in range(len(rds))])
    return fn


def timing(run: P0Runner, e: dict, p: dict, close_px: int, cfg: dict) -> dict:
    """Batch 1 on this CPU: robot render from reported joints + detection, per frame."""
    run.R.set_camera(*calibrated_pose(e))
    bg = run.R.background()
    f = run.hd.load_frames(e["id"])
    q = pd.read_parquet(run.hd.path(e["id"], ".parquet"), columns=Q).to_numpy()
    n, tot, det = cfg["timing_frames"] + cfg["timing_warmup"], [], []
    for i in range(n):
        k = i % len(f["row"])
        t0 = time.perf_counter()
        rd = run.R.robot(q[f["row"][k]])
        t1 = time.perf_counter()
        detect(f["depth"][k], bg, rd, p, run.noise_k, close_px)
        t2 = time.perf_counter()
        if i >= cfg["timing_warmup"]:
            tot.append(t2 - t0)
            det.append(t2 - t1)
    return {"median_ms_per_frame": 1e3 * float(np.median(tot)), "median_ms_detection_only": 1e3 * float(np.median(det)),
            "median_ms_robot_render": 1e3 * float(np.median(np.array(tot) - np.array(det))),
            "frames": len(tot), "threads": cfg["timing_threads"], "batch": 1,
            "note": "robot depth rendered with OSMesa (CPU) from the reported joints, then detection"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["test", "test_hard", "test_shift_scene", "test_shift_camera",
                                                      "test_shift_depth"], help="with --final")
    a = ap.parse_args()
    cfg = load_config("perception.yaml")
    ev, pc = cfg["evaluation"], cfg["P0"]
    hd = HumanData(cfg)
    run = P0Runner(hd)
    t0 = time.time()
    if not a.final:
        rec, settings = score(run, hd.episodes("val"), None, pc["grid"], pc["close_px"])
        r = rec.arrays()
        iou = pooled_iou(r)
        s = int(np.argmax(iou))
        npx, fpr = present_threshold(r["pred_px"][:, s], r["gt_px"], ev["present_px_grid"], ev["present_fpr_target"])
        order = np.argsort(-iou)[:10]
        best = settings[s]
        out = {"model": "P0", "split": "val", "selection": "max pooled IoU over the grid; present rule by val false-present rate",
               "grid": pc["grid"], "close_px": pc["close_px"], "n_settings": len(settings), "chosen": best,
               "present_px": npx, "val_false_present_rate_at_rule": fpr,
               "top10": [{**settings[i], "pooled_iou": float(iou[i])} for i in order],
               "metrics": summarise(r, s, npx),
               "timing_cpu": timing(run, hd.episodes("val")[0], best, pc["close_px"], ev),
               "wall_s": time.time() - t0}
        (RESULTS / "perception_P0_val.json").write_text(json.dumps(out, indent=1) + "\n")
        failure_sheet(hd, hd.episodes("val"), predict_fn(run, best, pc["close_px"]),
                      RESULTS / "perception_P0_val_failures.png", "P0 (val): worst frame per H type")
        print(json.dumps({k: out[k] for k in ("chosen", "present_px", "val_false_present_rate_at_rule")}, indent=1))
        print(json.dumps(out["metrics"]["overall"], indent=1))
        return
    from perception.provenance import require_clean_commit, split_record, write_json_atomic
    from perception.quiet import require_quiet
    git = require_clean_commit()
    final = RESULTS / "perception_P0_final.json"
    v = json.loads((RESULTS / "perception_P0_val.json").read_text())
    files = {"checkpoint": None}     # classical: no trained weights; the setting chosen on val is recorded
    if final.exists():
        out = json.loads(final.read_text())
    else:      # timing measured again in the final run, on a quiet CPU (the val-run timing is not reported)
        q = require_quiet()
        out = {"model": "P0", "chosen_on_val": v["chosen"], "present_px": v["present_px"],
               "provenance": {**git, "model_files_sha256": files},
               "timing_cpu": {**timing(run, hd.episodes("val")[0], v["chosen"], pc["close_px"], ev), **q,
                              "episode": hd.episodes("val")[0]["id"]}}
        write_json_atomic(final, out)
    for split in a.splits:
        if split in out:      # scored once: a resumed run skips it and never re-scores
            print(f"{split}: already scored for P0, skipped", flush=True)
            continue
        print(f"P0 {split}: scoring", flush=True)
        rec, _ = score(run, hd.episodes(split), [v["chosen"]], None, pc["close_px"])
        out[split] = split_record(summarise(rec.arrays(), 0, v["present_px"]), git, files)
        write_json_atomic(final, out)          # the split counts as scored only once this succeeds
        print(f"P0 {split}: written to {final.name}", flush=True)
        failure_sheet(hd, hd.episodes(split), predict_fn(run, v["chosen"], pc["close_px"]),
                      RESULTS / f"perception_P0_{split}_failures.png", f"P0 ({split}): worst frame per H type")


if __name__ == "__main__":
    main()
