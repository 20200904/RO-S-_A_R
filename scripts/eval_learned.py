"""Evaluate a learned segmenter on the human-detection dataset (simulated Franka Panda, MuJoCo),
the same way as P0 (scripts/eval_p0.py):
  P1 / P2 : trained U-Net checkpoint (RGB / RGB-D)
  P3      : COCO-pretrained person segmenter, zero-shot (perception/p3_coco.py)

  default : VAL only. Setting (probability threshold; for P3 also the input scale) = best pooled
            IoU; "human present" rule by the val false-present-rate target; CPU timing (batch 1);
            results/perception_<name>_val.json and a val failure sheet.
  --final : score the test splits ONCE with the setting chosen on val
            (results/perception_<name>_final.json; refuses to overwrite).

  .venv/bin/python scripts/eval_learned.py --model P1 [--ckpt runs/perception/P1/best.pt] [--tag _jitter] [--final]
  .venv/bin/python scripts/eval_learned.py --model P3 [--final]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from perception.data import HumanData, resolve, to_input  # noqa: E402
from perception.failures import failure_sheet  # noqa: E402
from perception.metrics import Records, pooled_iou, present_threshold, summarise  # noqa: E402
from perception.models import build, n_params  # noqa: E402
from perception.provenance import ALL_FINAL_SPLITS  # noqa: E402
from sim.scene import load_config  # noqa: E402

RESULTS = ROOT / "results"
FINAL_SPLITS = ("test", "test_hard")


class UNetPredictor:
    def __init__(self, ckpt: Path):
        s = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.model = build(s["cfg"])
        self.model.load_state_dict(s["state_dict"])
        self.model.eval()
        self.norm, self.rgbd = s["norm"], s["cfg"]["in_channels"] == 4
        self.info = {"checkpoint": {"path": str(ckpt.relative_to(ROOT) if ckpt.is_relative_to(ROOT) else ckpt),
                                    "epoch": s["epoch"], "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                                    "train_row": s["row"], "params": n_params(self.model)}}

    @torch.no_grad()
    def prob(self, f: dict, sl=slice(None), batch: int = 77) -> np.ndarray:
        x = to_input(f["rgb"][sl], f["depth"][sl] if self.rgbd else None, self.norm)
        return np.concatenate([torch.sigmoid(self.model(torch.from_numpy(x[i:i + batch])))[:, 0].numpy()
                               for i in range(0, len(x), batch)])

    def settings(self, ev, cfg):
        return [{"prob_threshold": t} for t in ev["prob_threshold_grid"]]

    def masks(self, f, settings, sl=slice(None)) -> np.ndarray:
        p = self.prob(f, sl)
        return np.stack([p > s["prob_threshold"] for s in settings])


class P3Predictor:
    def __init__(self):
        from perception.p3_coco import P3
        self.p3 = P3()
        self.info = {"p3": self.p3.meta}

    def settings(self, ev, cfg):
        grid = cfg["P3"].get("prob_threshold_grid", ev["prob_threshold_grid"])
        return [{"scale": s, "prob_threshold": t} for s, t in itertools.product(cfg["P3"]["scale_grid"], grid)]

    def masks(self, f, settings, sl=slice(None)) -> np.ndarray:
        out, cache = [], {}
        for s in settings:
            if s["scale"] not in cache:
                cache[s["scale"]] = self.p3.person_prob(f["rgb"][sl], s["scale"])
            out.append(cache[s["scale"]] > s["prob_threshold"])
        return np.stack(out)


def score(pred, hd, eps, settings) -> Records:
    rec = Records(len(settings))
    for i, e in enumerate(eps):
        f = hd.load_frames(e["id"])
        rec.add(e["id"], e["human_type"], f["gt_zone"], f["mask"].astype(bool), pred.masks(f, settings))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(eps)} episodes", flush=True)
    return rec


def timing(pred, hd, e, setting, ev) -> dict:
    """Batch 1 on this CPU: preprocessing + forward + threshold, per frame."""
    torch.set_num_threads(ev["timing_threads"])
    f = hd.load_frames(e["id"])
    ts = []
    for i in range(ev["timing_frames"] + ev["timing_warmup"]):
        k = i % len(f["rgb"])
        t0 = time.perf_counter()
        pred.masks(f, [setting], slice(k, k + 1))
        if i >= ev["timing_warmup"]:
            ts.append(time.perf_counter() - t0)
    return {"median_ms_per_frame": 1e3 * float(np.median(ts)), "p90_ms_per_frame": 1e3 * float(np.percentile(ts, 90)),
            "frames": len(ts), "threads": torch.get_num_threads(), "batch": 1, "torch": torch.__version__}


def predict_fn(pred, hd, setting):
    return lambda e: (lambda f: (f, pred.masks(f, [setting])[0]))(hd.load_frames(e["id"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="P1", choices=["P1", "P2", "P3"])
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--tag", default="", help="suffix for result files, e.g. _jitter")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--splits", nargs="+", default=list(ALL_FINAL_SPLITS), help="with --final")
    a = ap.parse_args()
    cfg = load_config("perception.yaml")
    ev = cfg["evaluation"]
    torch.set_num_threads(ev["timing_threads"])
    if a.model == "P3":
        pred = P3Predictor()
    else:
        pred = UNetPredictor(a.ckpt or resolve(cfg["train"]["run_dir"]) / a.model / "best.pt")
    name = a.model + a.tag
    hd = HumanData(cfg)
    t0 = time.time()
    if not a.final:
        settings = pred.settings(ev, cfg)
        r = score(pred, hd, hd.episodes("val"), settings).arrays()
        iou = pooled_iou(r)
        s = int(np.argmax(iou))
        npx, fpr = present_threshold(r["pred_px"][:, s], r["gt_px"], ev["present_px_grid"], ev["present_fpr_target"])
        out = {"model": name, "split": "val", **pred.info,
               "selection": "setting = max val pooled IoU; present rule by val false-present rate",
               "settings": [{**st, "pooled_iou": float(iou[i])} for i, st in enumerate(settings)],
               "chosen": settings[s], "prob_threshold": settings[s]["prob_threshold"],
               "present_px": npx, "val_false_present_rate_at_rule": fpr, "metrics": summarise(r, s, npx)}
        out["timing_cpu"] = timing(pred, hd, hd.episodes("val")[0], settings[s], ev)
        out["wall_s"] = time.time() - t0
        (RESULTS / f"perception_{name}_val.json").write_text(json.dumps(out, indent=1) + "\n")
        failure_sheet(hd, hd.episodes("val"), predict_fn(pred, hd, settings[s]),
                      RESULTS / f"perception_{name}_val_failures.png", f"{name} (val): worst frame per H type")
        print(json.dumps({k: out[k] for k in ("chosen", "present_px", "val_false_present_rate_at_rule")}))
        print(json.dumps(out["metrics"]["overall"], indent=1))
        return
    from perception.provenance import require_clean_commit, split_record, write_json_atomic
    from perception.quiet import require_quiet
    git = require_clean_commit()
    v = json.loads((RESULTS / f"perception_{name}_val.json").read_text())
    if "checkpoint" in v and v["checkpoint"]["sha256"] != pred.info["checkpoint"]["sha256"]:
        raise SystemExit("checkpoint differs from the one evaluated on val")
    files = {"checkpoint": pred.info["checkpoint"]["sha256"]} if "checkpoint" in pred.info else \
        {"pretrained_weights": pred.info["p3"]["sha256"]}
    final = RESULTS / f"perception_{name}_final.json"
    if final.exists():
        out = json.loads(final.read_text())
        if out["provenance"]["model_files_sha256"] != files:
            raise SystemExit("model files differ from those of the splits already scored")
    else:      # timing measured again in the final run, on a quiet CPU (the val-run timing is not reported)
        q = require_quiet()
        e0 = hd.episodes("val")[0]
        out = {"model": name, **pred.info, "chosen_on_val": v["chosen"], "present_px": v["present_px"],
               "provenance": {**git, "model_files_sha256": files},
               "timing_cpu": {**timing(pred, hd, e0, v["chosen"], ev), **q, "episode": e0["id"]}}
        write_json_atomic(final, out)
    for split in a.splits:
        if split in out:      # scored once: a resumed run skips it and never re-scores
            print(f"{split}: already scored for {name}, skipped", flush=True)
            continue
        print(f"{name} {split}: scoring", flush=True)
        r = score(pred, hd, hd.episodes(split), [v["chosen"]]).arrays()
        out[split] = split_record(summarise(r, 0, v["present_px"]), git, files)
        write_json_atomic(final, out)          # the split counts as scored only once this succeeds
        print(f"{name} {split}: written to {final.name}", flush=True)
        failure_sheet(hd, hd.episodes(split), predict_fn(pred, hd, v["chosen"]),
                      RESULTS / f"perception_{name}_{split}_failures.png", f"{name} ({split}): worst frame per H type")


if __name__ == "__main__":
    main()
