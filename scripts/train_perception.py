"""Train P1 (RGB) or P2 (RGB-D) U-Net on the human-detection dataset (simulated Franka Panda,
MuJoCo). Same code on CPU and on a Colab GPU:

  .venv/bin/python scripts/train_perception.py --model P1 [--device cpu|cuda] [--data-root DIR]
      [--verify] [--smoke N]

--verify recomputes the dataset SHA-256 against the manifest before training (use on Colab).
--smoke N runs N training batches and one short val pass only (pipeline check, nothing kept).
Training streams episodes (FrameStream); validation (pooled IoU at threshold 0.5) after every
epoch; the best checkpoint by val IoU, the last checkpoint and curves.json go to
<run_dir>/<model>/ (not committed). Only the train split is used for fitting and normalisation
statistics; only val for checkpoint selection.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from perception.data import FrameStream, HumanData, norm_stats, resolve  # noqa: E402
from perception.models import build, n_params, seg_loss  # noqa: E402


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def val_iou(model, loader, device) -> dict:
    model.eval()
    inter = union = 0
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logit = model(x)
        p = logit > 0
        g = y > 0.5
        inter += (p & g).sum().item()
        union += (p | g).sum().item()
        loss_sum += torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="sum").item()
        n += y.numel()
    return {"val_pooled_iou@0.5": inter / max(union, 1), "val_bce": loss_sum / max(n, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="P1", choices=["P1", "P2"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "perception.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-root", type=Path, default=None, help="folder with the episode files (default from config)")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None, help="data-loader workers (default from config; 0 on an 8 GB laptop)")
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs (e.g. a timing run)")
    ap.add_argument("--colour-jitter", type=float, default=None, help="override train.augment.colour_jitter")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    tc, mc = cfg["train"], cfg[a.model]
    if a.colour_jitter is not None:
        tc["augment"]["colour_jitter"] = a.colour_jitter          # recorded in curves.json -> config
    if a.threads:
        torch.set_num_threads(a.threads)
    seed_all(tc["seed"])
    hd = HumanData(cfg, a.data_root)
    if a.verify:
        print("dataset_sha256 verified:", hd.verify(progress=True), flush=True)
    out = (a.run_dir or resolve(tc["run_dir"])) / (a.model + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    norm_path = out / "norm.json"
    if norm_path.exists():
        norm = json.loads(norm_path.read_text())
    else:
        t = time.time()
        norm = norm_stats(hd, "train")
        norm_path.write_text(json.dumps(norm, indent=1))
        print(f"normalisation statistics from train in {time.time() - t:.0f} s: {norm}", flush=True)
    rgbd = mc["in_channels"] == 4
    au = tc["augment"]
    train = FrameStream(hd, hd.splits["train"], norm, rgbd, tc["seed"], True, tc["buffer_episodes"], au["hflip"],
                        au["colour_jitter"], max_frames=a.smoke * tc["batch"] if a.smoke else None)
    val = FrameStream(hd, hd.splits["val"], norm, rgbd, 0, False, max_frames=4 * tc["batch"] if a.smoke else None)
    nw = 0 if a.smoke else (tc["num_workers"] if a.workers is None else a.workers)
    g = torch.Generator().manual_seed(tc["seed"])
    # not persistent: workers hold a copy of the dataset, so set_epoch() only reaches new workers
    tl = DataLoader(train, batch_size=tc["batch"], num_workers=nw, generator=g, persistent_workers=False)
    vl = DataLoader(val, batch_size=64, num_workers=nw, persistent_workers=nw > 0)
    device = torch.device(a.device)
    model = build(mc).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    n_train = sum(hd.by_id[i]["n_frames"] for i in hd.splits["train"])
    steps_per_epoch = a.smoke or math.ceil(n_train / tc["batch"])
    epochs = 1 if a.smoke else (a.epochs or tc["epochs"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / (epochs * steps_per_epoch), 1))))
    lc = tc["loss"]
    print(f"{a.model}: {n_params(model)} parameters, device {device}, {torch.get_num_threads()} threads, "
          f"{steps_per_epoch} steps/epoch x {epochs} epochs", flush=True)
    curves, best = [], -1.0
    for ep in range(epochs):
        train.set_epoch(ep)
        model.train()
        t0, ls, nb, tb = time.time(), 0.0, 0, []
        for x, y in tl:
            tbs = time.perf_counter()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = seg_loss(model(x), y, lc["bce_pos_weight"], lc["dice_weight"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ls += loss.item()
            nb += 1
            tb.append(time.perf_counter() - tbs)
            if a.smoke:
                print(f"  batch {nb}: loss {loss.item():.4f}, {1e3 * tb[-1]:.0f} ms compute", flush=True)
        row = {"epoch": ep + 1, "train_loss": ls / max(nb, 1), "batches": nb, "epoch_s": time.time() - t0,
               "median_batch_compute_s": float(np.median(tb)), "lr": sched.get_last_lr()[0]}
        if (ep + 1) % tc["val_every"] == 0 or ep + 1 == epochs:
            row.update(val_iou(model, vl, device))
        curves.append(row)
        print(json.dumps(row), flush=True)
        state = {"model": a.model, "cfg": mc, "norm": norm, "state_dict": model.state_dict(), "epoch": ep + 1, "row": row}
        torch.save(state, out / "last.pt")
        if row.get("val_pooled_iou@0.5", -1) > best:
            best = row["val_pooled_iou@0.5"]
            torch.save(state, out / "best.pt")
        (out / "curves.json").write_text(json.dumps({"config": cfg, "model": a.model, "params": n_params(model),
                                                     "device": str(device), "curves": curves}, indent=1))
    print(f"done; best val pooled IoU@0.5 {best:.4f}; outputs in {out}")


if __name__ == "__main__":
    main()
