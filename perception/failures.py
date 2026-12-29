"""Contact sheet of the worst frame per H type (simulated Franka Panda, MuJoCo safety camera).

Worst = lowest IoU among frames with a human, or a frame without a human that has predicted
pixels (most first) if that is worse; a type with no failure at all says so. Columns: RGB with the true outline, ground-truth mask, predicted mask.
"""
from __future__ import annotations

import numpy as np


def failure_sheet(hd, eps: list[dict], predict, path, title: str) -> None:
    """predict(e) -> (frames dict, (F,H,W) bool predicted masks)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    worst: dict = {}
    for e in eps:
        f, pred = predict(e)
        gt = f["mask"].astype(bool)
        g, p = gt.reshape(len(gt), -1), pred.reshape(len(gt), -1)
        inter, union, gpx = (g & p).sum(1), (g | p).sum(1), g.sum(1)
        ppx = p.sum(1).astype(float)
        # lower = worse: IoU on frames with a human; -(false pixels) on frames without one that have
        # any; a correctly empty frame is no failure (inf)
        bad = np.where(gpx > 0, inter / np.maximum(union, 1), np.where(ppx > 0, -ppx, np.inf))
        k = int(np.argmin(bad))
        h = e["human_type"]
        if h not in worst or bad[k] < worst[h][0]:
            worst[h] = (float(bad[k]), e["id"], k, f["rgb"][k], gt[k], pred[k], int(f["gt_zone"][k]))
    types = sorted(worst)
    fig, ax = plt.subplots(len(types), 3, figsize=(8, 2.1 * len(types)), squeeze=False)
    for i, h in enumerate(types):
        s, eid, k, rgb, g, p, z = worst[h]
        ax[i, 0].imshow(rgb)
        if g.any():
            ax[i, 0].contour(g, [0.5], colors="r", linewidths=0.6)
        ax[i, 1].imshow(g, cmap="gray")
        ax[i, 2].imshow(p, cmap="gray")
        lab = f"IoU {s:.2f}" if g.any() else ("no failure" if np.isinf(s) else f"{int(-s)} false px")
        ax[i, 0].set_title(f"{eid} frame {k} zone {('safe', 'slow', 'stop')[z]}", fontsize=7)
        ax[i, 1].set_title("ground truth", fontsize=7)
        ax[i, 2].set_title(f"prediction ({lab})", fontsize=7)
        ax[i, 0].set_ylabel(h, rotation=0, labelpad=14)
        for a in ax[i]:
            a.set_xticks([]), a.set_yticks([])
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
