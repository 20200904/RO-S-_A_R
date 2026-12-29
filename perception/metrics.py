"""Per-frame records and metrics for human segmentation (simulated Franka Panda, MuJoCo).

A record per frame keeps only counts (gt pixels, predicted pixels, intersection, union) for each
candidate setting, plus the frame's zone, H type and episode, so thresholds and the "human
present" rule can be chosen afterwards without keeping any mask.
"""
from __future__ import annotations

import numpy as np

ZONES = ("safe", "slow", "stop")


class Records:
    def __init__(self, n_settings: int):
        self.n = n_settings
        self.cols = {k: [] for k in ("episode", "htype", "zone", "gt_px")}
        self.cnt = {k: [] for k in ("pred_px", "inter", "union")}

    def add(self, episode: str, htype: str, zone: np.ndarray, gt: np.ndarray, preds: np.ndarray) -> None:
        """gt: (F,H,W) bool; preds: (S,F,H,W) bool for the S settings."""
        F = len(gt)
        g = gt.reshape(F, -1).astype(bool)
        p = preds.reshape(self.n, F, -1).astype(bool)
        self.cols["episode"] += [episode] * F
        self.cols["htype"] += [htype] * F
        self.cols["zone"].append(np.asarray(zone, np.int8))
        self.cols["gt_px"].append(g.sum(1))
        self.cnt["pred_px"].append(p.sum(2).T)
        self.cnt["inter"].append((p & g).sum(2).T)
        self.cnt["union"].append((p | g).sum(2).T)

    def add_counts(self, episode: str, htype: str, zone, gt_px, pred_px, inter, union) -> None:
        """Same as add, from per-frame counts: gt_px (F,), others (F,S)."""
        self.cols["episode"] += [episode] * len(gt_px)
        self.cols["htype"] += [htype] * len(gt_px)
        self.cols["zone"].append(np.asarray(zone, np.int8))
        self.cols["gt_px"].append(np.asarray(gt_px))
        for k, v in (("pred_px", pred_px), ("inter", inter), ("union", union)):
            self.cnt[k].append(np.asarray(v, np.int32))

    def arrays(self) -> dict:
        out = {k: np.array(v) for k, v in self.cols.items() if k in ("episode", "htype")}
        out.update({k: np.concatenate(self.cols[k]) for k in ("zone", "gt_px")})
        out.update({k: np.concatenate(v) for k, v in self.cnt.items()})      # (frames, settings)
        return out


def pooled_iou(a: dict) -> np.ndarray:
    return a["inter"].sum(0) / np.maximum(a["union"].sum(0), 1)


def present_threshold(pred_px: np.ndarray, gt_px: np.ndarray, grid, fpr_target: float) -> tuple[int, float]:
    """Smallest N in grid with frame FPR (pred_px >= N on frames without a human) <= target."""
    neg = gt_px == 0
    for n in grid:
        fpr = float(np.mean(pred_px[neg] >= n)) if neg.any() else 0.0
        if fpr <= fpr_target:
            return int(n), fpr
    return int(grid[-1]), float(np.mean(pred_px[neg] >= grid[-1]))


def summarise(rec: dict, s: int, present_px: int) -> dict:
    """Metrics for setting s with the rule present = pred_px >= present_px."""
    gt, pp = rec["gt_px"], rec["pred_px"][:, s]
    inter, union = rec["inter"][:, s], rec["union"][:, s]
    gp, pr = gt > 0, pp >= present_px

    def block(m):
        tp, fp, fn = int((pr & gp & m).sum()), int((pr & ~gp & m).sum()), int((~pr & gp & m).sum())
        neg = int((~gp & m).sum())
        withh = gp & m
        return {"frames": int(m.sum()), "frames_with_human": int(withh.sum()),
                "pooled_iou": float(inter[m].sum() / max(union[m].sum(), 1)),
                "mean_iou_frames_with_human": float(np.mean(inter[withh] / union[withh])) if withh.any() else None,
                "present_precision": tp / (tp + fp) if tp + fp else None,
                "present_recall": tp / (tp + fn) if tp + fn else None,
                "false_present_rate": fp / neg if neg else None,
                "recall_slow": _rec(pr, gp & m & (rec["zone"] == 1)),
                "recall_stop": _rec(pr, gp & m & (rec["zone"] == 2)),
                "recall_slow_or_stop": _rec(pr, m & (rec["zone"] >= 1)),
                "frames_slow_or_stop": int((m & (rec["zone"] >= 1)).sum()),
                # counts behind the rates (person visible in the frame for slow/stop; the
                # slow_or_stop pair also counts frames where the person is fully hidden)
                "frames_slow_visible": int((gp & m & (rec["zone"] == 1)).sum()),
                "missed_slow": int((~pr & gp & m & (rec["zone"] == 1)).sum()),
                "frames_stop_visible": int((gp & m & (rec["zone"] == 2)).sum()),
                "missed_stop": int((~pr & gp & m & (rec["zone"] == 2)).sum()),
                "missed_slow_or_stop": int((~pr & m & (rec["zone"] >= 1)).sum()),
                "frames_no_human": neg, "false_present_frames": fp}
    allm = np.ones(len(gt), bool)
    return {"present_px": int(present_px), "overall": block(allm),
            "per_type": {h: block(rec["htype"] == h) for h in sorted(set(rec["htype"]))}}


def _rec(pred, m):
    """Recall of 'present' on the frames in m (all of which contain, or should contain, a human)."""
    return float(pred[m].mean()) if m.any() else None
