"""D2: Isolation Forest on 0.5 s window features, fitted on train-nominal windows only.

Conventional ML setup: uses every monitor-visible channel, including the robot's reported
joint states (see configs/detectors.yaml -> channels.D2).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def row_signals(x: dict) -> np.ndarray:
    depth = x["depth_tip_est"] - x["tip_fk_intended"]
    valid = ~np.isnan(depth[:, :1])
    depth = np.nan_to_num(depth, nan=0.0)
    return np.hstack([x["q_intended"] - x["q_reported"], x["qd_reported"], x["ft_comp"],
                      x["tip_fk_intended"], depth, valid.astype(float)])


def windows(x: dict, w: int, s: int):
    """Window end rows and feature matrix (mean, std, max|.| per signal + phase one-hot)."""
    sig = row_signals(x)
    ends = np.arange(w - 1, len(sig), s)
    feats = []
    for e in ends:
        seg = sig[e - w + 1: e + 1]
        ph = np.zeros(6)
        ph[int(x["phase"][e])] = 1
        feats.append(np.concatenate([seg.mean(0), seg.std(0), np.abs(seg).max(0), ph]))
    return ends, np.asarray(feats)


class D2:
    def __init__(self, cfg: dict, seed: int, rate_hz: int = 100):
        self.w = int(round(cfg["window_s"] * rate_hz))
        self.s = int(round(cfg["stride_s"] * rate_hz))
        self.cfg, self.seed = cfg, seed

    def fit(self, train_nominal: list[dict]) -> "D2":
        X = np.vstack([windows(x, self.w, self.s)[1] for x in train_nominal])
        self.scaler = StandardScaler().fit(X)
        self.model = IsolationForest(n_estimators=self.cfg["n_estimators"], max_samples=self.cfg["max_samples"],
                                     random_state=self.seed).fit(self.scaler.transform(X))
        self.n_train_windows = len(X)
        return self

    def score(self, x: dict) -> np.ndarray:
        ends, F = windows(x, self.w, self.s)
        ws = -self.model.score_samples(self.scaler.transform(F))
        out = np.full(len(x["t"]), np.nan)          # no score before the first full window
        idx = np.searchsorted(ends, np.arange(len(out)), side="right") - 1
        out[idx >= 0] = ws[idx[idx >= 0]]
        return out
