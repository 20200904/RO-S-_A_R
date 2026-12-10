"""Conventional baselines. Scores are per 100 Hz row and causal."""
from __future__ import annotations

import numpy as np


def causal_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Mean over the last n rows (fewer at the start)."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - n, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def b0_score(x: dict, cfg: dict, rate_hz: int = 100) -> np.ndarray:
    """B0: joint tracking error max_j |q_intended - q_reported|, smoothed over `smooth_s`."""
    err = np.max(np.abs(x["q_intended"] - x["q_reported"]), axis=1)
    return causal_mean(err, max(1, int(round(cfg["smooth_s"] * rate_hz))))


def b1_score(x: dict) -> np.ndarray:
    """B1: force limit, |F| of the compensated wrench."""
    return np.linalg.norm(x["ft_comp"][:, :3], axis=1)
