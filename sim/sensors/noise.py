"""Sensor noise models (integration step 4). All randomness comes from one np.random.Generator."""
from __future__ import annotations

import numpy as np


class FTNoise:
    """Wrist F/T: Gaussian noise + random-walk bias drift + constant bias + per-axis saturation."""

    def __init__(self, cfg: dict, rng: np.random.Generator, dt: float):
        self.rng = rng
        self.dt = dt
        self.std = np.array([cfg["force_noise_std"]] * 3 + [cfg["torque_noise_std"]] * 3)
        self.drift = np.array([cfg["force_drift_std"]] * 3 + [cfg["torque_drift_std"]] * 3)
        self.limit = np.array([cfg["force_limit"]] * 3 + [cfg["torque_limit"]] * 3)
        self.bias = np.concatenate([cfg["force_bias"], cfg["torque_bias"]]).astype(float)

    def apply(self, wrench: np.ndarray) -> np.ndarray:
        self.bias = self.bias + self.drift * np.sqrt(self.dt) * self.rng.standard_normal(6)
        out = wrench + self.bias + self.std * self.rng.standard_normal(6)
        return np.clip(out, -self.limit, self.limit)


class DepthNoise:
    """Depth: Gaussian noise with sigma = k * z^2, plus per-pixel dropout (reads 0)."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.rng = rng
        self.k = cfg["noise_k"]
        self.p_drop = cfg["dropout_prob"]

    def apply(self, depth: np.ndarray, extra_dropout: float = 0.0) -> np.ndarray:
        z = depth.astype(np.float64)
        out = z + self.k * z**2 * self.rng.standard_normal(z.shape)
        drop = self.rng.random(z.shape) < (self.p_drop + extra_dropout)
        out[drop] = 0.0
        return out.astype(np.float32)


class EncoderNoise:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.rng = rng
        self.q_std = cfg["q_noise_std"]
        self.qd_std = cfg["qd_noise_std"]

    def apply(self, q: np.ndarray, qd: np.ndarray):
        return (q + self.q_std * self.rng.standard_normal(q.shape),
                qd + self.qd_std * self.rng.standard_normal(qd.shape))
