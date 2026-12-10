"""Streaming D1 for the ROS 2 monitor, loaded from the frozen Day-3 parameters.

Processes one 100 Hz row at a time and gives the same score as the batch `D1.score`
(tests/test_d1_online.py). Depth samples are paired with the lag-model prediction at their
capture stamp (header-stamp synchronisation); they take effect on the row on which they arrive.
Rows are identified by a `key`: the row index offline, the header stamp (ns) in ROS. A depth
sample's capture key must equal the key of the row on which it was captured.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from monitor.residual import D1, Profile
from sim.sensors.ft_calibration import G


def load_frozen(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def d1_from_frozen(fz: dict) -> D1:
    """Batch D1 object with the frozen parameters (no refit)."""
    d1 = D1(fz["config"], fz["durations"], fz["calibration"]["ft"], 1.0 / fz["rate_hz"])
    d1.T, d1.d = fz["lag_T_s"], fz["lag_delay_s"]
    d1.k_pos, d1.k_wr = fz["cusum_k_pos"], fz["cusum_k_wrench"]
    d1.pos_prof, d1.wr_prof = Profile(), Profile()
    d1.pos_prof.mu, d1.pos_prof.sd = np.array(fz["pos_profile"]["mu"]), np.array(fz["pos_profile"]["sd"])
    d1.wr_prof.mu, d1.wr_prof.sd = np.array(fz["wrench_profile"]["mu"]), np.array(fz["wrench_profile"]["sd"])
    return d1


class D1Online:
    def __init__(self, fz: dict):
        self.d1 = d1_from_frozen(fz)
        self.dt = 1.0 / fz["rate_hz"]
        self.nb = fz["config"]["time_bins"]
        self.dur = np.asarray(fz["durations"])
        cal = fz["calibration"]["ft"]
        self.m, self.c = cal["mass"], np.asarray(cal["com"])
        self.bias = np.concatenate([cal["force_bias"], cal["torque_bias"]])
        T = self.d1.T
        self.a = None if T <= 0 else self.dt / (T + self.dt)
        self.n_d = int(round(self.d1.d / self.dt))
        self.threshold = fz["threshold_op_zero"]
        self.reset()

    def reset(self) -> None:
        self.i = 0
        self.prev_phase, self.start = None, 0
        self.x_hist: list = []          # intended tip per row (for the pure delay)
        self.y = None                   # low-pass state
        self.pred: dict = {}            # row -> (predicted tip, profile bin)
        self.sp = self.sw = 0.0

    def step(self, phase: int, tip_intended: np.ndarray, R_intended: np.ndarray, ft_raw: np.ndarray,
             ft_health: int, depth_health: int, depth: tuple | None = None, key=None) -> float:
        """One row. depth = (capture key, tip estimate) if a new depth sample arrived on this
        row, else None. key identifies this row (default: running row index)."""
        i = self.i
        if phase != self.prev_phase:
            self.prev_phase, self.start = phase, i
        frac = (i - self.start) * self.dt / self.dur[phase]
        b = phase * self.nb + min(int(frac * self.nb), self.nb - 1)
        # lag model of the intended tip (same recursion as scipy lfilter in batch D1)
        self.x_hist.append(np.asarray(tip_intended, float))
        x = self.x_hist[max(0, i - self.n_d)] if self.n_d else self.x_hist[i]
        if self.a is None:
            y = x
        elif self.y is None:
            y = x.copy()
        else:
            y = self.a * x - (self.a - 1) * self.y
        self.y = y
        self.pred[i if key is None else key] = (y, b)
        # wrench channel (re-compensated with the intended orientation)
        Fg = self.m * (R_intended.T @ G)
        comp = ft_raw - np.concatenate([Fg, np.cross(self.c, Fg)]) - self.bias
        zw = self.d1.wr_prof.z(np.array([b]), comp[None, :3])[0]
        if ft_health == 0:
            self.sw = max(0.0, self.sw + zw - self.d1.k_wr)
        # position channel
        if depth is not None and depth_health == 0:
            c, est = depth
            if c in self.pred and not np.isnan(est[0]):
                p, bc = self.pred[c]
                zp = self.d1.pos_prof.z(np.array([bc]), (np.asarray(est) - p)[None, :])[0]
                self.sp = max(0.0, self.sp + zp - self.d1.k_pos)
        self.i += 1
        return max(self.sp, self.sw)
