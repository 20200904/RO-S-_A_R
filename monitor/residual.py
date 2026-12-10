"""D1: independent cross-check (never uses reported joint states).

Position channel: the depth-camera peg tip vs a servo-lag model of the intended-command FK tip
(first-order low-pass with time constant T after a pure delay d, both fitted on train-nominal
episodes), compared at each depth frame's capture stamp (sync on).
Wrench channel: raw F/T re-compensated with the orientation from FK of the intended command,
compared with a nominal per-phase, per-time-bin profile.
Each channel gives a z-statistic (max over axes of |x - mu| / sigma), which feeds a one-sided
CUSUM S = max(0, S + z - k). Score = max(S_pos, S_wrench). A channel's CUSUM is frozen while
its sensor-health flag is set, so a broken sensor is not blamed on the robot.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from sim.sensors.ft_calibration import G

PHASE_NAMES = ["settle", "approach", "align", "insert", "hold", "retract"]


def lag_predict(tip: np.ndarray, T: float, d: float, dt: float) -> np.ndarray:
    """First-order low-pass (time constant T) of the signal delayed by d. Causal."""
    n_d = int(round(d / dt))
    x = np.concatenate([np.repeat(tip[:1], n_d, axis=0), tip[: len(tip) - n_d]]) if n_d else tip
    if T <= 0:
        return x.copy()
    a = dt / (T + dt)
    y, _ = lfilter([a], [1, a - 1], x, axis=0, zi=(1 - a) * x[:1])
    return y


def depth_frames(x: dict, dt: float):
    """Arrival rows of new depth frames, their capture rows, and the tip estimates."""
    st = x["depth_stamp"]
    new = ~np.isnan(st) & np.concatenate([[True], st[1:] != st[:-1]])
    arr = np.nonzero(new)[0]
    cap = np.clip(np.round(st[arr] / dt).astype(int) - 1, 0, len(st) - 1)
    return arr, cap, x["depth_tip_est"][arr]


def phase_bins(phase: np.ndarray, durations: list[float], n_bins: int, dt: float) -> np.ndarray:
    """Profile bin per row: phase * n_bins + time-in-phase bin (fraction of nominal duration)."""
    start = np.zeros(len(phase), int)
    for i in range(1, len(phase)):
        start[i] = start[i - 1] if phase[i] == phase[i - 1] else i
    frac = (np.arange(len(phase)) - start) * dt / np.asarray(durations)[phase]
    return phase.astype(int) * n_bins + np.minimum((frac * n_bins).astype(int), n_bins - 1)


def recompensate(ft_raw: np.ndarray, R: np.ndarray, calib_ft: dict) -> np.ndarray:
    """Gravity/bias compensation using orientations R (n, 3, 3) from the intended command."""
    m, c = calib_ft["mass"], np.asarray(calib_ft["com"])
    Fg = m * np.einsum("nji,j->ni", R, G)
    grav = np.concatenate([Fg, np.cross(c, Fg)], axis=1)
    return ft_raw - grav - np.concatenate([calib_ft["force_bias"], calib_ft["torque_bias"]])


class Profile:
    """Mean/std per profile bin (std floored); unseen bins fall back to the global stats."""

    def fit(self, bins: np.ndarray, vals: np.ndarray, n_bins_total: int, floor: float):
        self.mu = np.tile(vals.mean(0), (n_bins_total, 1))
        self.sd = np.tile(np.maximum(vals.std(0), floor), (n_bins_total, 1))
        for b in np.unique(bins):
            v = vals[bins == b]
            if len(v) >= 5:
                self.mu[b] = v.mean(0)
                self.sd[b] = np.maximum(v.std(0), floor)
        return self

    def z(self, bins: np.ndarray, vals: np.ndarray) -> np.ndarray:
        return np.max(np.abs(vals - self.mu[bins]) / self.sd[bins], axis=1)

    def to_dict(self):
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist()}


class D1:
    def __init__(self, cfg: dict, durations: list[float], calib_ft: dict, dt: float = 0.01):
        self.cfg, self.dur, self.cal, self.dt = cfg, durations, calib_ft, dt
        self.nb = cfg["time_bins"]

    # ----------------------------------------------------------------- features
    def _pos_resid(self, x: dict):
        arr, cap, est = depth_frames(x, self.dt)
        pred = lag_predict(x["tip_fk_intended"], self.T, self.d, self.dt)
        return arr, cap, est - pred[cap]

    def _wrench(self, x: dict) -> np.ndarray:
        return recompensate(x["ft_raw"], x["R_intended"], self.cal)[:, :3]

    # ----------------------------------------------------------------- fit (train nominal only)
    def fit(self, train_nominal: list[dict]) -> "D1":
        g = self.cfg
        Ts = np.arange(g["lag_T_grid"][0], g["lag_T_grid"][1] + 1e-9, g["lag_T_grid"][2])
        ds = np.arange(g["lag_d_grid"][0], g["lag_d_grid"][1] + 1e-9, g["lag_d_grid"][2])
        frames = [depth_frames(x, self.dt) for x in train_nominal]
        best = (np.inf, 0.0, 0.0)
        for T in Ts:
            for d in ds:
                r = []
                for x, (arr, cap, est) in zip(train_nominal, frames):
                    ok = ~np.isnan(est[:, 0])
                    pred = lag_predict(x["tip_fk_intended"], T, d, self.dt)
                    r.append(np.linalg.norm(est[ok] - pred[cap[ok]], axis=1))
                med = float(np.median(np.concatenate(r)))
                if med < best[0]:
                    best = (med, float(T), float(d))
        self.lag_median_resid, self.T, self.d = best
        nbt = 6 * self.nb
        pb, pv, wb, wv = [], [], [], []
        for x in train_nominal:
            bins = phase_bins(x["phase"], self.dur, self.nb, self.dt)
            arr, cap, res = self._pos_resid(x)
            ok = ~np.isnan(res[:, 0])
            pb.append(bins[cap[ok]]), pv.append(res[ok])
            wb.append(bins), wv.append(self._wrench(x))
        self.pos_prof = Profile().fit(np.concatenate(pb), np.concatenate(pv), nbt, g["pos_std_floor"])
        self.wr_prof = Profile().fit(np.concatenate(wb), np.concatenate(wv), nbt, g["force_std_floor"])
        zp = np.concatenate([self.pos_prof.z(b, v) for b, v in zip(pb, pv)])
        zw = np.concatenate([self.wr_prof.z(b, v) for b, v in zip(wb, wv)])
        self.k_pos = float(np.percentile(zp, g["cusum_k_percentile"]))
        self.k_wr = float(np.percentile(zw, g["cusum_k_percentile"]))
        return self

    # ----------------------------------------------------------------- score
    def score(self, x: dict, return_parts: bool = False):
        n = len(x["t"])
        bins = phase_bins(x["phase"], self.dur, self.nb, self.dt)
        zw = self.wr_prof.z(bins, self._wrench(x))
        arr, cap, res = self._pos_resid(x)
        zp_at = np.full(n, np.nan)
        ok = ~np.isnan(res[:, 0])
        zp_at[arr[ok]] = self.pos_prof.z(bins[cap[ok]], res[ok])
        dh, fh = x["depth_health"], x["ft_health"]
        sp = sw = 0.0
        out = np.zeros(n)
        S_p, S_w = np.zeros(n), np.zeros(n)
        for i in range(n):
            if not np.isnan(zp_at[i]) and dh[i] == 0:
                sp = max(0.0, sp + zp_at[i] - self.k_pos)
            if fh[i] == 0:
                sw = max(0.0, sw + zw[i] - self.k_wr)
            S_p[i], S_w[i] = sp, sw
            out[i] = max(sp, sw)
        return (out, S_p, S_w) if return_parts else out

    def fit_summary(self) -> dict:
        return {"lag_T_s": self.T, "lag_delay_s": self.d, "lag_median_resid_m": self.lag_median_resid,
                "cusum_k_pos": self.k_pos, "cusum_k_wrench": self.k_wr}
