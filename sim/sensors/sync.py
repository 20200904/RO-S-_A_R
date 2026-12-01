"""Time synchronisation of the multi-rate sensor streams (integration step 5).

Streams: 100 Hz joint/F-T/command samples and 10 Hz depth frames. A depth frame captured
at t_c becomes available at t_a = t_c + delay. This module is the ONLY place where streams
are paired by time.

  sync="on":  each depth sample is compared with kinematics interpolated at its capture
              stamp t_c (header-timestamp alignment).
  sync="off": each depth sample is compared with the latest kinematics at the time it is
              used, i.e. its arrival t_a (naive "latest message" pairing).
"""
from __future__ import annotations

import numpy as np


def interp_rows(t_query, t, X) -> np.ndarray:
    """Linear interpolation of each column of X (len(t) x d) at t_query; clamped at ends."""
    t_query = np.atleast_1d(np.asarray(t_query, float))
    X = np.asarray(X, float)
    return np.column_stack([np.interp(t_query, t, X[:, j]) for j in range(X.shape[1])])


def pair_depth_with_kinematics(t_kin, X_kin, t_capture, t_arrival, mode: str = "on") -> np.ndarray:
    """Return the kinematic sample matched to each depth sample (len(t_capture) x d)."""
    if mode == "on":
        return interp_rows(t_capture, t_kin, X_kin)
    if mode == "off":
        idx = np.searchsorted(t_kin, np.asarray(t_arrival) + 1e-9, side="right") - 1
        return np.asarray(X_kin)[np.clip(idx, 0, len(t_kin) - 1)]
    raise ValueError(mode)


def hold_latest(t_grid, t_arrival, values, t_capture=None):
    """Sample-and-hold the most recently *arrived* depth value onto the grid.
    Returns (values on grid [NaN before first arrival], capture stamp on grid)."""
    values = np.asarray(values, float)
    idx = np.searchsorted(t_arrival, np.asarray(t_grid) + 1e-9, side="right") - 1
    out = np.full((len(t_grid), values.shape[1]), np.nan)
    stamp = np.full(len(t_grid), np.nan)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    if t_capture is not None:
        stamp[ok] = np.asarray(t_capture)[idx[ok]]
    return out, stamp


def depth_kin_residual(t_kin, tip_kin, t_capture, t_arrival, tip_depth, mode: str) -> np.ndarray:
    """Euclidean residual (m) between depth tip estimates and kinematic tip, per depth sample."""
    matched = pair_depth_with_kinematics(t_kin, tip_kin, t_capture, t_arrival, mode)
    return np.linalg.norm(np.asarray(tip_depth) - matched, axis=1)
