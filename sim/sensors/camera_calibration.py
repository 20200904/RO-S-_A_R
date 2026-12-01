"""Camera-to-robot-base extrinsic calibration (integration step 3, second half).

Point pairs: peg tip seen by the depth camera (camera frame) vs peg tip from forward
kinematics of the reported joint states (base frame). Rigid transform by Kabsch/SVD.
"""
from __future__ import annotations

import numpy as np


def kabsch(P_src: np.ndarray, P_dst: np.ndarray):
    """Find R, t minimising sum ||R p_src + t - p_dst||^2. Returns (R, t)."""
    P_src = np.asarray(P_src, float)
    P_dst = np.asarray(P_dst, float)
    cs, cd = P_src.mean(0), P_dst.mean(0)
    H = (P_src - cs).T @ (P_dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cd - R @ cs


def pose_error(R_a, t_a, R_b, t_b):
    """Translation error (mm) and rotation angle error (deg) between two poses."""
    dt = 1000.0 * float(np.linalg.norm(np.asarray(t_a) - np.asarray(t_b)))
    c = (np.trace(np.asarray(R_a).T @ np.asarray(R_b)) - 1) / 2
    return dt, float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))))


def residuals_mm(R, t, P_src, P_dst) -> np.ndarray:
    return 1000.0 * np.linalg.norm(np.asarray(P_src) @ R.T + t - np.asarray(P_dst), axis=1)
