"""Wrist force/torque sensor reading and frame transforms (integration step 2).

Convention used everywhere in this repo: the wrench is the load the tool (peg) exerts on
the sensor, expressed in the `ft_site` frame. A hanging peg reads its weight; an upward
contact force on the peg reads upward. MuJoCo's <force>/<torque> sensors report the
parent-on-child wrench, so the raw MuJoCo value is negated here.
"""
from __future__ import annotations

import mujoco
import numpy as np


def read_wrench(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    fa = model.sensor("ft_force").adr[0]
    ta = model.sensor("ft_torque").adr[0]
    return -np.concatenate([data.sensordata[fa:fa + 3], data.sensordata[ta:ta + 3]])


def wrench_at_point(wrench: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Shift a wrench (F, tau about the sensor origin) to point r (same frame): tau_r = tau - r x F."""
    F, tau = wrench[:3], wrench[3:]
    return np.concatenate([F, tau - np.cross(r, F)])


def rotate_wrench(wrench: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Express a wrench in another frame given R (target <- source), no translation."""
    return np.concatenate([R @ wrench[:3], R @ wrench[3:]])


def contact_wrench_on_body(model: mujoco.MjModel, data: mujoco.MjData, body: int, point: np.ndarray) -> np.ndarray:
    """Ground truth: total contact wrench applied ON `body` by other bodies, in world frame,
    torque about `point` (world). Used only for tests and ground truth."""
    F = np.zeros(3)
    tau = np.zeros(3)
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if body not in (b1, b2) or b1 == b2:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        frame = c.frame.reshape(3, 3)          # rows: contact normal, tangent1, tangent2
        f_world = frame.T @ f6[:3]             # force geom1 exerts on geom2 (verified by test)
        f_on_body = f_world if b2 == body else -f_world
        F += f_on_body
        tau += np.cross(c.pos - point, f_on_body)
    return np.concatenate([F, tau])
