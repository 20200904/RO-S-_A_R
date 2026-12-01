"""Cartesian waypoints -> damped least-squares IK -> joint position targets.

The controller produces the *intended* joint command (what the planner means to send).
`executed` is what the actuators actually receive; by default it equals `intended`.
Fault injectors hook in via `command_filter(row, q)` (C1/C2/C3) and a Cartesian target
offset passed to `step` (P1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


@dataclass
class Segment:
    name: str
    t0: float
    t1: float
    p0: np.ndarray
    p1: np.ndarray
    profile: str = "minjerk"   # or "linear"

    def at(self, t: float) -> np.ndarray:
        s = (t - self.t0) / max(self.t1 - self.t0, 1e-9)
        s = min(max(s, 0.0), 1.0)
        w = min_jerk(s) if self.profile == "minjerk" else s
        return self.p0 + w * (self.p1 - self.p0)


@dataclass
class CartesianPlan:
    segments: list[Segment]

    @property
    def duration(self) -> float:
        return self.segments[-1].t1

    def phase(self, t: float) -> str:
        for s in self.segments:
            if t < s.t1:
                return s.name
        return self.segments[-1].name

    def target(self, t: float) -> np.ndarray:
        for s in self.segments:
            if t < s.t1:
                return s.at(t)
        return self.segments[-1].at(t)


class DLSIK:
    """Damped least-squares IK on a site (position + orientation), with a weak
    null-space pull toward a rest posture. Uses its own MjData (kinematics only)."""

    def __init__(self, model: mujoco.MjModel, site_id: int, qadr, dofadr, q_rest,
                 damping: float = 1e-2, null_gain: float = 0.05, rot_weight: float = 0.5):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = site_id
        self.qadr = np.asarray(qadr)
        self.dofadr = np.asarray(dofadr)
        self.q_rest = np.asarray(q_rest, float)
        self.lam2 = damping**2
        self.null_gain = null_gain
        self.rot_w = rot_weight
        jr = model.jnt_range[[model.dof_jntid[i] for i in self.dofadr]]
        self.lo, self.hi = jr[:, 0], jr[:, 1]
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q_seed, p_des, R_des, iters: int = 5, tol: float = 1e-6):
        q = np.array(q_seed, float)
        for _ in range(iters):
            p, R = self.fk(q)
            e_p = p_des - p
            e_r = 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))
            if np.linalg.norm(e_p) < tol and np.linalg.norm(e_r) < 1e-5:
                break
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp[:, self.dofadr], self.rot_w * self._jr[:, self.dofadr]])
            e = np.concatenate([e_p, self.rot_w * e_r])
            JJt = J @ J.T + self.lam2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            Jpinv = J.T @ np.linalg.inv(JJt)
            dq += (np.eye(len(q)) - Jpinv @ J) @ (self.null_gain * (self.q_rest - q))
            q = np.clip(q + dq, self.lo, self.hi)
        return q


@dataclass
class JointCommander:
    """Turns a Cartesian plan into joint targets at the control rate."""
    ik: DLSIK
    plan: CartesianPlan
    R_des: np.ndarray
    q_cmd: np.ndarray
    command_filter: Callable[[float, np.ndarray], np.ndarray] | None = None
    history: list = field(default_factory=list)

    def step(self, t: float, row: int = 0, p_offset: np.ndarray | None = None):
        p_des = self.plan.target(t)
        if p_offset is not None:
            p_des = p_des + p_offset
        self.q_cmd = self.ik.solve(self.q_cmd, p_des, self.R_des)
        intended = self.q_cmd.copy()
        executed = intended if self.command_filter is None else self.command_filter(row, intended.copy())
        return intended, executed, p_des
