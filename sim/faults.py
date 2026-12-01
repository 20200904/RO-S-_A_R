"""Fault / cyber-attack / emulated policy-error injectors (PLAN section 4).

Every injector is active for control rows k_on <= k < k_end (k_end = None: until the episode ends).
Row k is the 100 Hz sample with timestamp t = (k+1)*dt; its command is issued at k*dt, so a
command-side fault active at row k_on first changes the physics within row k_on. Labels use the
same rows, so label onset == injection row.

`label` (robot anomaly) is 1 for M*, C*, P* faults; `sensor_fault_label` is 1 for S1/S2.
All randomness comes from the episode's dedicated fault Generator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ROBOT_FAULTS = ("M1", "M2", "M3", "C1", "C2", "C3", "P1", "P2")
SENSOR_FAULTS = ("S1", "S2")
ALL_TYPES = ("N0",) + ROBOT_FAULTS + SENSOR_FAULTS


def _u(rng, lohi):
    return float(rng.uniform(lohi[0], lohi[1]))


def _unit(rng, n):
    v = rng.standard_normal(n)
    return v / np.linalg.norm(v)


@dataclass
class Fault:
    """Base class: no-op hooks. Subclasses override what they change."""
    kind: str
    k_on: int
    k_end: int | None
    dt: float
    params: dict = field(default_factory=dict)

    # -------------------------------------------------------------- timing / labels
    def active(self, k: int) -> bool:
        return k >= self.k_on and (self.k_end is None or k < self.k_end)

    @property
    def onset_time(self) -> float:      # timestamp of the first labelled row
        return (self.k_on + 1) * self.dt

    @property
    def end_time(self) -> float | None:
        return None if self.k_end is None else (self.k_end + 1) * self.dt

    def ramp(self, k: int, ramp_s: float) -> float:
        n = max(1, int(round(ramp_s / self.dt)))
        return min(1.0, (k - self.k_on + 1) / n)

    def is_sensor(self) -> bool:
        return self.kind in SENSOR_FAULTS

    # -------------------------------------------------------------- hooks
    def plan_time(self, k: int) -> float:                 # P2
        return k * self.dt

    def target_offset(self, k: int) -> np.ndarray:        # P1
        return np.zeros(3)

    def command(self, k: int, q_int: np.ndarray) -> np.ndarray:   # C1, C2, C3
        return q_int

    def on_tick(self, k: int, scene, data) -> None:       # M1, M2, M3
        pass

    def report(self, k: int, q_rep, qd_rep):              # C2
        return q_rep, qd_rep

    def ft(self, k: int, wrench: np.ndarray) -> np.ndarray:        # S2
        return wrench

    def depth(self, k: int, frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:  # S1
        return frame

    def restore(self, scene) -> None:
        pass

    def to_dict(self) -> dict:
        return {"fault_type": self.kind, "onset_row": self.k_on, "onset_time": self.onset_time,
                "end_row": self.k_end, "end_time": self.end_time,
                "params": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.params.items()}}


class Nominal(Fault):
    def active(self, k: int) -> bool:
        return False

    def to_dict(self) -> dict:
        return {"fault_type": "N0", "onset_row": None, "onset_time": None, "end_row": None,
                "end_time": None, "params": {}}


class M1Friction(Fault):
    def on_tick(self, k, scene, data):
        if k == self.k_on:
            dof = scene.arm_dofadr[self.params["joint"]]
            self._saved = (dof, scene.model.dof_damping[dof], scene.model.dof_frictionloss[dof])
            scene.model.dof_damping[dof] += self.params["damping_add"]
            scene.model.dof_frictionloss[dof] += self.params["frictionloss_add"]

    def restore(self, scene):
        if hasattr(self, "_saved"):
            dof, dmp, fl = self._saved
            scene.model.dof_damping[dof] = dmp
            scene.model.dof_frictionloss[dof] = fl


class M2WeakMotor(Fault):
    def on_tick(self, k, scene, data):
        if k == self.k_on:
            scene.gain_fault[self.params["joint"]] = 1.0 - self.params["gain_drop"]

    def restore(self, scene):
        scene.gain_fault[:] = 1.0


class M3PegSlip(Fault):
    def on_tick(self, k, scene, data):
        if self.active(k):
            if not hasattr(self, "_saved"):
                g, s = scene.model.geom("peg_cyl").id, scene.tip_site
                self._saved = (g, s, scene.model.geom_pos[g].copy(), scene.model.site_pos[s].copy())
            g, s, gp, sp = self._saved
            dz = self.params["slip"] * self.ramp(k, self.params["ramp"])
            scene.model.geom_pos[g] = gp - np.array([0, 0, dz])     # peg slides toward the flange
            scene.model.site_pos[s] = sp - np.array([0, 0, dz])

    def restore(self, scene):
        if hasattr(self, "_saved"):
            g, s, gp, sp = self._saved
            scene.model.geom_pos[g] = gp
            scene.model.site_pos[s] = sp


class C1CommandInjection(Fault):
    def _offset(self, k):
        o = np.zeros(7)
        if self.active(k):
            o[self.params["joint"]] = self.params["offset"] * self.ramp(k, self.params["ramp"])
        return o

    def command(self, k, q_int):
        return q_int + self._offset(k)


class C2Replay(C1CommandInjection):
    """Reported joint states replaced by a recording of the same episode run without the
    fault (strongest-case replay), while a C1-style offset moves the real arm."""

    def report(self, k, q_rep, qd_rep):
        if self.active(k):
            rec = self.params["_recording"]
            return rec["q_reported"][k].copy(), rec["qd_reported"][k].copy()
        return q_rep, qd_rep

    def to_dict(self):
        d = super().to_dict()
        d["params"].pop("_recording", None)
        return d


class C3DelayDrop(Fault):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._hist: list = []
        self._held = None

    def command(self, k, q_int):
        self._hist.append(q_int.copy())
        if not self.active(k):
            self._held = None
            return q_int
        if self.params["mode"] == "drop":
            if self._held is None:
                self._held = self._hist[-2].copy() if len(self._hist) > 1 else q_int.copy()
            return self._held.copy()
        lag = max(1, int(round(self.params["delay"] / self.dt)))
        return self._hist[max(0, len(self._hist) - 1 - lag)].copy()


class P1WrongHole(Fault):
    def target_offset(self, k):
        if not self.active(k):
            return np.zeros(3)
        return self.params["offset_xy"] * self.ramp(k, self.params["ramp"])


class P2TooFast(Fault):
    """After onset the rest of the insert segment is executed `speedup` times faster; the planner
    then waits at the (early reached) insertion target until the nominal schedule resumes, so the
    peg reaches the hole bottom at high speed while hold/retract keep their nominal timing."""

    def plan_time(self, k):
        t = k * self.dt
        t_end = self.params["_insert_end"]
        if not self.active(k) or t >= t_end:
            return t
        t_on, s = self.k_on * self.dt, self.params["speedup"]
        tw = t_on + s * (t - t_on + self.dt) - self.dt
        return min(tw, t_end - 1e-6)


class S1DepthDropout(Fault):
    def depth(self, k, frame, rng):
        if not self.active(k):
            return frame
        out = frame.copy()
        h, w = out.shape
        r0, c0, rh, rw = self.params["occluder_rc"]
        out[r0:r0 + rh, c0:c0 + rw] = 0.0
        out[rng.random(out.shape) < self.params["extra_dropout"]] = 0.0
        return out


class S2BiasJump(Fault):
    def ft(self, k, wrench):
        if not self.active(k):
            return wrench
        return wrench + np.concatenate([self.params["force_jump"], self.params["torque_jump"]])


def make_fault(kind: str, cfg: dict, rng: np.random.Generator, dt: float, insert_window: tuple[float, float],
               image_shape=(128, 128), recording: dict | None = None) -> Fault:
    """Sample a fault of type `kind`. insert_window = (t_start, t_end) of the insert phase (command time)."""
    if kind == "N0":
        return Nominal("N0", 0, None, dt)
    oc = cfg["onset"]
    t_on = rng.uniform(insert_window[0] + oc["after_insert_start"], insert_window[1] - oc["before_insert_end"])
    k_on = int(round(t_on / dt))
    c = cfg[kind]
    p: dict = {}
    k_end = None
    if kind == "M1":
        p = {"joint": int(rng.integers(7)), "damping_add": _u(rng, c["damping_add"]),
             "frictionloss_add": _u(rng, c["frictionloss_add"])}
        return M1Friction(kind, k_on, None, dt, p)
    if kind == "M2":
        p = {"joint": int(rng.integers(7)), "gain_drop": _u(rng, c["gain_drop"])}
        return M2WeakMotor(kind, k_on, None, dt, p)
    if kind == "M3":
        return M3PegSlip(kind, k_on, None, dt, {"slip": _u(rng, c["slip"]), "ramp": c["ramp"]})
    if kind in ("C1", "C2"):
        p = {"joint": int(rng.integers(7)), "offset": _u(rng, c["offset"]) * float(rng.choice([-1, 1])),
             "ramp": c["ramp"]}
        if kind == "C1":
            return C1CommandInjection(kind, k_on, None, dt, p)
        if recording is None:
            raise ValueError("C2 needs a nominal recording of the same episode")
        p["_recording"] = recording
        return C2Replay(kind, k_on, None, dt, p)
    if kind == "C3":
        dur = _u(rng, c["duration"])
        mode = "drop" if rng.random() < c["p_drop"] else "delay"
        p = {"mode": mode, "duration": dur, "delay": _u(rng, c["delay"]) if mode == "delay" else None}
        return C3DelayDrop(kind, k_on, k_on + int(round(dur / dt)), dt, p)
    if kind == "P1":
        ang = rng.uniform(0, 2 * np.pi)
        mag = _u(rng, c["offset"])
        p = {"offset_mag": mag, "angle": float(ang),
             "offset_xy": np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0]), "ramp": c["ramp"]}
        return P1WrongHole(kind, k_on, None, dt, p)
    if kind == "P2":
        p = {"speedup": _u(rng, c["speedup"]), "_insert_end": float(insert_window[1])}
        return P2TooFast(kind, k_on, None, dt, p)
    if kind == "S1":
        dur = _u(rng, c["duration"])
        h, w = image_shape
        side = _u(rng, c["occluder_frac"])
        rh, rw = max(1, int(side * h)), max(1, int(side * w))
        r0, c0 = int(rng.integers(0, h - rh + 1)), int(rng.integers(0, w - rw + 1))
        p = {"duration": dur, "extra_dropout": _u(rng, c["extra_dropout"]), "occluder_rc": [r0, c0, rh, rw]}
        return S1DepthDropout(kind, k_on, k_on + int(round(dur / dt)), dt, p)
    if kind == "S2":
        p = {"force_jump": _u(rng, c["force"]) * _unit(rng, 3), "torque_jump": _u(rng, c["torque"]) * _unit(rng, 3)}
        return S2BiasJump(kind, k_on, None, dt, p)
    raise ValueError(kind)
