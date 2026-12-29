"""Kinematic human mannequin and scripted behaviours (H0-H6) for the simulated Franka Panda
(MuJoCo) cell.

The mannequin is a set of mocap bodies (head, torso, pelvis, upper/lower arms, hands, thighs,
shins) built from spheres, boxes and capsules. It is not physics-driven: every control tick a
small skeleton (forward kinematics from a root position, a heading and a few joint angles in
the body's sagittal plane) poses each segment directly. Its geoms have contype = conaffinity
= 0, so they never push the robot; human-robot contact is ground truth computed from geom
distance (M2), not from the contact solver.

Behaviours follow the fault-injector style (sim/faults.py): `make_behaviour(kind, cfg, rng)`
samples one behaviour from config ranges, `pose(t)` gives the skeleton pose at time t, and
`to_dict()` is what goes into the manifest.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import mujoco
import numpy as np

GROUP_HUMAN = 4
HUMAN_TYPES = ("H0", "H1", "H2", "H3", "H4", "H5", "H6")
HUMAN_RNG_STREAMS = ("human", "safety_cam")   # appended after the existing episode streams

# segment name -> (geom type, clothing class)
SEGMENTS = {
    "pelvis": ("box", "trousers"), "torso": ("box", "shirt"), "head": ("sphere", "skin"),
    "uarm_l": ("capsule", "shirt"), "uarm_r": ("capsule", "shirt"),
    "farm_l": ("capsule", "shirt"), "farm_r": ("capsule", "shirt"),
    "hand_l": ("sphere", "skin"), "hand_r": ("sphere", "skin"),
    "thigh_l": ("capsule", "trousers"), "thigh_r": ("capsule", "trousers"),
    "shin_l": ("capsule", "trousers"), "shin_r": ("capsule", "trousers"),
}
_GTYPE = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
          "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
ARM_ABDUCTION = np.deg2rad(8.0)        # arms hang slightly outward so they clear the torso


def _u(rng, lohi) -> float:
    """Uniform sample from [lo, hi], or from one of several ranges [[lo, hi], ...] picked at random."""
    if isinstance(lohi[0], (list, tuple)):
        lohi = lohi[int(rng.integers(len(lohi)))]
    return float(rng.uniform(lohi[0], lohi[1]))


def _hsv(rng, c) -> list[float]:
    if isinstance(c, list):                   # several HSV boxes: pick one
        c = c[int(rng.integers(len(c)))]
    return list(colorsys.hsv_to_rgb(_u(rng, c["h"]), _u(rng, c["s"]), _u(rng, c["v"]))) + [1.0]


def _min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


# ---------------------------------------------------------------------- body dimensions
@dataclass
class Body:
    """Segment lengths and radii (m) for one mannequin; fractions of height after Drillis &
    Contini-style anthropometric proportions, simplified."""
    height: float = 1.75
    limb_arm: float = 1.0
    limb_leg: float = 1.0
    width: float = 1.0

    def __post_init__(self):
        H, a, l, w = self.height, self.limb_arm, self.limb_leg, self.width
        self.thigh, self.shin = 0.245 * H * l, 0.285 * H * l       # shin includes the foot height
        self.uarm, self.farm = 0.186 * H * a, 0.146 * H * a
        self.r_thigh, self.r_shin = 0.040 * H * w, 0.028 * H * w
        self.r_uarm, self.r_farm, self.r_hand = 0.025 * H * w, 0.020 * H * w, 0.030 * H * w
        self.r_head = 0.050 * H
        self.pelvis_half = np.array([0.055 * H * w, 0.095 * H * w, 0.050 * H])
        self.torso_len = 0.25 * H
        self.torso_half = np.array([0.060 * H * w, 0.115 * H * w, self.torso_len / 2])
        self.hip_y, self.hip_dz = 0.050 * H * w, 0.030 * H
        self.neck = 0.020 * H

    def geom_size(self, seg: str) -> np.ndarray:
        """MuJoCo geom size for a segment (capsule: radius, half length)."""
        if seg == "pelvis":
            return self.pelvis_half.copy()
        if seg == "torso":
            return self.torso_half.copy()
        if seg == "head":
            return np.array([self.r_head, 0, 0])
        if seg.startswith("hand"):
            return np.array([self.r_hand, 0, 0])
        r, L = {"uarm": (self.r_uarm, self.uarm), "farm": (self.r_farm, self.farm),
                "thigh": (self.r_thigh, self.thigh), "shin": (self.r_shin, self.shin)}[seg[:-2]]
        return np.array([r, L / 2, 0])


# ---------------------------------------------------------------------- skeleton pose
@dataclass
class Pose:
    """Root on the floor (x, y), heading (rad, 0 = +x) and joint angles (rad).
    hip/shoulder: angle from straight down, forward positive (absolute, world vertical);
    knee/elbow: flexion (knee bends the shin backward, elbow bends the forearm forward);
    lean: torso pitch forward from vertical."""
    xy: np.ndarray
    heading: float
    hip: tuple = (0.0, 0.0)          # (left, right)
    knee: tuple = (0.0, 0.0)
    shoulder: tuple = (0.05, 0.05)
    elbow: tuple = (0.1, 0.1)
    lean: float = 0.0


def _dir(angle: float, side: float = 0.0, abd: float = 0.0) -> np.ndarray:
    """Unit vector at `angle` from straight down (forward positive), tilted sideways by `abd`."""
    v = np.array([np.sin(angle), side * np.sin(abd), -np.cos(angle)])
    return v / np.linalg.norm(v)


def segment_poses(body: Body, p: Pose) -> dict:
    """World pose (pos, quat) of every segment's geom centre."""
    cy, sy = np.cos(p.heading), np.sin(p.heading)
    Ryaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    # legs: feet on the floor -> pelvis height from the lower foot
    legs = []
    for i in range(2):
        d1 = _dir(p.hip[i])
        d2 = _dir(p.hip[i] - p.knee[i])
        legs.append((d1, d2, body.thigh * d1 + body.shin * d2))
    drop = max(-leg[2][2] for leg in legs)
    pelvis_c = np.array([0.0, 0.0, body.hip_dz + drop + body.r_shin])
    pts: dict = {}
    out: dict = {}

    def to_world(v):
        return np.array([p.xy[0], p.xy[1], 0.0]) + Ryaw @ v

    def cap(name, a, b):
        pts[name] = (a, b)

    for i, s in enumerate((1.0, -1.0)):       # left (+y), right (-y)
        side = "l" if s > 0 else "r"
        hipj = pelvis_c + np.array([0.0, s * body.hip_y, -body.hip_dz])
        d1, d2, _ = legs[i]
        knee = hipj + body.thigh * d1
        cap(f"thigh_{side}", hipj, knee)
        cap(f"shin_{side}", knee, knee + body.shin * d2)
    # torso, head
    u = np.array([np.sin(p.lean), 0.0, np.cos(p.lean)])
    base = pelvis_c + np.array([0.0, 0.0, body.pelvis_half[2]])
    top = base + body.torso_len * u
    cl, sl = np.cos(p.lean), np.sin(p.lean)
    Rpitch = np.array([[cl, 0, sl], [0, 1, 0], [-sl, 0, cl]])
    qyaw, qtorso = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(qyaw, Ryaw.ravel())
    mujoco.mju_mat2Quat(qtorso, (Ryaw @ Rpitch).ravel())
    out["pelvis"] = (to_world(pelvis_c), qyaw)
    out["torso"] = (to_world(base + u * body.torso_len / 2), qtorso)
    out["head"] = (to_world(top + u * (body.neck + body.r_head)), np.array([1.0, 0, 0, 0]))
    # arms
    for i, s in enumerate((1.0, -1.0)):
        side = "l" if s > 0 else "r"
        sh = top - u * body.neck + np.array([0.0, s * (body.torso_half[1] + body.r_uarm), 0.0])
        d1 = _dir(p.shoulder[i], s, ARM_ABDUCTION)
        d2 = _dir(p.shoulder[i] + p.elbow[i], s, ARM_ABDUCTION)
        el = sh + body.uarm * d1
        wr = el + body.farm * d2
        cap(f"uarm_{side}", sh, el)
        cap(f"farm_{side}", el, wr)
        out[f"hand_{side}"] = (to_world(wr + d2 * body.r_hand), np.array([1.0, 0, 0, 0]))
    for name, (a, b) in pts.items():
        wa, wb = to_world(a), to_world(b)
        q = np.zeros(4)
        mujoco.mju_quatZ2Vec(q, wb - wa)
        out[name] = ((wa + wb) / 2, q)
    return out


# ---------------------------------------------------------------------- scene building
def add_mannequin(spec: mujoco.MjSpec, cfg: dict) -> None:
    """Add the mannequin's mocap bodies (parked out of view) to a scene spec."""
    body = Body()
    park = np.array(cfg["body"]["park_xy"], float)
    for seg, (kind, _) in SEGMENTS.items():
        b = spec.worldbody.add_body()
        b.name = f"human_{seg}"
        b.mocap = True
        b.pos = [park[0], park[1], 1.0]
        g = b.add_geom()
        g.name = f"human_{seg}"
        g.type = _GTYPE[kind]
        g.size = body.geom_size(seg)
        g.contype, g.conaffinity = 0, 0
        g.group = GROUP_HUMAN
        g.rgba = [0.5, 0.5, 0.5, 1.0]


@dataclass
class Mannequin:
    """Handles to the compiled mannequin plus per-episode randomisation and posing."""
    cfg: dict
    mocap: dict                      # segment -> mocap id
    geom: dict                       # segment -> geom id
    light_id: int
    safety_cam_id: int
    body: Body = field(default_factory=Body)
    _orig: dict | None = None

    @classmethod
    def bind(cls, model: mujoco.MjModel, cfg: dict) -> "Mannequin":
        mocap = {s: int(model.body_mocapid[model.body(f"human_{s}").id]) for s in SEGMENTS}
        geom = {s: model.geom(f"human_{s}").id for s in SEGMENTS}
        return cls(cfg, mocap, geom, 0, model.camera("safety_cam").id)

    @property
    def geom_ids(self) -> np.ndarray:
        return np.array(sorted(self.geom.values()))

    # -------------------------------------------------------------- randomisation
    def randomise(self, model: mujoco.MjModel, rng: np.random.Generator) -> dict:
        """Per-episode body size, clothing colours, light and safety-camera pose jitter.
        Changes the model; call `restore` after the episode. Returns what was sampled."""
        if self._orig is None:
            c = self.safety_cam_id
            self._orig = {"size": model.geom_size.copy(), "rbound": model.geom_rbound.copy(),
                          "pos": model.geom_pos.copy(), "quat": model.geom_quat.copy(),
                          "aabb": model.geom_aabb.copy(), "rgba": model.geom_rgba.copy(),
                          "light_diffuse": model.light_diffuse.copy(), "light_dir": model.light_dir.copy(),
                          "cam_pos": model.cam_pos[c].copy(), "cam_quat": model.cam_quat[c].copy()}
        bc, ac, sc = self.cfg["body"], self.cfg["appearance"], self.cfg["safety_camera"]
        self.body = Body(_u(rng, bc["height"]), _u(rng, bc["limb_scale"]), _u(rng, bc["limb_scale"]),
                         _u(rng, bc["width_scale"]))
        colours = {k: _hsv(rng, ac[f"{k}_hsv"]) for k in ("shirt", "trousers", "skin")}
        for seg, (kind, cloth) in SEGMENTS.items():
            g = self.geom[seg]
            size = self.body.geom_size(seg)
            model.geom_size[g] = size
            if kind == "box":
                half = size
            elif kind == "sphere":
                half = np.full(3, size[0])
            else:
                half = np.array([size[0], size[0], size[0] + size[1]])
            model.geom_aabb[g] = np.concatenate([np.zeros(3), half])
            model.geom_rbound[g] = float(np.linalg.norm(half)) if kind == "box" else float(half[2])
            model.geom_rgba[g] = colours[cloth]
        lum = _u(rng, ac["light_diffuse"])
        tilt, az = np.deg2rad(_u(rng, ac["light_tilt_deg"])), rng.uniform(0, 2 * np.pi)
        ldir = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
        model.light_diffuse[self.light_id] = lum
        model.light_dir[self.light_id] = ldir
        c = self.safety_cam_id
        dp = rng.uniform(-1, 1, 3) * sc["jitter_pos"]
        drpy = np.deg2rad(rng.uniform(-1, 1, 3) * sc["jitter_rot_deg"])
        from sim.scene import rpy_to_mat
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, self._orig["cam_quat"])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R0.reshape(3, 3) @ rpy_to_mat(drpy)).ravel())
        model.cam_pos[c] = self._orig["cam_pos"] + dp
        model.cam_quat[c] = q
        return {"height": self.body.height, "limb_arm": self.body.limb_arm, "limb_leg": self.body.limb_leg,
                "width": self.body.width, "colours": colours, "light_diffuse": lum, "light_dir": ldir.tolist(),
                "cam_jitter_pos": dp.tolist(), "cam_jitter_rpy_deg": np.rad2deg(drpy).tolist()}

    def restore(self, model: mujoco.MjModel) -> None:
        if self._orig is None:
            return
        o, c = self._orig, self.safety_cam_id
        model.geom_size[:], model.geom_rbound[:], model.geom_aabb[:] = o["size"], o["rbound"], o["aabb"]
        model.geom_pos[:], model.geom_quat[:] = o["pos"], o["quat"]
        model.geom_rgba[:] = o["rgba"]
        model.light_diffuse[:], model.light_dir[:] = o["light_diffuse"], o["light_dir"]
        model.cam_pos[c], model.cam_quat[c] = o["cam_pos"], o["cam_quat"]
        self.body = Body()

    # -------------------------------------------------------------- posing
    def apply(self, pose: Pose | None, data: mujoco.MjData) -> None:
        """Write the segment poses into data.mocap_*; None parks the mannequin out of view."""
        if pose is None:
            park = self.cfg["body"]["park_xy"]
            for seg, mid in self.mocap.items():
                data.mocap_pos[mid] = [park[0], park[1], 1.0]
                data.mocap_quat[mid] = [1.0, 0, 0, 0]
            return
        for seg, (pos, quat) in segment_poses(self.body, pose).items():
            mid = self.mocap[seg]
            data.mocap_pos[mid] = pos
            data.mocap_quat[mid] = quat


# ---------------------------------------------------------------------- ground truth
ZONES = ("safe", "slow", "stop")
SEP_DISTMAX = 100.0                    # m, search radius; larger than the cell, never binding when present


def zone_code(sep: float, zones_cfg: dict) -> int:
    """Index into ZONES: stop if sep < stop_m, else slow if sep < slow_m, else safe."""
    return 2 if sep < zones_cfg["stop_m"] else 1 if sep < zones_cfg["slow_m"] else 0


def separation(model, data, man: "Mannequin", robot_geoms) -> tuple[float, int]:
    """Exact ground-truth distance (m) from the mannequin to the robot, over all pairs of human
    geoms and robot link collision geoms (convex hulls, incl. the base) + peg, and the index in
    SEGMENTS of the nearest human segment. Negative = penetration."""
    best, seg = np.inf, -1
    for i, s in enumerate(SEGMENTS):
        for r in robot_geoms:
            x = mujoco.mj_geomDistance(model, data, man.geom[s], int(r), SEP_DISTMAX, None)
            if x < best:
                best, seg = x, i
    return float(best), seg


# ---------------------------------------------------------------------- motion along a path
@dataclass
class PathMotion:
    """Straight walk/run from a to b starting at t0: trapezoidal speed (accel, cruise, decel)."""
    a: np.ndarray
    b: np.ndarray
    t0: float
    v: float
    acc: float
    dec: float

    def __post_init__(self):
        self.L = float(np.linalg.norm(self.b - self.a))
        self.u = (self.b - self.a) / max(self.L, 1e-9)
        ta, td = self.v / self.acc, self.v / self.dec
        da, dd = 0.5 * self.v * ta, 0.5 * self.v * td
        if da + dd > self.L:                         # never reaches cruise speed
            self.v = float(np.sqrt(2 * self.L * self.acc * self.dec / (self.acc + self.dec)))
            ta, td = self.v / self.acc, self.v / self.dec
            da, dd = 0.5 * self.v * ta, 0.5 * self.v * td
        self.ta, self.td, self.da, self.dd = ta, td, da, dd
        self.tc = (self.L - da - dd) / self.v
        self.t_arrive = self.t0 + ta + self.tc + td

    def s_v(self, t: float) -> tuple[float, float]:
        """Distance travelled and current speed."""
        tau = t - self.t0
        if tau <= 0:
            return 0.0, 0.0
        if tau < self.ta:
            return 0.5 * self.acc * tau**2, self.acc * tau
        tau -= self.ta
        if tau < self.tc:
            return self.da + self.v * tau, self.v
        tau -= self.tc
        if tau < self.td:
            return self.da + self.v * self.tc + self.v * tau - 0.5 * self.dec * tau**2, self.v - self.dec * tau
        return self.L, 0.0


def gait(s: float, v: float, v_cruise: float, body: Body, run: bool) -> dict:
    """Joint angles of a simple walking/running cycle at distance s and speed v."""
    amp = min(1.0, v / max(v_cruise, 1e-6)) if v > 0 else 0.0
    cycle = (1.2 if run else 0.8) * body.height
    ph = 2 * np.pi * s / cycle
    hip_a, sh_a = np.deg2rad(35 if run else 25), np.deg2rad(35 if run else 20)
    knee_a = np.deg2rad(85 if run else 55)
    hips, knees, shs = [], [], []
    for off in (0.0, np.pi):
        hips.append(amp * hip_a * np.sin(ph + off))
        knees.append(amp * knee_a * max(0.0, np.sin(ph + off + np.pi / 2)) + np.deg2rad(5))
        shs.append(0.05 + amp * sh_a * np.sin(ph + off + np.pi))
    elbow = np.deg2rad(90 if run else 15) * amp + 0.1
    return {"hip": tuple(hips), "knee": tuple(knees), "shoulder": tuple(shs), "elbow": (elbow, elbow),
            "lean": amp * np.deg2rad(12 if run else 3)}


# ---------------------------------------------------------------------- behaviours
@dataclass
class Behaviour:
    kind: str
    params: dict = field(default_factory=dict)
    body: Body = field(default_factory=Body)
    path: PathMotion | None = None
    run: bool = False

    def pose(self, t: float) -> Pose | None:
        if self.path is None:
            return None
        s, v = self.path.s_v(t)
        xy = self.path.a + s * self.path.u
        heading = float(np.arctan2(self.path.u[1], self.path.u[0]))
        j = gait(s, v, self.path.v, self.body, self.run)
        p = Pose(xy, heading, **j)
        if t >= self.path.t_arrive:
            self.after_arrival(p, t - self.path.t_arrive)
        return p

    def after_arrival(self, p: Pose, tau: float) -> None:
        pass

    def to_dict(self) -> dict:
        out = {"human_type": self.kind}
        for k, v in self.params.items():
            out[k] = v.tolist() if isinstance(v, np.ndarray) else v
        if self.path is not None:
            out["arrive_time"] = self.path.t_arrive
        return out


class H3Reach(Behaviour):
    """After arriving, leans forward and points one straight arm at a point above the hole
    (`reach_target_z`), i.e. reaches toward the working arm while the feet stay put."""

    def reach_angle(self, lean: float) -> float:
        q, bd = self.params, self.body
        pelvis_z = bd.hip_dz + bd.thigh + bd.shin + bd.r_shin
        arm_len = bd.torso_len - bd.neck
        sh_fwd = arm_len * np.sin(lean)
        sh_z = pelvis_z + bd.pelvis_half[2] + arm_len * np.cos(lean)
        horiz = float(np.linalg.norm(self.path.b - np.asarray(q["hole_xy"]))) - sh_fwd
        return float(np.arctan2(horiz, sh_z - q["reach_target_z"]))

    def after_arrival(self, p, tau):
        q = self.params
        s = _min_jerk((tau - q["reach_after"]) / q["reach_duration"])
        if s <= 0:
            return
        lean = np.deg2rad(q["reach_lean_deg"])
        i = 0 if q["side"] == "left" else 1
        sh = list(p.shoulder)
        el = list(p.elbow)
        sh[i] = (1 - s) * sh[i] + s * self.reach_angle(lean)
        el[i] = (1 - s) * el[i]
        p.shoulder, p.elbow = tuple(sh), tuple(el)
        p.lean = s * lean


class H4Crouch(Behaviour):
    def after_arrival(self, p, tau):
        q = self.params
        s = _min_jerk(tau / q["crouch_duration"])
        hip, knee = np.deg2rad(q["crouch_hip_deg"]), np.deg2rad(q["crouch_knee_deg"])
        p.hip = (s * hip, s * hip)
        p.knee = (s * knee, s * knee)
        p.lean = s * 0.45 * hip
        p.shoulder = (s * 0.6, s * 0.6)
        p.elbow = (0.1 + s * 0.5, 0.1 + s * 0.5)


def _approach(hole, dist_start, dist_stop, angle):
    u = np.array([np.cos(angle), np.sin(angle)])
    return hole + dist_start * u, hole + dist_stop * u


def make_behaviour(kind: str, cfg: dict, rng: np.random.Generator, body: Body, hole_xy) -> Behaviour:
    """Sample behaviour `kind` from cfg['behaviours'][kind] using the episode's human stream."""
    if kind not in HUMAN_TYPES:
        raise ValueError(kind)
    c = cfg["behaviours"][kind]
    hole = np.asarray(hole_xy, float)
    walk = dict(acc=1.5, dec=1.5)
    if kind == "H0":
        return Behaviour(kind, body=body)
    t0, v = _u(rng, c["onset"]), _u(rng, c["speed"])
    if kind == "H1":
        th = np.deg2rad(_u(rng, c["pass_angle_deg"]))
        d = _u(rng, c["pass_dist"])
        sign = float(rng.choice([-1.0, 1.0]))
        ctr = hole + d * np.array([np.cos(th), np.sin(th)])
        tan = sign * np.array([-np.sin(th), np.cos(th)])
        a, b = ctr - c["half_length"] * tan, ctr + c["half_length"] * tan
        return Behaviour(kind, {"onset": t0, "speed": v, "pass_dist": d, "pass_angle_deg": float(np.rad2deg(th)),
                                "start_xy": a, "end_xy": b}, body, PathMotion(a, b, t0, v, **walk))
    if kind == "H5":
        cam = np.array(cfg["safety_camera"]["nominal_pos"][:2], float)
        obs = np.array(cfg["obstacle"]["xy"], float)
        ray = (obs - cam) / np.linalg.norm(obs - cam)
        behind = _u(rng, c["behind"])
        b = obs + behind * ray
        u = (b - hole) / np.linalg.norm(b - hole)
        a = hole + c["start_dist"] * u
        return Behaviour(kind, {"onset": t0, "speed": v, "behind": behind, "start_xy": a, "end_xy": b},
                         body, PathMotion(a, b, t0, v, **walk))
    ang = np.deg2rad(_u(rng, c["angle_deg"]))
    stop = _u(rng, c["stop_dist"])
    a, b = _approach(hole, c["start_dist"], stop, ang)
    p = {"onset": t0, "speed": v, "angle_deg": float(np.rad2deg(ang)), "stop_dist": stop, "start_xy": a, "end_xy": b}
    if kind == "H2":
        return Behaviour(kind, p, body, PathMotion(a, b, t0, v, **walk))
    if kind == "H3":
        p.update(side=str(rng.choice(["left", "right"])), reach_after=_u(rng, c["reach_after"]),
                 reach_duration=_u(rng, c["reach_duration"]), reach_target_z=_u(rng, c["reach_target_z"]),
                 reach_lean_deg=_u(rng, c["reach_lean_deg"]), hole_xy=hole)
        return H3Reach(kind, p, body, PathMotion(a, b, t0, v, **walk))
    if kind == "H4":
        p.update(crouch_duration=_u(rng, c["crouch_duration"]), crouch_hip_deg=_u(rng, c["crouch_hip_deg"]),
                 crouch_knee_deg=_u(rng, c["crouch_knee_deg"]))
        return H4Crouch(kind, p, body, PathMotion(a, b, t0, v, **walk))
    # H6: running, hard stop
    return Behaviour(kind, p, body, PathMotion(a, b, t0, v, acc=4.0, dec=6.0), run=True)


def peg_camera_groups(scene) -> tuple:
    """Extra geom groups the peg depth camera shows: the human group when the layer is on and
    `peg_camera_sees_human` is set, else none (unchanged peg camera)."""
    h = getattr(scene, "human", None)
    return (GROUP_HUMAN,) if h is not None and h.cfg.get("peg_camera_sees_human", False) else ()


# ---------------------------------------------------------------------- test_shift
def _box_in_view(model, cam_id, centre, margin_px, width, height, fovy_deg) -> bool:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.cam_quat[cam_id])
    p = R.reshape(3, 3).T @ (np.asarray(centre) - model.cam_pos[cam_id])
    if p[2] >= -0.1:
        return False
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2)
    u, v = f * p[0] / -p[2] + width / 2, -f * p[1] / -p[2] + height / 2
    return margin_px <= u <= width - margin_px and margin_px <= v <= height - margin_px


def _rect_gap(lo, hi, c, half) -> float:
    """Horizontal gap between an axis-aligned footprint (centre c, half sizes) and a rectangle."""
    d = np.maximum(np.maximum(np.asarray(lo) - (c + half), (c - half) - np.asarray(hi)), 0.0)
    return float(np.linalg.norm(d))


def apply_shift(shift: dict, scene, rng: np.random.Generator, safety_cam, sc_cfg: dict):
    """Apply one test_shift condition to the episode (after randomise, before the first frame).
    Returns (metadata, safety-camera config for the depth noise). Undone by Mannequin.restore."""
    kind, c, m, hm = shift["kind"], shift["cfg"], scene.model, scene.human
    cam = hm.safety_cam_id
    meta = {"kind": kind, "calib_cam_pos": m.cam_pos[cam].tolist(), "calib_cam_quat": m.cam_quat[cam].tolist()}
    if kind == "shift_scene":
        n = int(rng.integers(c["boxes"][0], c["boxes"][1] + 1))
        boxes = []
        for i in range(n):
            for _ in range(1000):
                half = np.array([_u(rng, c["side"]) for _ in range(3)]) / 2
                xy = np.array([_u(rng, c["region_x"]), _u(rng, c["region_y"])])
                lo, hi = c["robot_zone"]
                if _rect_gap(lo, hi, xy, half[:2]) < c["robot_clearance"]:
                    continue
                o = hm.cfg["obstacle"]
                olo, ohi = np.subtract(o["xy"], o["size"][:2]), np.add(o["xy"], o["size"][:2])
                if _rect_gap(olo, ohi, xy, half[:2]) < c["obstacle_clearance"]:
                    continue
                if _box_in_view(m, cam, [xy[0], xy[1], half[2]], c["image_margin_px"], sc_cfg["width"],
                                sc_cfg["height"], sc_cfg["fovy_deg"]):
                    break
            else:
                raise RuntimeError("no valid clutter position")
            g = m.geom(f"clutter_{i}").id
            m.geom_size[g], m.geom_pos[g] = half, [xy[0], xy[1], half[2]]
            m.geom_aabb[g] = np.concatenate([np.zeros(3), half])
            m.geom_rbound[g] = float(np.linalg.norm(half))
            m.geom_rgba[g] = _hsv(rng, c["hsv"])
            boxes.append({"xy": xy.tolist(), "half": half.tolist(), "rgba": m.geom_rgba[g].tolist()})
        meta["boxes"] = boxes
    elif kind == "shift_camera":
        ax = rng.standard_normal(3)
        ax /= np.linalg.norm(ax)
        ang = np.deg2rad(_u(rng, c["rot_deg"]))
        dq = np.array([np.cos(ang / 2), *(np.sin(ang / 2) * ax)])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, m.cam_quat[cam].copy(), dq)          # rotate in the camera frame
        dt = rng.standard_normal(3)
        dt *= _u(rng, c["trans_m"]) / np.linalg.norm(dt)
        m.cam_pos[cam], m.cam_quat[cam] = m.cam_pos[cam] + dt, q
        meta.update(rot_deg=float(np.rad2deg(ang)), rot_axis=ax.tolist(), trans=dt.tolist())
    elif kind == "shift_depth":
        sc_cfg = {**sc_cfg, "noise_k": _u(rng, c["noise_k"]), "dropout_prob": _u(rng, c["dropout_prob"])}
        meta.update(noise_k=sc_cfg["noise_k"], dropout_prob=sc_cfg["dropout_prob"])
        if c.get("dark_dropout") and safety_cam is not None:
            safety_cam.dark = {**c["dark_dropout"], "rng": rng}
            meta["dark_dropout"] = c["dark_dropout"]
    else:
        raise ValueError(kind)
    meta["true_cam_pos"], meta["true_cam_quat"] = m.cam_pos[cam].tolist(), m.cam_quat[cam].tolist()
    return meta, sc_cfg
