"""Builds the simulated Franka Panda (MuJoCo) peg-in-hole scene.

Adds to the vendored menagerie `panda_nohand.xml`:
  * a peg body (adapter disc + cylinder) welded to the flange, with the F/T site
    `ft_site` at the flange/peg interface and MJCF <force>/<torque> sensors there;
  * a fixture with a round hole (polygonal ring of boxes + 45 deg entry chamfer);
  * a fixed external depth camera whose TRUE pose = nominal pose + deliberate offset;
  * only when configs/human.yaml has `enabled: true`: the kinematic human mannequin
    (sim/human.py), a static obstacle, a larger floor and the wide `safety_cam`. With the
    layer off the spec is untouched, so the compiled model is the same as before.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PANDA_XML = ROOT / "assets" / "franka_emika_panda" / "panda_nohand.xml"
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

# Geom groups: 0 = static environment, 1 = peg, 2/3 = panda visual/collision, 4 = human,
# 5 = clutter added after background capture (test_shift_scene).
GROUP_ENV, GROUP_PEG = 0, 1
GROUP_CLUTTER = 5          # objects added after background capture (test_shift_scene only)


def load_config(name: str) -> dict:
    with open(ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def rpy_to_mat(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def lookat_mat(pos, target) -> np.ndarray:
    """MuJoCo camera frame: x right, y up, z backward (camera looks along -z)."""
    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(m).ravel())
    return q


def nominal_camera_pose(sensor_cfg: dict):
    """Camera pose the integrator believes (before calibration)."""
    d = sensor_cfg["depth"]
    return np.array(d["nominal_pos"], float), lookat_mat(d["nominal_pos"], d["nominal_lookat"])


def true_camera_pose(sensor_cfg: dict):
    """Actual (simulated) mounting = nominal + deliberate offset."""
    d = sensor_cfg["depth"]
    p, r = nominal_camera_pose(sensor_cfg)
    r_true = r @ rpy_to_mat(np.deg2rad(d["true_offset_rpy_deg"]))
    return p + np.array(d["true_offset_pos"], float), r_true


@dataclass
class Scene:
    model: mujoco.MjModel
    task_cfg: dict
    sensor_cfg: dict
    arm_qadr: np.ndarray
    arm_dofadr: np.ndarray
    ft_site: int
    tip_site: int
    peg_body: int
    fixture_body: int
    cam_id: int
    peg_geoms: np.ndarray
    fixture_geoms: np.ndarray
    peg_mass: float          # ground truth, for tests only
    peg_com: np.ndarray      # ground truth CoM in ft_site frame, for tests only
    tip_offset: np.ndarray   # peg tip in ft_site frame (known peg geometry)
    gain_fault: np.ndarray = field(default_factory=lambda: np.ones(7))  # M2 injector, per joint
    kin_model: mujoco.MjModel | None = None  # nominal-geometry copy for planner/monitor kinematics;
                                             # fault injectors never modify it
    human: object | None = None              # sim.human.Mannequin when the human layer is enabled
    robot_geoms: np.ndarray | None = None    # panda collision geoms + peg (human layer only)

    @property
    def hole_bottom_z(self) -> float:
        h = self.task_cfg["hole"]
        return h["top_z"] - h["depth"]

    def hole_xy(self) -> np.ndarray:
        return self.model.body_pos[self.fixture_body, :2].copy()

    def set_hole_xy(self, xy) -> None:
        self.model.body_pos[self.fixture_body, :2] = xy

    def set_peg_friction(self, mu: float) -> None:
        for g in np.concatenate([self.peg_geoms, self.fixture_geoms]):
            self.model.geom_friction[g, 0] = mu

    def set_stiffness(self, scale: float) -> None:
        """Scale joint servo stiffness/damping (compliant mode for insertion)."""
        if not hasattr(self, "_gain0"):
            self._gain0 = self.model.actuator_gainprm[:7, 0].copy()
            self._bias0 = self.model.actuator_biasprm[:7, 1:3].copy()
        # gain_fault scales only the command (gain) term: a weak amplifier -> joint under-reaches
        self.model.actuator_gainprm[:7, 0] = self._gain0 * scale * self.gain_fault
        self.model.actuator_biasprm[:7, 1] = self._bias0[:, 0] * scale
        self.model.actuator_biasprm[:7, 2] = self._bias0[:, 1] * np.sqrt(scale)

    def reset(self, data: mujoco.MjData, q=HOME_Q) -> None:
        self.set_stiffness(1.0)
        mujoco.mj_resetData(self.model, data)
        data.qpos[self.arm_qadr] = q
        data.ctrl[:7] = q
        mujoco.mj_forward(self.model, data)


def _add_ring(body, name, r_in, thickness, z0, z1, n, rgba):
    half_w = (r_in + thickness) * np.tan(np.pi / n) + 1e-4
    for k in range(n):
        a = 2 * np.pi * k / n
        rc = r_in + thickness / 2
        g = body.add_geom()
        g.name = f"{name}_{k}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [thickness / 2, half_w, (z1 - z0) / 2]
        g.pos = [rc * np.cos(a), rc * np.sin(a), (z0 + z1) / 2]
        g.quat = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        g.rgba = rgba
        g.group = GROUP_ENV


def _add_chamfer(body, name, r_in, c, top, n, rgba, t=0.004):
    """45 deg facets: inner face from (r_in, top-c) to (r_in+c, top)."""
    half_w = (r_in + c + t) * np.tan(np.pi / n) + 1e-4
    half_len = c * np.sqrt(2) / 2
    nrm = np.array([-1.0, 1.0]) / np.sqrt(2)             # (radial, z) inward-up normal
    face_c = np.array([r_in + c / 2, top - c / 2])
    ctr = face_c - nrm * t / 2
    for k in range(n):
        a = 2 * np.pi * k / n
        # local box: x = thickness (along normal), z = along the face; rotate about local y by +45 deg
        rz = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
        ry = np.array([np.cos(np.pi / 8), 0, np.sin(np.pi / 8), 0])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, rz, ry)
        g = body.add_geom()
        g.name = f"{name}_{k}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [t / 2, half_w, half_len]
        g.pos = [ctr[0] * np.cos(a), ctr[0] * np.sin(a), ctr[1]]
        g.quat = q
        g.rgba = rgba
        g.group = GROUP_ENV


def build_scene(task_cfg: dict | None = None, sensor_cfg: dict | None = None,
                human_cfg: dict | None = None) -> Scene:
    task_cfg = task_cfg or load_config("task.yaml")
    sensor_cfg = sensor_cfg or load_config("sensors.yaml")
    human_cfg = human_cfg if human_cfg is not None else load_config("human.yaml")
    human_on = bool(human_cfg.get("enabled", False))
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    spec.option.timestep = task_cfg["sim"]["timestep"]
    spec.visual.global_.offwidth = max(640, sensor_cfg["depth"]["width"])
    spec.visual.global_.offheight = max(480, sensor_cfg["depth"]["height"])

    for i in range(1, 8):
        spec.body(f"link{i}").gravcomp = 1.0

    # --- peg + F/T site -------------------------------------------------
    p = task_cfg["peg"]
    att = spec.body("attachment")
    peg = att.add_body()
    peg.name = "peg"
    s = peg.add_site()
    s.name = "ft_site"
    s.size = [0.005, 0, 0]
    adapter = peg.add_geom()
    adapter.name = "peg_adapter"
    adapter.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    adapter.size = [p["adapter_radius"], p["adapter_length"] / 2, 0]
    adapter.pos = [0, 0, p["adapter_length"] / 2]
    adapter.mass = p["adapter_mass"]
    adapter.rgba = [0.2, 0.2, 0.2, 1]
    adapter.group = GROUP_PEG
    cyl = peg.add_geom()
    cyl.name = "peg_cyl"
    cyl.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    cyl.size = [p["radius"], p["length"] / 2, 0]
    cyl.pos = [0, 0, p["adapter_length"] + p["length"] / 2]
    cyl_mass = p["density"] * np.pi * p["radius"] ** 2 * p["length"]
    cyl.mass = cyl_mass
    cyl.rgba = [0.8, 0.5, 0.1, 1]
    cyl.group = GROUP_PEG
    tip_z = p["adapter_length"] + p["length"]
    tip = peg.add_site()
    tip.name = "peg_tip"
    tip.pos = [0, 0, tip_z]
    tip.size = [0.002, 0, 0]

    for typ, nm in [(mujoco.mjtSensor.mjSENS_FORCE, "ft_force"), (mujoco.mjtSensor.mjSENS_TORQUE, "ft_torque")]:
        sn = spec.add_sensor()
        sn.name = nm
        sn.type = typ
        sn.objtype = mujoco.mjtObj.mjOBJ_SITE
        sn.objname = "ft_site"

    # --- environment ------------------------------------------------------
    wb = spec.worldbody
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [2, 2, 0.05]
    floor.rgba = [0.6, 0.6, 0.65, 1]
    floor.group = GROUP_ENV
    light = wb.add_light()
    light.pos = [0.5, 0, 2.0]
    light.dir = [0, 0, -1]

    h = task_cfg["hole"]
    r_in = p["radius"] + h["clearance"]
    top, bottom, c, n = h["top_z"], h["top_z"] - h["depth"], h["chamfer"], h["n_segments"]
    fix = wb.add_body()
    fix.name = "fixture"
    fix.pos = [h["nominal_xy"][0], h["nominal_xy"][1], 0]
    grey = [0.45, 0.47, 0.5, 1]
    base = fix.add_geom()
    base.name = "fixture_base"
    base.type = mujoco.mjtGeom.mjGEOM_BOX
    outer = r_in + c + h["wall_thickness"]
    base.size = [outer, outer, bottom / 2]
    base.pos = [0, 0, bottom / 2]
    base.rgba = grey
    base.group = GROUP_ENV
    _add_ring(fix, "hole_wall", r_in, h["wall_thickness"], bottom, top - c, n, grey)
    _add_ring(fix, "hole_top", r_in + c, h["wall_thickness"], top - c, top, n, grey)
    _add_chamfer(fix, "hole_chamfer", r_in, c, top, n, grey)

    # --- depth camera (true pose includes the deliberate mounting offset) ---
    cpos, cmat = true_camera_pose(sensor_cfg)
    cam = wb.add_camera()
    cam.name = "depth_cam"
    cam.pos = cpos
    cam.quat = mat_to_quat(cmat)
    cam.fovy = sensor_cfg["depth"]["fovy_deg"]

    if human_on:
        _add_human_layer(spec, human_cfg, floor)

    model = spec.compile()
    kin_model = spec.compile()
    jid = [model.joint(j).id for j in ARM_JOINTS]
    peg_geoms = np.array([model.geom("peg_adapter").id, model.geom("peg_cyl").id])
    fb = model.body("fixture").id
    fixture_geoms = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] == fb])
    tot = p["adapter_mass"] + cyl_mass
    com = np.array([0, 0, (p["adapter_mass"] * p["adapter_length"] / 2
                           + cyl_mass * (p["adapter_length"] + p["length"] / 2)) / tot])
    human = robot_geoms = None
    if human_on:
        from sim.human import Mannequin
        human = Mannequin.bind(model, human_cfg)
        panda_col = [g for g in range(model.ngeom) if model.geom_group[g] == 3]
        robot_geoms = np.array(sorted(panda_col + peg_geoms.tolist()))
    return Scene(
        model=model, task_cfg=task_cfg, sensor_cfg=sensor_cfg, human=human, robot_geoms=robot_geoms,
        arm_qadr=model.jnt_qposadr[jid], arm_dofadr=model.jnt_dofadr[jid],
        ft_site=model.site("ft_site").id, tip_site=model.site("peg_tip").id,
        peg_body=model.body("peg").id, fixture_body=fb, cam_id=model.camera("depth_cam").id,
        peg_geoms=peg_geoms, fixture_geoms=fixture_geoms,
        peg_mass=float(tot), peg_com=com, tip_offset=np.array([0, 0, tip_z]), kin_model=kin_model,
    )


def _add_human_layer(spec: mujoco.MjSpec, hcfg: dict, floor) -> None:
    """Mannequin, obstacle, bigger floor and the safety camera (human layer only)."""
    from sim.human import add_mannequin
    floor.size = [3.0, 3.0, 0.05]
    add_mannequin(spec, hcfg)
    o = hcfg["obstacle"]
    ob = spec.worldbody.add_geom()
    ob.name = "obstacle"
    ob.type = mujoco.mjtGeom.mjGEOM_BOX
    ob.size = o["size"]
    ob.pos = [o["xy"][0], o["xy"][1], o["size"][2]]
    ob.rgba = o["rgba"]
    ob.contype, ob.conaffinity = 0, 0
    ob.group = GROUP_ENV
    for i in range(hcfg.get("clutter_slots", 0)):   # test_shift_scene boxes, parked out of view
        b = spec.worldbody.add_geom()
        b.name = f"clutter_{i}"
        b.type = mujoco.mjtGeom.mjGEOM_BOX
        b.size = [0.1, 0.1, 0.1]
        b.pos = [hcfg["body"]["park_xy"][0] + 3.0 * (i + 1), hcfg["body"]["park_xy"][1], 0.1]
        b.contype, b.conaffinity = 0, 0
        b.group = GROUP_CLUTTER                    # not in the background (group 0) or any mask
    c = hcfg["safety_camera"]
    cam = spec.worldbody.add_camera()
    cam.name = "safety_cam"
    cam.pos = c["nominal_pos"]
    cam.quat = mat_to_quat(lookat_mat(c["nominal_pos"], c["nominal_lookat"]))
    cam.fovy = c["fovy_deg"]
