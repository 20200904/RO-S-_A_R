"""Runs simulated Franka Panda (MuJoCo) episodes and sensor-calibration procedures.

Row k of the 100 Hz streams has timestamp t = (k+1)/100 s: the joint command was issued at
t - 10 ms, and states/F-T are sampled after the physics steps that end at t.
Depth frames are captured every 10th row (10 Hz) and arrive `depth.delay` later.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from sim.controller import DLSIK, JointCommander, min_jerk
from sim.scene import HOME_Q, ROOT, Scene, nominal_camera_pose
from sim.sensors import camera_calibration as camcal
from sim.sensors import ft_calibration as ftcal
from sim.sensors.depth import DepthCamera, estimate_tip
from sim.sensors.ft import contact_wrench_on_body, read_wrench, wrench_at_point
from sim.sensors.health import SensorHealth
from sim.sensors.noise import DepthNoise, EncoderNoise, FTNoise
from sim.sensors.sync import hold_latest
from sim.faults import make_fault
from sim.scene import load_config
from sim.task_peg import PHASES, make_plan

CALIB_PATH = ROOT / "results" / "calibration.json"


def episode_rng(base_seed: int, index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(base_seed), int(index)]))


RNG_STREAMS = ("task", "ft", "enc", "depth", "fault")


def episode_rngs(base_seed: int, index: int) -> dict:
    """Independent streams per purpose, so a faulty episode and the nominal episode with the
    same index share hole position, friction and every sensor-noise sample exactly."""
    ss = np.random.SeedSequence([int(base_seed), int(index)])
    return {name: np.random.default_rng(c) for name, c in zip(RNG_STREAMS, ss.spawn(len(RNG_STREAMS)))}


class Rig:
    """One simulated robot + sensors. Owns the MjData, noise models and the depth renderer."""

    def __init__(self, scene: Scene, rng, camera: DepthCamera | None = None):
        """rng: a dict of Generators from `episode_rngs`, or one Generator (children are spawned)."""
        if not isinstance(rng, dict):
            rng = dict(zip(RNG_STREAMS, [rng] + rng.spawn(len(RNG_STREAMS) - 1)))
        self.sc = scene
        self.m = scene.model
        self.d = mujoco.MjData(self.m)
        self.rng = rng["task"]
        scfg = scene.sensor_cfg
        self.ctrl_dt = 1.0 / scene.task_cfg["sim"]["control_hz"]
        self.nsub = int(round(self.ctrl_dt / self.m.opt.timestep))
        self.ft_noise = FTNoise(scfg["ft"], rng["ft"], self.ctrl_dt)
        self.enc_noise = EncoderNoise(scfg["encoder"], rng["enc"])
        self.depth_noise = DepthNoise(scfg["depth"], rng["depth"])
        # planner / monitor kinematics use the nominal-geometry model (unaffected by injected faults)
        self.ik = DLSIK(scene.kin_model, scene.tip_site, scene.arm_qadr, scene.arm_dofadr, HOME_Q)
        self.cam = camera
        _, self.R_down = self.ik.fk(HOME_Q)
        start = np.array(scene.task_cfg["start_tip"], float)
        self.q_ready = self.ik.solve(HOME_Q, start, self.R_down, iters=300)
        self.sc.reset(self.d, self.q_ready)
        self.q_cmd = self.q_ready.copy()
        self.p_home = self.ik.fk(self.q_ready)[0]
        self.background = None
        self.t = 0.0

    # ------------------------------------------------------------------ low level
    def tick(self, q_exec: np.ndarray, stiffness: float = 1.0) -> dict:
        self.sc.set_stiffness(stiffness)
        self.d.ctrl[:7] = q_exec
        # The F/T reading is the mean over the physics substeps of one control period,
        # i.e. the anti-aliasing average a real F/T DAQ applies before 100 Hz sampling.
        w_sum = np.zeros(6)
        for _ in range(self.nsub):
            qvel_prev = self.d.qvel.copy()
            mujoco.mj_step(self.m, self.d)
            self._sync_acc_sensors((self.d.qvel - qvel_prev) / self.m.opt.timestep)
            w_sum += read_wrench(self.m, self.d)
        self.t += self.ctrl_dt
        q = self.d.qpos[self.sc.arm_qadr].copy()
        qd = self.d.qvel[self.sc.arm_dofadr].copy()
        q_rep, qd_rep = self.enc_noise.apply(q, qd)
        return {"q": q, "qd": qd, "q_rep": q_rep, "qd_rep": qd_rep,
                "ft": self.ft_noise.apply(w_sum / self.nsub)}

    def _sync_acc_sensors(self, qacc_eff: np.ndarray) -> None:
        """With the implicitfast integrator MuJoCo evaluates acceleration-based sensors
        (<force>, <torque>) from the explicit qacc, which ignores the implicitly integrated
        actuator damping and shows inertial loads the arm never has. Re-evaluate them at the
        current state using the acceleration the arm actually had over the last step."""
        mujoco.mj_forward(self.m, self.d)
        self.d.qacc[:] = qacc_eff
        mujoco.mj_rnePostConstraint(self.m, self.d)
        mujoco.mj_sensorAcc(self.m, self.d)

    def capture_depth(self) -> np.ndarray:
        return self.depth_noise.apply(self.cam.render(self.d))

    def capture_background(self) -> np.ndarray:
        """Background model of the static scene (arm parked out of view), averaged and
        noise-free as if many frames were averaged."""
        self.background = self.cam.render(self.d, env_only=True)
        return self.background

    def move_tip(self, p: np.ndarray, R: np.ndarray, duration: float, settle: float = 0.0):
        """Min-jerk move of the peg tip to pose (p, R); returns the samples recorded while settling."""
        p0, R0 = self.ik.fk(self.q_cmd)
        n = max(1, int(round(duration / self.ctrl_dt)))
        for k in range(n):
            s = min_jerk((k + 1) / n)
            Rs = _slerp_mat(R0, R, s)
            self.q_cmd = self.ik.solve(self.q_cmd, p0 + s * (p - p0), Rs, iters=10)
            self.tick(self.q_cmd)
        self.q_cmd = self.ik.solve(self.q_cmd, p, R, iters=100)
        return [self.tick(self.q_cmd) for _ in range(int(round(settle / self.ctrl_dt)))]


def _slerp_mat(R0, R1, s):
    q0, q1, q = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q0, R0.ravel())
    mujoco.mju_mat2Quat(q1, R1.ravel())
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = (1 - s) * q0 + s * q1
    q /= np.linalg.norm(q)
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, q)
    return M.reshape(3, 3)


# ---------------------------------------------------------------------- calibration
def calibrate_ft(rig: Rig, n_poses: int, center=(0.45, 0.0, 0.35)) -> tuple[ftcal.FTCalibration, dict]:
    Rs, Ws = [], []
    for R in ftcal.calibration_orientations(rig.R_down, n_poses):
        samples = rig.move_tip(np.array(center), R, duration=1.2, settle=0.8)[-30:]
        q_rep = np.mean([s["q_rep"] for s in samples], axis=0)
        Rs.append(rig.ik.fk(q_rep)[1])         # tip and ft_site share orientation
        Ws.append(np.mean([s["ft"] for s in samples], axis=0))
    cal = ftcal.fit(Rs, Ws)
    rig.move_tip(rig.p_home, rig.R_down, 1.2)
    return cal, {"rotations": [R.tolist() for R in Rs], "wrenches": np.array(Ws).tolist()}


def calibrate_camera(rig: Rig, n_poses: int, box_min, box_max, iterations: int = 3) -> dict:
    sc = rig.sc
    dcfg = sc.sensor_cfg["depth"]
    rig.capture_background()
    p_nom, R_nom = nominal_camera_pose(sc.sensor_cfg)
    frames, fk_tips = [], []
    for p in rig.rng.uniform(box_min, box_max, size=(n_poses, 3)):
        samples = rig.move_tip(p, rig.R_down, duration=1.0, settle=0.4)
        frames.append(rig.capture_depth())
        fk_tips.append(rig.ik.fk(samples[-1]["q_rep"])[0])
    fk_tips = np.array(fk_tips)
    R_bc, p_bc = R_nom, p_nom
    for _ in range(iterations):
        est = [estimate_tip(f, rig.background, rig.cam.K, R_bc, p_bc, dcfg, sc.task_cfg["peg"])
               for f in frames]
        ok = np.array([e.ok for e in est])
        cam_pts = np.array([R_bc.T @ (e.tip_base - p_bc) for e in est])[ok]
        R_bc, p_bc = camcal.kabsch(cam_pts, fk_tips[ok])
    p_true = rig.d.cam_xpos[sc.cam_id].copy()
    R_true = rig.d.cam_xmat[sc.cam_id].reshape(3, 3).copy()
    before = camcal.pose_error(R_nom, p_nom, R_true, p_true)
    after = camcal.pose_error(R_bc, p_bc, R_true, p_true)
    res = camcal.residuals_mm(R_bc, p_bc, cam_pts, fk_tips[ok])
    rig.move_tip(rig.p_home, rig.R_down, 1.0)
    return {"R_base_cam": R_bc.tolist(), "p_base_cam": p_bc.tolist(),
            "n_poses": int(n_poses), "n_used": int(ok.sum()),
            "before": {"trans_err_mm": before[0], "rot_err_deg": before[1]},
            "after": {"trans_err_mm": after[0], "rot_err_deg": after[1]},
            "fit_residual_mm": {"median": float(np.median(res)), "max": float(res.max())}}


def run_calibration(scene: Scene, seed: int, camera: DepthCamera) -> dict:
    """Full sensor calibration session; returns a JSON-serialisable dict."""
    c = scene.sensor_cfg["calibration"]
    rig = Rig(scene, episode_rng(seed, 10_000), camera)
    ft, _ = calibrate_ft(rig, c["ft_n_poses"])
    cam = calibrate_camera(rig, c["cam_n_poses"], c["cam_box_min"], c["cam_box_max"])
    truth = {"mass": scene.peg_mass, "com": scene.peg_com.tolist(),
             "force_bias": scene.sensor_cfg["ft"]["force_bias"],
             "torque_bias": scene.sensor_cfg["ft"]["torque_bias"]}
    return {"seed": seed, "ft": ft.to_dict(), "ft_truth_for_report_only": truth, "camera": cam}


def load_calibration(path: Path = CALIB_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------- episode
def _insert_window(plan) -> tuple[float, float]:
    seg = next(sg for sg in plan.segments if sg.name == "insert")
    return seg.t0, seg.t1


def run_episode(scene: Scene, calib: dict, base_seed: int, index: int, camera: DepthCamera | None,
                fault_type: str = "N0", fault_cfg: dict | None = None, recording: dict | None = None) -> dict:
    """One peg-insertion episode, nominal or with one injected fault (sim/faults.py).
    `recording`: streams of the nominal run of the same (seed, index), needed for C2.
    Returns {'streams', 'depth', 'meta'}."""
    tcfg, scfg = scene.task_cfg, scene.sensor_cfg
    rngs = episode_rngs(base_seed, index)
    trng = rngs["task"]
    h = tcfg["hole"]
    hole_xy = np.array(h["nominal_xy"]) + trng.uniform(-1, 1, 2) * h["rand_xy"]
    belief_xy = hole_xy + trng.uniform(-1, 1, 2) * tcfg["insertion"]["planner_xy_error"]
    mu = float(trng.uniform(*h["friction_range"]))
    scene.set_hole_xy(hole_xy)
    scene.set_peg_friction(mu)

    rig = Rig(scene, rngs, camera)
    if camera is not None:
        rig.capture_background()
    ftc = ftcal.FTCalibration.from_dict(calib["ft"])
    R_bc = np.array(calib["camera"]["R_base_cam"])
    p_bc = np.array(calib["camera"]["p_base_cam"])
    health = SensorHealth(scfg["health"], scfg["ft"])

    plan = make_plan(tcfg, rig.p_home, belief_xy)
    if fault_type != "N0" and fault_cfg is None:
        fault_cfg = load_config("faults.yaml")
    fault = make_fault(fault_type, fault_cfg, rngs["fault"], rig.ctrl_dt, _insert_window(plan),
                       (scfg["depth"]["height"], scfg["depth"]["width"]), recording)
    jc = JointCommander(rig.ik, plan, rig.R_down, rig.q_ready.copy(), fault.command)
    compliant = {"align", "insert", "hold", "retract"}
    free_phases = {"settle", "approach", "align", "retract"}
    free_z = h["top_z"] + scfg["health"]["free_clearance"]
    kscale = tcfg["insertion"]["stiffness_scale"]
    n = int(round(plan.duration / rig.ctrl_dt))
    depth_every = int(round(tcfg["sim"]["control_hz"] / tcfg["sim"]["depth_hz"]))
    tip_off = scene.tip_offset
    peg_geoms, fix_geoms = set(scene.peg_geoms.tolist()), set(scene.fixture_geoms.tolist())

    S = {k: [] for k in ["t", "phase", "q_intended", "q_executed", "q_reported", "qd_reported",
                         "ft_raw", "ft_comp", "ft_comp_tip", "tip_fk_intended", "tip_fk_reported",
                         "gt_qpos", "gt_tip_pos", "gt_tip_quat", "gt_contact", "gt_contact_wrench",
                         "ft_health", "label", "sensor_fault_label"]}
    D = {k: [] for k in ["t_capture", "t_arrival", "frame", "tip_est", "n_points", "occluded",
                         "dropout_frac", "health"]}
    try:
        for k in range(n):
            fault.on_tick(k, scene, rig.d)
            tp = fault.plan_time(k)
            phase = plan.phase(tp)
            q_int, q_exe, _ = jc.step(tp, k, fault.target_offset(k))
            s = rig.tick(q_exe, kscale if phase in compliant else 1.0)
            t = rig.t
            q_rep, qd_rep = fault.report(k, s["q_rep"], s["qd_rep"])
            ft_meas = fault.ft(k, s["ft"])
            p_rep, R_rep = rig.ik.fk(q_rep)
            comp = ftc.compensate(ft_meas, R_rep)
            tip_int = rig.ik.fk(q_int)[0]
            hflags = health.update_ft(ft_meas)
            hflags.update(health.update_ft_bias(comp, phase in free_phases and tip_int[2] > free_z))
            tip_true = rig.d.site_xpos[scene.tip_site].copy()
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rig.d.site_xmat[scene.tip_site])
            contact = any((c.geom1 in peg_geoms and c.geom2 in fix_geoms) or (c.geom2 in peg_geoms and c.geom1 in fix_geoms)
                          for c in rig.d.contact[: rig.d.ncon])
            cw = contact_wrench_on_body(scene.model, rig.d, scene.peg_body, tip_true)
            act = fault.active(k)
            for key, val in [("t", t), ("phase", PHASES.index(phase)), ("q_intended", q_int), ("q_executed", q_exe),
                             ("q_reported", q_rep), ("qd_reported", qd_rep), ("ft_raw", ft_meas),
                             ("ft_comp", comp), ("ft_comp_tip", wrench_at_point(comp, tip_off)),
                             ("tip_fk_intended", tip_int), ("tip_fk_reported", p_rep),
                             ("gt_qpos", s["q"]), ("gt_tip_pos", tip_true), ("gt_tip_quat", quat),
                             ("gt_contact", contact), ("gt_contact_wrench", cw),
                             ("ft_health", SensorHealth.code(hflags)),
                             ("label", int(act and not fault.is_sensor())),
                             ("sensor_fault_label", int(act and fault.is_sensor()))]:
                S[key].append(val)
            if camera is not None and (k + 1) % depth_every == 0:
                frame = fault.depth(k, rig.capture_depth(), rngs["fault"])
                est = estimate_tip(frame, rig.background, camera.K, R_bc, p_bc, scfg["depth"], tcfg["peg"])
                dflags = health.update_depth(frame)
                for key, val in [("t_capture", t), ("t_arrival", t + scfg["depth"]["delay"]),
                                 ("frame", frame.astype(np.float16)), ("tip_est", est.tip_base),
                                 ("n_points", est.n_points), ("occluded", est.occluded),
                                 ("dropout_frac", dflags["depth_dropout_frac"]),
                                 ("health", SensorHealth.code(dflags))]:
                    D[key].append(val)
    finally:
        fault.restore(scene)

    streams = {k: np.asarray(v) for k, v in S.items()}
    depth = {k: np.asarray(v) for k, v in D.items()}
    if camera is not None and len(depth["t_capture"]):
        held, stamp = hold_latest(streams["t"], depth["t_arrival"], depth["tip_est"], depth["t_capture"])
        streams["depth_tip_est"], streams["depth_stamp"] = held, stamp

    hold = streams["phase"] == PHASES.index("hold")
    tip_hold = streams["gt_tip_pos"][hold].mean(0)
    bottom = scene.hole_bottom_z
    depth_reached = float(h["top_z"] - tip_hold[2])
    success = bool(abs(tip_hold[2] - bottom) <= tcfg["success"]["depth_tol"]
                   and np.linalg.norm(tip_hold[:2] - hole_xy) < tcfg["peg"]["radius"])
    meta = {"base_seed": int(base_seed), "index": int(index), "hole_xy": hole_xy.tolist(),
            "hole_offset_xy": (hole_xy - np.array(h["nominal_xy"])).tolist(),
            "planner_hole_xy": belief_xy.tolist(), "friction": mu, "success": success,
            "insertion_depth_m": depth_reached, "hole_depth_m": h["depth"],
            "duration_s": float(streams["t"][-1]), **fault.to_dict()}
    return {"streams": streams, "depth": depth, "meta": meta}
