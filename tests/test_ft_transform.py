import numpy as np

from sim.episode import Rig, episode_rng
from sim.sensors.ft import contact_wrench_on_body, rotate_wrench, wrench_at_point
from sim.sensors.ft_calibration import FTCalibration


def test_wrench_at_point_pure_force():
    r = np.array([0.0, 0.0, 0.07])
    F = np.array([1.0, -2.0, 3.0])
    w_origin = np.concatenate([F, np.cross(r, F)])        # force applied at r
    np.testing.assert_allclose(wrench_at_point(w_origin, r), np.concatenate([F, np.zeros(3)]), atol=1e-12)


def test_compensated_tip_wrench_matches_mujoco_contact(scene, truth_calib):
    """Press the peg tip on the flat fixture top; compensated F/T at the tip == contact wrench."""
    rig = Rig(scene, episode_rng(3, 0))
    hx, hy = scene.hole_xy()
    top = scene.task_cfg["hole"]["top_z"]
    target = np.array([hx + 0.028, hy, top + 0.01])
    rig.move_tip(target, rig.R_down, 1.0, settle=0.2)
    scene.set_stiffness(0.3)
    target[2] = top - 0.002
    q = rig.ik.solve(rig.q_cmd, target, rig.R_down, iters=100)
    for _ in range(80):
        s = rig.tick(q, 0.3)
    cal = FTCalibration.from_dict(truth_calib["ft"])
    errs_f, errs_t = [], []
    for _ in range(20):
        s = rig.tick(q, 0.3)
        R = rig.ik.fk(s["q_rep"])[1]
        tip_w = rotate_wrench(wrench_at_point(cal.compensate(s["ft"], R), scene.tip_offset), R)
        gt = contact_wrench_on_body(scene.model, rig.d, scene.peg_body, rig.d.site_xpos[scene.tip_site])
        errs_f.append(np.linalg.norm(tip_w[:3] - gt[:3]))
        errs_t.append(np.linalg.norm(tip_w[3:] - gt[3:]))
    assert np.linalg.norm(gt[:3]) > 3.0, "peg must be pressing on the fixture"
    assert np.median(errs_f) < 0.3          # N  (sensor noise sigma 0.05 N per axis + drift)
    assert np.median(errs_t) < 0.03         # N m
