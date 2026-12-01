import numpy as np

from sim.episode import Rig, calibrate_camera, episode_rng
from sim.scene import rpy_to_mat, true_camera_pose
from sim.sensors import camera_calibration as camcal
from sim.sensors.depth import estimate_tip


def test_kabsch_recovers_transform(rng):
    R = rpy_to_mat([0.3, -0.2, 1.1])
    t = np.array([0.4, -0.1, 0.9])
    P = rng.uniform(-0.2, 0.2, (20, 3))
    Re, te = camcal.kabsch(P, P @ R.T + t)
    dt, dr = camcal.pose_error(Re, te, R, t)
    assert dt < 1e-9 and dr < 1e-5


def test_depth_tip_estimate_free_motion(scene, camera):
    rig = Rig(scene, episode_rng(4, 0), camera)
    rig.capture_background()
    p, R = true_camera_pose(scene.sensor_cfg)
    errs = []
    for tgt in ([0.45, 0.05, 0.2], [0.55, -0.08, 0.28], [0.5, 0.0, 0.16]):
        rig.move_tip(np.array(tgt), rig.R_down, 0.8, settle=0.3)
        est = estimate_tip(rig.capture_depth(), rig.background, camera.K, R, p,
                           scene.sensor_cfg["depth"], scene.task_cfg["peg"])
        assert est.ok and not est.occluded
        errs.append(np.linalg.norm(est.tip_base - rig.d.site_xpos[scene.tip_site]))
    assert max(errs) < 0.005


def test_calibration_recovers_offset(scene, camera):
    rig = Rig(scene, episode_rng(5, 0), camera)
    c = scene.sensor_cfg["calibration"]
    res = calibrate_camera(rig, 10, c["cam_box_min"], c["cam_box_max"])
    assert res["after"]["trans_err_mm"] < 0.3 * res["before"]["trans_err_mm"]
    assert res["after"]["rot_err_deg"] < 0.3 * res["before"]["rot_err_deg"]


def _clean_frame_at(scene, camera, tgt):
    rig = Rig(scene, episode_rng(6, 0), camera)
    bg = rig.capture_background()
    rig.move_tip(np.array(tgt), rig.R_down, 0.8, settle=0.3)
    return rig, bg, camera.render(rig.d)


def test_speckle_pixel_below_peg_is_ignored(scene, camera):
    """Regression: a single depth-noise speckle on the fixture used to become the 'lowest point'."""
    from sim.sensors.depth import remove_speckle
    rig, bg, frame = _clean_frame_at(scene, camera, [0.49, 0.0, 0.17])
    p, R = true_camera_pose(scene.sensor_cfg)
    cfg = scene.sensor_cfg["depth"]
    hx, hy = scene.hole_xy()
    # pixel that sees the fixture top next to the hole; make it read 10 mm closer
    from sim.sensors.depth import project
    uv = np.round(project(R.T @ (np.array([hx + 0.02, hy - 0.02, 0.1]) - p), camera.K)).astype(int)
    f2 = frame.copy()
    f2[uv[1], uv[0]] = bg[uv[1], uv[0]] - 0.01
    mask = np.zeros_like(frame, bool)
    mask[uv[1], uv[0]] = True
    assert not remove_speckle(mask).any()
    est = estimate_tip(f2, bg, camera.K, R, p, cfg, scene.task_cfg["peg"])
    assert est.ok and np.linalg.norm(est.tip_base - rig.d.site_xpos[scene.tip_site]) < 0.002


def test_single_offaxis_point_does_not_trigger_occlusion(scene, camera):
    """Regression: one off-axis point near the tip used to be taken as the adapter rim."""
    from sim.sensors.depth import project
    rig, bg, frame = _clean_frame_at(scene, camera, [0.45, 0.0, 0.25])
    p, R = true_camera_pose(scene.sensor_cfg)
    tip = rig.d.site_xpos[scene.tip_site].copy()
    # a point 16 mm off the axis, 3 mm above the tip, on the camera side
    view = (p[:2] - tip[:2]) / np.linalg.norm(p[:2] - tip[:2])
    q = np.array([tip[0] + 0.016 * view[0], tip[1] + 0.016 * view[1], tip[2] + 0.003])
    qc = R.T @ (q - p)
    u, v = np.round(project(qc, camera.K)).astype(int)
    f2 = frame.copy()
    f2[v, u] = -qc[2]
    est = estimate_tip(f2, bg, camera.K, R, p, scene.sensor_cfg["depth"], scene.task_cfg["peg"])
    assert est.ok and not est.occluded
    assert np.linalg.norm(est.tip_base - tip) < 0.002
