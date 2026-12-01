import numpy as np

from sim.episode import Rig, calibrate_ft, episode_rng
from sim.sensors import ft_calibration as ftcal


def test_fit_recovers_parameters_noise_free(rng):
    true = ftcal.FTCalibration(0.42, np.array([0.001, -0.002, 0.03]), np.array([0.5, -0.3, 1.0]),
                               np.array([0.02, -0.01, 0.03]))
    Rs = ftcal.calibration_orientations(np.diag([1.0, -1.0, -1.0]), 10)
    W = [true.gravity_wrench(R) + np.concatenate([true.force_bias, true.torque_bias]) for R in Rs]
    est = ftcal.fit(Rs, W)
    assert abs(est.mass - true.mass) < 1e-9
    np.testing.assert_allclose(est.com, true.com, atol=1e-9)
    np.testing.assert_allclose(est.force_bias, true.force_bias, atol=1e-9)
    np.testing.assert_allclose(est.torque_bias, true.torque_bias, atol=1e-9)
    for R, w in zip(Rs, W):
        np.testing.assert_allclose(est.compensate(w, R), 0, atol=1e-9)


def test_sim_calibration_and_free_motion_residual(scene):
    rig = Rig(scene, episode_rng(7, 0))
    cal, _ = calibrate_ft(rig, 8)
    assert abs(cal.mass - scene.peg_mass) < 0.01
    np.testing.assert_allclose(cal.force_bias, scene.sensor_cfg["ft"]["force_bias"], atol=0.05)
    # static free pose: residual after compensation << before
    samples = rig.move_tip(rig.p_home, rig.R_down, 0.5, settle=0.5)
    raw = np.mean([np.linalg.norm(s["ft"][:3]) for s in samples])
    comp = np.mean([np.linalg.norm(cal.compensate(s["ft"], rig.ik.fk(s["q_rep"])[1])[:3]) for s in samples])
    assert comp < 0.1 * raw and comp < 0.25
