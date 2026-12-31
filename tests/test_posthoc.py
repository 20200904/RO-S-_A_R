"""Unit tests for the M3 post-hoc analysis helpers (scripts/posthoc_common.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from posthoc_common import RobotDistance, backproject, bootstrap_ci, largest_cc, pack, runs_of, unpack  # noqa: E402


def test_pack_round_trip():
    m = np.random.default_rng(0).random((5, 120, 160)) > 0.7
    assert np.array_equal(unpack(pack(m), (120, 160)), m)


def test_runs_of():
    assert runs_of([0, 1, 1, 0, 1, 1, 1, 0, 0, 1]) == [2, 3, 1]
    assert runs_of([]) == [] and runs_of([1, 1]) == [2]


def test_largest_cc_eight_connected():
    m = np.zeros((6, 6), bool)
    m[0, 0] = m[1, 1] = m[2, 2] = True        # diagonal: one 8-connected component
    m[5, 5] = True
    assert largest_cc(m) == (3, 2) and largest_cc(np.zeros((3, 3), bool)) == (0, 0)


def test_bootstrap_known_cases():
    # ratio of equal per-episode sums: every resample gives the same value -> zero-width interval
    r = bootstrap_ci({"a": np.full(20, 2.0), "b": np.full(20, 4.0)}, lambda s: s["a"] / s["b"])
    assert r["point"] == r["lo"] == r["hi"] == 0.5
    # mean of 0/1 episodes: interval brackets the point and is roughly +-2 SE
    x = np.r_[np.ones(50), np.zeros(50)]
    r = bootstrap_ci({"x": x, "n": np.ones(100)}, lambda s: s["x"] / s["n"])
    assert r["lo"] < 0.5 < r["hi"] and 0.07 < r["hi"] - 0.5 < 0.13


@pytest.fixture(scope="module")
def hscene():
    from sim.scene import build_scene, load_config
    h = load_config("human.yaml")
    h["enabled"] = True
    return build_scene(human_cfg=h), h


def test_backprojection_puts_floor_at_z0(hscene):
    import mujoco
    sc, h = hscene
    m, d = sc.model, mujoco.MjData(sc.model)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    c = h["safety_camera"]
    r = mujoco.Renderer(m, c["height"], c["width"])
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1
    r.update_scene(d, camera="safety_cam", scene_option=opt)
    r.enable_depth_rendering()
    depth = r.render().astype(np.float32)
    r.disable_depth_rendering()
    r.enable_segmentation_rendering()
    seg = r.render()
    r.close()
    floor = seg[..., 0] == m.geom("floor").id
    cid = sc.human.safety_cam_id
    pts = backproject(depth, floor & (depth < c["max_range"]), d.cam_xpos[cid], m.cam_quat[cid], c["fovy_deg"])
    assert len(pts) > 1000 and np.percentile(np.abs(pts[:, 2]), 95) < 0.01


def test_robot_distance_exact_and_consistent(hscene):
    from sim.scene import build_scene
    sc, h = hscene
    rd = RobotDistance(build_scene(human_cfg=h))
    rd.set_q(np.array([0.0, -0.5, 0.0, -2.2, 0.0, 1.8, 0.8]))
    rng = np.random.default_rng(1)
    centre = rd.tree.data.mean(0)
    pts = centre + rng.normal(scale=0.5, size=(40, 3))
    for p in pts:
        kd = float(rd.tree.query(p)[0])
        ex = rd.min_distance(p[None])
        assert ex <= kd + 1e-6 and ex >= kd - 0.02     # exact <= distance to surface samples (1 cm spacing)
    assert rd.min_distance(np.zeros((0, 3))) == float("inf")
