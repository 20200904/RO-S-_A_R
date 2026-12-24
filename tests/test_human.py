"""Human safety layer, M1: mannequin, behaviours and safety camera (simulated Franka Panda, MuJoCo)."""
import numpy as np
import pytest

from sim.episode import RNG_STREAMS, EpisodeStepper, episode_rngs
from sim.human import HUMAN_RNG_STREAMS, HUMAN_TYPES, Body, make_behaviour, segment_poses
from sim.scene import build_scene, load_config

HOLE = [0.5, 0.0]


@pytest.fixture(scope="module")
def hcfg():
    c = load_config("human.yaml")
    c["enabled"] = True
    return c


@pytest.fixture(scope="module")
def hscene(hcfg):
    return build_scene(human_cfg=hcfg)


@pytest.fixture(scope="module")
def safety_cam(hscene, hcfg):
    from sim.sensors.safety_camera import SafetyCamera
    cam = SafetyCamera(hscene.model, hcfg["safety_camera"], hscene.human.geom_ids)
    yield cam
    cam.close()


# ------------------------------------------------------------------ layer off = unchanged
def test_human_layer_off_by_default():
    assert load_config("human.yaml")["enabled"] is False


def test_disabled_scene_has_no_human(scene):
    m = scene.model
    assert scene.human is None and scene.robot_geoms is None
    assert m.nmocap == 0 and m.ncam == 1
    off = build_scene(human_cfg={"enabled": False}).model
    assert (off.nbody, off.ngeom, off.ncam, off.nlight) == (m.nbody, m.ngeom, m.ncam, m.nlight)


def test_extra_rng_streams_leave_existing_streams_unchanged():
    a = episode_rngs(1234, 17)
    b = episode_rngs(1234, 17, HUMAN_RNG_STREAMS)
    assert set(b) == set(RNG_STREAMS) | set(HUMAN_RNG_STREAMS)
    for name in RNG_STREAMS:
        np.testing.assert_array_equal(a[name].random(8), b[name].random(8))


# ------------------------------------------------------------------ determinism
def _poses(kind, cfg, seed, times=(0.5, 2.0, 4.0, 7.0)):
    b = make_behaviour(kind, cfg, np.random.default_rng(seed), Body(), HOLE)
    out = []
    for t in times:
        p = b.pose(t)
        out.append(None if p is None else np.concatenate([np.concatenate(v) for v in segment_poses(Body(), p).values()]))
    return out


@pytest.mark.parametrize("kind", HUMAN_TYPES[1:])
def test_behaviour_deterministic_per_seed(hcfg, kind):
    a, b, c = _poses(kind, hcfg, 3), _poses(kind, hcfg, 3), _poses(kind, hcfg, 4)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert any(not np.allclose(x, z) for x, z in zip(a, c))


def test_h0_is_absent(hcfg):
    assert _poses("H0", hcfg, 0) == [None] * 4


def test_stepper_mannequin_deterministic_and_restored(hscene, truth_calib):
    m = hscene.model
    size0, rgba0, cam0 = m.geom_size.copy(), m.geom_rgba.copy(), m.cam_pos.copy()
    runs = []
    for _ in range(2):
        st = EpisodeStepper(hscene, truth_calib, 1234, 90_001, None, human_type="H6")
        for _ in range(300):
            st.step()
        runs.append(st.rig.d.mocap_pos.copy())
        st.close()
    np.testing.assert_array_equal(runs[0], runs[1])
    np.testing.assert_array_equal(m.geom_size, size0)
    np.testing.assert_array_equal(m.geom_rgba, rgba0)
    np.testing.assert_array_equal(m.cam_pos, cam0)


# ------------------------------------------------------------------ the mannequin never touches the robot physics
def test_mannequin_does_not_change_robot_streams(scene, hscene, truth_calib):
    """H4 crouches right next to the fixture; robot-side streams must equal the run without
    the human layer (no-collision geoms, separate RNG streams)."""
    rows = {}
    for name, sc, ht in (("off", scene, None), ("on", hscene, "H4")):
        st = EpisodeStepper(sc, truth_calib, 1234, 90_002, None, human_type=ht)
        out = []
        while not st.done:
            out.append(st.step()[0])
        st.close()
        rows[name] = out
    assert len(rows["off"]) == len(rows["on"])
    for key in ("q_executed", "q_reported", "ft_raw", "gt_tip_pos", "gt_contact_wrench"):
        np.testing.assert_array_equal(np.array([r[key] for r in rows["off"]]),
                                      np.array([r[key] for r in rows["on"]]), err_msg=key)


# ------------------------------------------------------------------ safety camera
def _render(hscene, cam, kind, t, seed=0):
    import mujoco
    d = mujoco.MjData(hscene.model)
    hscene.reset(d)
    b = make_behaviour(kind, hscene.human.cfg, np.random.default_rng(seed), hscene.human.body, HOLE)
    hscene.human.apply(b.pose(t), d)
    mujoco.mj_forward(hscene.model, d)
    return cam.render(d)


def test_mask_nonempty_when_human_in_view(hscene, safety_cam):
    rgb, depth, mask = _render(hscene, safety_cam, "H2", 7.0)
    h, w = hscene.human.cfg["safety_camera"]["height"], hscene.human.cfg["safety_camera"]["width"]
    assert rgb.shape == (h, w, 3) and depth.shape == (h, w) and mask.shape == (h, w)
    assert mask.sum() > 50
    # human pixels are closer than the floor behind them and have valid depth
    assert np.all(depth[mask] > 0)


def test_mask_empty_without_human(hscene, safety_cam):
    _, _, mask = _render(hscene, safety_cam, "H0", 3.0)
    assert mask.sum() == 0
