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


# ------------------------------------------------------------------ test_shift (configs/human_shift.yaml)
@pytest.fixture(scope="module")
def shift_setup():
    from data.build_human_shift import shift_configs
    from sim.sensors.safety_camera import SafetyCamera
    scfg = load_config("human_shift.yaml")
    c = shift_configs(load_config("human.yaml"), scfg)["base"]
    sc = build_scene(human_cfg=c)
    return scfg, sc, SafetyCamera(sc.model, c["safety_camera"], sc.human.geom_ids)


@pytest.mark.parametrize("kind", ["shift_scene", "shift_camera", "shift_depth"])
def test_shift_is_applied_and_restored(shift_setup, truth_calib, kind):
    scfg, sc, cam = shift_setup
    m = sc.model
    keep = {k: getattr(m, k).copy() for k in ("geom_pos", "geom_size", "geom_rgba", "cam_pos", "cam_quat")}
    shift = {"kind": kind, "cfg": scfg["shifts"][kind]}
    st = EpisodeStepper(sc, truth_calib, scfg["seed"], 1, None, human_type="H2", safety_camera=cam, shift=shift)
    meta, cid = st.shift_meta, sc.human.safety_cam_id
    if kind == "shift_scene":
        g = m.geom("clutter_0").id
        assert np.allclose(m.geom_pos[g][:2], meta["boxes"][0]["xy"])
    if kind == "shift_camera":     # the models' (calibrated) pose differs from the true pose
        assert np.linalg.norm(np.subtract(meta["true_cam_pos"], meta["calib_cam_pos"])) >= 0.02 - 1e-9
        np.testing.assert_allclose(m.cam_pos[cid], meta["true_cam_pos"])
    if kind == "shift_depth":
        assert cam.dark is not None and meta["noise_k"] >= scfg["shifts"][kind]["noise_k"][0]
    for _ in range(20):
        st.step()
    st.close()
    for k, v in keep.items():
        np.testing.assert_array_equal(getattr(m, k), v, err_msg=k)
    assert cam.dark is None


def test_dark_dropout_rule(shift_setup):
    """p = p_max * clip((hi - A) / (hi - lo), 0, 1) on the base-colour luminance A."""
    _, sc, cam = shift_setup
    m = sc.model
    g = sc.human.geom_ids[0]
    old = m.geom_rgba[g].copy()
    try:
        m.geom_rgba[g] = [0.0, 0.0, 0.0, 1.0]
        a = cam.albedo(np.array([g, -1]))
        assert a[0] == 0.0 and a[1] == 1.0
        m.geom_rgba[g] = [1.0, 1.0, 1.0, 1.0]
        assert cam.albedo(np.array([g]))[0] == pytest.approx(1.0)
    finally:
        m.geom_rgba[g] = old


def test_shift_splits_are_disjoint_from_m2():
    import json
    from pathlib import Path
    from data.build_human_shift import shift_plan
    scfg = load_config("human_shift.yaml")
    plan = shift_plan(scfg)
    assert len(plan) == 3 * sum(scfg["counts"].values()) == len({p["id"] for p in plan})
    m2 = Path(__file__).resolve().parents[1] / "data" / "human_manifest.json"
    if m2.exists():
        e = json.loads(m2.read_text())["episodes"]
        assert not {p["id"] for p in plan} & {x["id"] for x in e}
        assert not {p["index"] for p in plan} & {x["index"] for x in e}
