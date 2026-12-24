"""Human-detection dataset, M2: ground truth, splits, hard ranges and resumable build."""
import copy

import mujoco
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

from data.build_human_dataset import build, domain_configs
from data.human_splits import SPLITS, human_episode_plan, make_human_splits
from sim.episode import EpisodeStepper
from sim.human import HUMAN_TYPES, SEGMENTS, peg_camera_groups, separation, zone_code
from sim.scene import build_scene, load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config("human_dataset.yaml")


@pytest.fixture(scope="module")
def cfgs(cfg):
    return domain_configs(load_config("human.yaml"), cfg)


@pytest.fixture(scope="module")
def hscene(cfgs):
    return build_scene(human_cfg=cfgs["main"])


# ------------------------------------------------------------------ ground truth
def test_zone_thresholds():
    z = {"slow_m": 1.0, "stop_m": 0.5}
    assert [zone_code(s, z) for s in (np.inf, 1.0, 0.999, 0.5, 0.499, -0.01)] == [0, 0, 1, 1, 2, 2]


def _point_to_hull(p, verts, w=1e4):
    """Distance from a point to a convex hull by non-negative least squares (independent of MuJoCo)."""
    x, _ = nnls(np.vstack([verts.T - p[:, None], w * np.ones(len(verts))]), np.r_[0, 0, 0, w], maxiter=20000)
    return np.linalg.norm(verts.T @ (x / x.sum()) - p)


def test_geom_distance_matches_independent_solver(hscene, truth_calib):
    m = hscene.model
    st = EpisodeStepper(hscene, truth_calib, 1234, 90_003, None, human_type="H3")
    try:
        while st.k < 600:
            row, _ = st.step()
        d = st.rig.d
        for seg in ("head", "hand_l", "hand_r"):          # spheres: centre-to-hull minus radius
            g = hscene.human.geom[seg]
            for r in hscene.robot_geoms:
                if m.geom_type[r] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                i = m.geom_dataid[r]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                v = v @ d.geom_xmat[r].reshape(3, 3).T + d.geom_xpos[r]
                ref = _point_to_hull(d.geom_xpos[g].copy(), v) - m.geom_size[g, 0]
                assert mujoco.mj_geomDistance(m, d, g, int(r), 100.0, None) == pytest.approx(ref, abs=1e-6)
        sep, seg = separation(m, d, hscene.human, hscene.robot_geoms)
        assert row["gt_sep_min"] == sep and row["gt_nearest_segment"] == seg
        assert row["gt_zone"] == zone_code(sep, hscene.human.cfg["zones"])
    finally:
        st.close()


def test_collision_when_mannequin_overlaps_robot(hscene):
    d = mujoco.MjData(hscene.model)
    hscene.reset(d)
    tip = d.geom_xpos[hscene.peg_geoms[1]].copy()
    d.mocap_pos[hscene.human.mocap["hand_l"]] = tip
    mujoco.mj_forward(hscene.model, d)
    sep, seg = separation(hscene.model, d, hscene.human, hscene.robot_geoms)
    assert sep < 0 and list(SEGMENTS)[seg] == "hand_l"


def test_peg_camera_does_not_see_human_by_default(hscene):
    assert load_config("human.yaml")["peg_camera_sees_human"] is False
    assert peg_camera_groups(hscene) == ()


# ------------------------------------------------------------------ splits
def test_splits_are_disjoint_complete_and_stratified(cfg):
    s, plan = make_human_splits(cfg), human_episode_plan(cfg)
    ids = [i for k in SPLITS for i in s[k]]
    assert len(ids) == len(set(ids)) and set(ids) == {e["id"] for e in plan}
    assert all("_hard_" in i for i in s["test_hard"])
    assert not any("_hard_" in i for k in ("train", "val", "test") for i in s[k])
    for kind in HUMAN_TYPES:
        for k in SPLITS:
            assert any(i.startswith(kind + "_") for i in s[k]), (kind, k)
    index = [e["index"] for e in plan]
    assert len(index) == len(set(index)) and min(index) >= 200_000


def test_one_count_does_not_move_other_types(cfg):
    c2 = copy.deepcopy(cfg)
    c2["counts"]["main"]["H0"] += 7
    a, b = make_human_splits(cfg), make_human_splits(c2)
    for k in SPLITS:
        assert [i for i in a[k] if not i.startswith("H0_")] == [i for i in b[k] if not i.startswith("H0_")]
    ia = {e["id"]: e["index"] for e in human_episode_plan(cfg)}
    ib = {e["id"]: e["index"] for e in human_episode_plan(c2)}
    assert all(ib[i] == n for i, n in ia.items())


def _ranges(v):
    return v if isinstance(v[0], list) else [v]


def _outside(hard, train):
    return all(r[1] < train[0] or r[0] > train[1] for r in _ranges(hard))


def test_hard_ranges_lie_outside_training_ranges(cfg, cfgs):
    a, b = cfgs["main"], cfgs["hard"]
    for sec, key in (("body", "height"), ("body", "width_scale"),
                     ("appearance", "light_diffuse"), ("appearance", "light_tilt_deg")):
        assert _outside(b[sec][key], a[sec][key]), (sec, key)
    for key in ("shirt_hsv", "trousers_hsv"):
        for box in b["appearance"][key]:         # each colour box is outside in at least one of S, V
            assert any(_outside(box[c], a["appearance"][key][c]) for c in "sv"), key
    assert a["behaviours"] == b["behaviours"] and a["zones"] == b["zones"]


def test_hard_episodes_sample_the_hard_ranges(hscene, cfgs):
    man, m = hscene.human, hscene.model
    old = man.cfg
    try:
        for dom in ("main", "hard"):
            man.cfg = cfgs[dom]
            for seed in range(30):
                s = man.randomise(m, np.random.default_rng(seed))
                assert any(lo <= s["height"] <= hi for lo, hi in _ranges(cfgs[dom]["body"]["height"]))
                assert any(lo <= s["width"] <= hi for lo, hi in _ranges(cfgs[dom]["body"]["width_scale"]))
                lo, hi = cfgs[dom]["appearance"]["light_diffuse"]
                assert lo <= s["light_diffuse"] <= hi
    finally:
        man.restore(m)
        man.cfg = old


# ------------------------------------------------------------------ build
def test_build_resumes_and_repairs(cfg, tmp_path):
    out, mp = tmp_path / "eps", tmp_path / "man.json"
    items = [{"id": "H3_t", "human_type": "H3", "domain": "main", "index": 90_004}]
    man, st = build(cfg, out, mp, jobs=1, items=items)
    ep = man["episodes"][0]
    df = pd.read_parquet(out / "H3_t.parquet")
    with np.load(out / "H3_t_frames.npz") as z:
        n = len(z["t"])
        assert z["rgb"].shape == (n, 120, 160, 3) and z["depth"].shape == z["mask"].shape == (n, 120, 160)
        np.testing.assert_array_equal(z["gt_sep_min"], df["gt_sep_min"].to_numpy()[z["row"]])
        np.testing.assert_array_equal(z["gt_zone"], df["gt_zone"].to_numpy()[z["row"]])
        np.testing.assert_array_equal(z["t"], df["t"].to_numpy()[z["row"]])
        assert ep["n_frames"] == n and ep["human_pixels"] == int(z["mask"].sum())
    assert sum(ep["rows_per_zone"].values()) == ep["n_rows"] == len(df)
    text = mp.read_text()

    _, st2 = build(cfg, out, mp, jobs=1, items=items)             # nothing to do
    assert st2["episodes"] == [] and mp.read_text() == text

    npz = out / "H3_t_frames.npz"                                  # damaged file -> rebuilt identically
    npz.write_bytes(npz.read_bytes()[:1000])
    _, st3 = build(cfg, out, mp, jobs=1, items=items)
    assert len(st3["episodes"]) == 1 and mp.read_text() == text

    other = copy.deepcopy(cfg)                                     # other config -> refuses to mix
    other["seed"] += 1
    with pytest.raises(SystemExit, match="other configs or code"):
        build(other, out, mp, jobs=1, items=items)
