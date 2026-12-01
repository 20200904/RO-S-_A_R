import numpy as np
import pytest

from data.splits import check_no_leakage, in_heldout, make_splits
from sim.faults import ALL_TYPES
from sim.scene import load_config


@pytest.fixture(scope="module")
def fake_manifest():
    rng = np.random.default_rng(0)
    eps = []
    cfg = load_config("dataset.yaml")
    for kind, n in cfg["counts"].items():
        for j in range(n):
            eps.append({"id": f"{kind}_{j:03d}", "fault_type": kind,
                        "hole_offset_xy": rng.uniform(-0.002, 0.002, 2).tolist(),
                        "nominal_seconds": 7.7 if kind == "N0" else 4.0})
    return {"episodes": eps, "dataset_sha256": "x"}, cfg


def test_no_leakage_and_heldout(fake_manifest):
    m, cfg = fake_manifest
    s = make_splits(m, cfg)
    check_no_leakage(s)
    by = {e["id"]: e for e in m["episodes"]}
    held = set(s["test_heldout_pos"])
    assert held and all(in_heldout(by[i], cfg["splits"]["heldout_region"]) for i in held)
    for part in ("train", "val"):
        assert not held & set(s["standard"][part])
        for f in s["lofo"].values():
            assert not held & set(f[part])
    all_ids = set().union(*s["standard"].values()) | held
    assert all_ids == set(by)


def test_stratified_and_lofo(fake_manifest):
    m, cfg = fake_manifest
    s = make_splits(m, cfg)
    for kind in ALL_TYPES:
        n = {p: sum(i.startswith(kind + "_") for i in s["standard"][p]) for p in ("train", "val", "test")}
        tot = sum(n.values())
        assert abs(n["train"] - 0.6 * tot) <= 1 and abs(n["val"] - 0.2 * tot) <= 1
    for kind, f in s["lofo"].items():
        assert not any(i.startswith(kind + "_") for i in f["train"] + f["val"])
        assert any(i.startswith(kind + "_") for i in f["test"])


def test_leakage_check_catches_overlap(fake_manifest):
    m, cfg = fake_manifest
    s = make_splits(m, cfg)
    s["standard"]["val"].append(s["standard"]["train"][0])
    with pytest.raises(AssertionError):
        check_no_leakage(s)
