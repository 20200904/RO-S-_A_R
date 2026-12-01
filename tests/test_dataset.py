"""Same config + seed -> same file hashes (Day-2 acceptance), on a tiny dataset."""
import json

import pandas as pd

from data.build_dataset import build, episode_plan
from sim.scene import load_config


def test_same_seed_same_hashes(tmp_path, truth_calib):
    cfg = load_config("dataset.yaml")
    plan = episode_plan(cfg)
    items = [next(i for i in plan if i["fault_type"] == k) for k in ("N0", "C2", "S1")]
    m1 = build(cfg, tmp_path / "a", tmp_path / "a.json", jobs=1, calib=truth_calib, items=items)
    m2 = build(cfg, tmp_path / "b", tmp_path / "b.json", jobs=1, calib=truth_calib, items=items)
    assert m1["dataset_sha256"] == m2["dataset_sha256"]
    assert [e["files"] for e in m1["episodes"]] == [e["files"] for e in m2["episodes"]]
    assert json.loads((tmp_path / "a.json").read_text()) == json.loads((tmp_path / "b.json").read_text())
    df = pd.read_parquet(tmp_path / "a" / f"{items[1]['id']}.parquet")
    assert len(df) == m1["episodes"][1]["n_rows"] and df["label"].iloc[-1] == 1
    assert {"q_intended_0", "ft_raw_fx", "depth_tip_est_x", "gt_tip_pos_z", "sensor_fault_label"} <= set(df.columns)
