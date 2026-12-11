"""Bag round-trip: mcap recorded from the live ROS 2 bridge -> bag_to_parquet == stored dataset."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BAGS = ROOT / "data" / "bags"
pytestmark = [pytest.mark.ros2,
              pytest.mark.skipif(importlib.util.find_spec("rclpy") is None or importlib.util.find_spec("rosbag2_py") is None,
                                 reason="ROS 2 (rclpy / rosbag2_py) not available")]


@pytest.mark.parametrize("eid", ["N0_000", "C2_000"])
def test_bag_matches_dataset(eid):
    episodes = ROOT / "data" / "episodes"
    have_bag = any((BAGS / eid).glob("*.mcap"))
    have_data = (episodes / f"{eid}.parquet").exists() and (episodes / f"{eid}_depth.npz").exists()
    if not (have_bag and have_data):
        pytest.skip(f"need data/bags/{eid}/*.mcap and data/episodes/{eid}.* "
                    "(run data/build_dataset.py and scripts/record_bags.sh)")
    sys.path.insert(0, str(ROOT / "ros2"))
    from bag_to_parquet import bag_to_frames
    df, depth = bag_to_frames(str(BAGS / eid))
    stored = pd.read_parquet(ROOT / "data" / "episodes" / f"{eid}.parquet", columns=list(df.columns))
    assert len(df) == len(stored)
    for c in df.columns:
        if c in ("phase", "label", "sensor_fault_label"):
            np.testing.assert_array_equal(df[c].to_numpy(), stored[c].to_numpy(), err_msg=c)
        else:
            np.testing.assert_allclose(df[c].to_numpy(float), stored[c].to_numpy(float), rtol=0, atol=1e-9, err_msg=c)
    with np.load(ROOT / "data" / "episodes" / f"{eid}_depth.npz") as z:
        np.testing.assert_array_equal(depth["frames"], z["frames"])
        np.testing.assert_allclose(depth["t_capture"], z["t_capture"], atol=1e-9)
