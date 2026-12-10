"""The shared EpisodeStepper (used by the dataset and the ROS 2 bridge) reproduces the stored
dataset files bit-for-bit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.build_dataset import streams_to_frame
from sim.episode import run_episode
from sim.scene import load_config

ROOT = Path(__file__).resolve().parents[1]
EPI = ROOT / "data" / "episodes"
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "manifest.json").exists() or not EPI.exists(),
                                reason="dataset not generated")


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "data" / "manifest.json").read_text())


@pytest.mark.parametrize("eid", ["N0_000", "C2_000", "S1_000"])
def test_stepper_reproduces_stored_episode(scene, camera, manifest, eid):
    meta = next(e for e in manifest["episodes"] if e["id"] == eid)
    calib, seed, fcfg = manifest["calibration"], manifest["seed"], load_config("faults.yaml")
    rec = run_episode(scene, calib, seed, meta["index"], None)["streams"] if meta["fault_type"] == "C2" else None
    ep = run_episode(scene, calib, seed, meta["index"], camera, meta["fault_type"], fcfg, rec)
    stored = pd.read_parquet(EPI / f"{eid}.parquet")
    pd.testing.assert_frame_equal(streams_to_frame(ep["streams"]), stored, check_exact=True)
    with np.load(EPI / f"{eid}_depth.npz") as z:
        np.testing.assert_array_equal(ep["depth"]["frame"].astype(np.float16), z["frames"])
        np.testing.assert_array_equal(ep["depth"]["health"], z["health"])
