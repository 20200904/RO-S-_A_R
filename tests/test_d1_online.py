"""Streaming D1 (ROS monitor) == batch D1 (Day-3 benchmark) on stored episodes."""
import json
from pathlib import Path

import numpy as np
import pytest

from monitor.d1_online import D1Online, d1_from_frozen, load_frozen
from monitor.data import intended_orientations, load_episode
from monitor.residual import depth_frames
from sim.controller import DLSIK
from sim.scene import HOME_Q

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "d1_frozen.json"
pytestmark = pytest.mark.skipif(not FROZEN.exists() or not (ROOT / "data" / "episodes").exists(),
                                reason="needs results/d1_frozen.json and the dataset")


@pytest.mark.parametrize("eid", ["N0_000", "C2_000", "P2_001", "S2_000"])
def test_online_equals_batch(scene, eid):
    fz = load_frozen(FROZEN)
    man = json.loads((ROOT / "data" / "manifest.json").read_text())
    meta = next(e for e in man["episodes"] if e["id"] == eid)
    e = load_episode(meta, man["configs"]["sensors"]["depth"]["delay"])
    kin = DLSIK(scene.kin_model, scene.tip_site, scene.arm_qadr, scene.arm_dofadr, HOME_Q)
    x = e.x
    x["R_intended"] = intended_orientations(x["q_intended"], kin)
    batch = d1_from_frozen(fz).score(x)
    arr, cap, est = depth_frames(x, 0.01)
    arrivals = {int(a): (int(round(x["depth_stamp"][a] / 0.01)) - 1, est[j]) for j, a in enumerate(arr)}
    on = D1Online(fz)
    online = np.array([on.step(int(x["phase"][i]), x["tip_fk_intended"][i], x["R_intended"][i], x["ft_raw"][i],
                               int(x["ft_health"][i]), int(x["depth_health"][i]), arrivals.get(i))
                       for i in range(len(batch))])
    np.testing.assert_allclose(online, batch, rtol=0, atol=1e-9)
