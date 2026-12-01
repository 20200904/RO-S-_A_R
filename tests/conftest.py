import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.scene import build_scene, true_camera_pose  # noqa: E402


@pytest.fixture(scope="session")
def scene():
    return build_scene()


@pytest.fixture(scope="session")
def camera(scene):
    from sim.sensors.depth import DepthCamera
    cam = DepthCamera(scene.model, scene.sensor_cfg["depth"])
    yield cam
    cam.close()


@pytest.fixture(scope="session")
def truth_calib(scene):
    """Calibration dict built from ground truth (so tests do not depend on results/)."""
    p, R = true_camera_pose(scene.sensor_cfg)
    ft = scene.sensor_cfg["ft"]
    return {"ft": {"mass": scene.peg_mass, "com": scene.peg_com.tolist(),
                   "force_bias": ft["force_bias"], "torque_bias": ft["torque_bias"]},
            "camera": {"R_base_cam": R.tolist(), "p_base_cam": p.tolist()}}


@pytest.fixture
def rng():
    return np.random.default_rng(0)
