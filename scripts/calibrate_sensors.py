"""Run the sensor calibration session (F/T gravity+bias, camera extrinsics) on the
simulated Franka Panda (MuJoCo) and write results/calibration.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.episode import CALIB_PATH, run_calibration  # noqa: E402
from sim.scene import build_scene  # noqa: E402
from sim.sensors.depth import DepthCamera  # noqa: E402


def main() -> dict:
    sc = build_scene()
    cam = DepthCamera(sc.model, sc.sensor_cfg["depth"])
    calib = run_calibration(sc, sc.task_cfg["seed"], cam)
    cam.close()
    CALIB_PATH.parent.mkdir(exist_ok=True)
    CALIB_PATH.write_text(json.dumps(calib, indent=2))
    print(f"wrote {CALIB_PATH}")
    return calib


if __name__ == "__main__":
    main()
