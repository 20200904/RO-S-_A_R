"""Freeze the Day-3 D1 detector for the ROS monitor.

Refits D1 with the unchanged Day-3 code on the same train-nominal episodes (deterministic),
asserts the fit equals results/detector_fit.json, and writes results/d1_frozen.json with the
lag model, nominal profiles, CUSUM drifts, the Day-3 OP-zero threshold and the calibration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitor.data import intended_orientations, load_episode, load_manifest, load_splits  # noqa: E402
from monitor.residual import D1  # noqa: E402
from sim.controller import DLSIK  # noqa: E402
from sim.scene import HOME_Q, build_scene, load_config  # noqa: E402

PHASES = ["settle", "approach", "align", "insert", "hold", "retract"]


def main() -> dict:
    cfg = load_config("detectors.yaml")
    man, spl = load_manifest(), load_splits()
    fit = json.loads((ROOT / "results" / "detector_fit.json").read_text())
    by = {e["id"]: e for e in man["episodes"]}
    delay = man["configs"]["sensors"]["depth"]["delay"]
    sc = build_scene()
    kin = DLSIK(sc.kin_model, sc.tip_site, sc.arm_qadr, sc.arm_dofadr, HOME_Q)
    train = []
    for i in spl["standard"]["train"]:
        if by[i]["fault_type"] == "N0":
            e = load_episode(by[i], delay)
            e.x["R_intended"] = intended_orientations(e.x["q_intended"], kin)
            train.append(e.x)
    durations = [man["configs"]["task"]["phases"][p] for p in PHASES]
    d1 = D1(cfg["D1"], durations, man["calibration"]["ft"], 1.0 / cfg["rate_hz"]).fit(train)
    if d1.fit_summary() != fit["D1"]:
        raise SystemExit(f"refit differs from Day-3 fit: {d1.fit_summary()} vs {fit['D1']}")
    frozen = {"source": "Day-3 D1 refit (identical to results/detector_fit.json)",
              "dataset_sha256": man["dataset_sha256"], "config": cfg["D1"], "durations": durations,
              "rate_hz": cfg["rate_hz"], **d1.fit_summary(),
              "pos_profile": d1.pos_prof.to_dict(), "wrench_profile": d1.wr_prof.to_dict(),
              "threshold_op_zero": fit["thresholds"]["D1"]["OP-zero"],
              "calibration": man["calibration"]}
    (ROOT / "results" / "d1_frozen.json").write_text(json.dumps(frozen))
    print("wrote results/d1_frozen.json; fit identical to Day 3:", d1.fit_summary())
    return frozen


if __name__ == "__main__":
    main()
