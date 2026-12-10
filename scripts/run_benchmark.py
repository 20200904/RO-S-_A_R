"""Day-3 benchmark on the simulated Franka Panda (MuJoCo) dataset.

fit (train nominal) -> thresholds (val nominal only) -> scoring (test, test_heldout_pos).
Writes results/<detector>_<split>.json, results/sensor_health_<split>.json and
results/detector_fit.json. One process, episodes loaded with only the needed columns.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from monitor.baselines import b0_score, b1_score  # noqa: E402
from monitor.data import intended_orientations, load_episode, load_manifest, load_splits  # noqa: E402
from monitor.evaluate import (count_events, detect, false_alarms, misattribution, poisson_ci,  # noqa: E402
                              robot_detection, summarize_detection, threshold_origin, thresholds)
from monitor.iforest import D2  # noqa: E402
from monitor.residual import D1  # noqa: E402
from sim.controller import DLSIK  # noqa: E402
from sim.scene import HOME_Q, build_scene, load_config  # noqa: E402

RESULTS = ROOT / "results"
DETECTORS = ["B0", "B1", "D1", "D2"]


def main() -> dict:
    t0 = time.time()
    cfg = load_config("detectors.yaml")
    man, spl = load_manifest(), load_splits()
    dt = 1.0 / cfg["rate_hz"]
    task, sens = man["configs"]["task"], man["configs"]["sensors"]
    durations = [task["phases"][p] for p in ["settle", "approach", "align", "insert", "hold", "retract"]]
    sc = build_scene()
    kin = DLSIK(sc.kin_model, sc.tip_site, sc.arm_qadr, sc.arm_dofadr, HOME_Q)

    eps = {}
    for meta in man["episodes"]:
        e = load_episode(meta, sens["depth"]["delay"])
        e.x["R_intended"] = intended_orientations(e.x["q_intended"], kin)
        eps[e.id] = e
    print(f"loaded {len(eps)} episodes in {time.time() - t0:.0f} s", flush=True)

    train_n0 = [eps[i].x for i in spl["standard"]["train"] if eps[i].fault_type == "N0"]
    d1 = D1(cfg["D1"], durations, man["calibration"]["ft"], dt).fit(train_n0)
    d2 = D2(cfg["D2"], cfg["seed"], cfg["rate_hz"]).fit(train_n0)
    print(f"fitted D1 {d1.fit_summary()} and D2 ({d2.n_train_windows} windows)", flush=True)

    scores = {"B0": {}, "B1": {}, "D1": {}, "D2": {}}
    for i, e in eps.items():
        scores["B0"][i] = b0_score(e.x, cfg["B0"], cfg["rate_hz"])
        scores["B1"][i] = b1_score(e.x)
        scores["D1"][i] = d1.score(e.x)
        scores["D2"][i] = d2.score(e.x)
    print(f"scored all episodes at {time.time() - t0:.0f} s", flush=True)

    val_ids = set(spl["standard"]["val"])
    val_eps = [eps[i] for i in sorted(val_ids)]
    thr = {d: thresholds(val_eps, scores[d], val_ids, cfg["operating_points"]) for d in DETECTORS}
    val_minutes = sum(int(e.nominal_mask().sum()) for e in val_eps) * dt / 60
    origin = {d: threshold_origin(val_eps, scores[d]) for d in DETECTORS}

    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    window = int(round(cfg["detection_window_s"] * cfg["rate_hz"]))
    common = {"seed": cfg["seed"], "timestamp_utc": stamp, "dataset_sha256": man["dataset_sha256"],
              "config": cfg, "threshold_source": "val nominal (N0 val episodes + pre-onset rows of val faulty episodes)",
              "val_nominal_minutes": val_minutes}
    split_sets = {"test": spl["standard"]["test"], "test_heldout_pos": spl["test_heldout_pos"]}
    for split in cfg["splits_to_score"]:
        se = [eps[i] for i in split_sets[split]]
        for d in DETECTORS:
            res = {"detector": d, "split": split, "channels": cfg["channels"][d]["inputs"],
                   "uses_reported_joints": cfg["channels"][d]["uses_reported_joints"],
                   "description": cfg["channels"][d]["description"], "n_episodes": len(se),
                   "op_zero_threshold_origin": origin[d],
                   **common, "operating_points": {}}
            for op, th in thr[d].items():
                res["operating_points"][op] = {
                    "threshold": th,
                    "false_alarms": false_alarms(se, scores[d], th, dt, cfg["fa_target_per_min"]),
                    **robot_detection(se, scores[d], th, window, dt, cfg["bootstrap"], cfg["seed"]),
                    "alarms_during_sensor_faults": misattribution(se, scores[d], th)}
            (RESULTS / f"{d}_{split}.json").write_text(json.dumps(res, indent=1))
        # sensor-health flags, scored on S1/S2 only
        flag = {e.id: {"S1": (e.x["depth_health"] & 4) > 0, "S2": (e.x["ft_health"] & 8) > 0,
                       "any": (e.x["depth_health"] > 0) | (e.x["ft_health"] > 0)} for e in se}
        rng = np.random.default_rng(cfg["seed"])
        sh = {"detector": "sensor_health", "split": split, "channels": cfg["channels"]["sensor_health"]["inputs"],
              "uses_reported_joints": False, **common, "per_type": {}}
        for kind in ("S1", "S2"):
            ek = [e for e in se if e.fault_type == kind]
            sh["per_type"][kind] = {
                "within_detection_window": summarize_detection([detect(e, flag[e.id][kind], window, dt) for e in ek],
                                                               cfg["bootstrap"], rng),
                "by_episode_end": summarize_detection([detect(e, flag[e.id][kind], None, dt) for e in ek],
                                                      cfg["bootstrap"], rng)}
        k = sum(count_events(flag[e.id]["any"][e.nominal_mask()]) for e in se)
        minutes = sum(int(e.nominal_mask().sum()) for e in se) * dt / 60
        sh["false_flags_nominal"] = {"nominal_minutes": minutes, "flag_events": k, "rate_per_min": k / minutes,
                                     "rate_per_min_ci95": list(poisson_ci(k, minutes))}
        (RESULTS / f"sensor_health_{split}.json").write_text(json.dumps(sh, indent=1))

    fit = {"timestamp_utc": stamp, "seed": cfg["seed"], "train_nominal_episodes": len(train_n0),
           "D1": d1.fit_summary(), "D2": {"n_train_windows": d2.n_train_windows},
           "thresholds": thr, "threshold_origin": origin, "val_nominal_minutes": val_minutes,
           "runtime_s": time.time() - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    (RESULTS / "detector_fit.json").write_text(json.dumps(fit, indent=1))
    print(json.dumps({k: fit[k] for k in ("D1", "thresholds", "runtime_s", "peak_rss_mb")}, indent=1))
    return fit


if __name__ == "__main__":
    main()
