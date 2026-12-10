"""End-to-end alarm latency of the live ROS 2 pipeline (simulated Franka Panda, MuJoCo).

Runs `ros2 launch ros2/launch/demo.launch.py` once per episode, one after another (one ROS run at
a time), on 10 test-split episodes chosen deterministically: the first 4 N0 and the first P1,
P2, C1, C2, M2, C3 in sorted order. For each, compares with the offline frozen D1 on the stored
episode: the same alarm decision, offline latency, and live-vs-offline score agreement.
Writes results/ros2_latency.json.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from monitor.d1_online import d1_from_frozen, load_frozen  # noqa: E402
from monitor.data import intended_orientations, load_episode  # noqa: E402
from sim.controller import DLSIK  # noqa: E402
from sim.scene import HOME_Q, build_scene  # noqa: E402

TYPES = ["P1", "P2", "C1", "C2", "M2", "C3"]


def choose(spl: dict, by: dict) -> list[str]:
    test = sorted(spl["standard"]["test"])
    ids = [i for i in test if by[i]["fault_type"] == "N0"][:4]
    ids += [next(i for i in test if by[i]["fault_type"] == t) for t in TYPES]
    return ids


def offline(meta, fz, kin, delay, window_rows):
    e = load_episode(meta, delay)
    e.x["R_intended"] = intended_orientations(e.x["q_intended"], kin)
    s = d1_from_frozen(fz).score(e.x)
    a = s > fz["threshold_op_zero"]
    out = {"scores": s, "alarm_events": int(a[0]) + int(np.sum(a[1:] & ~a[:-1]))}
    if meta["onset_row"] is not None:
        idx = np.nonzero(a[meta["onset_row"]:])[0]
        out["latency_s"] = float(idx[0] * 0.01) if len(idx) else None
        out["detected_within_window"] = bool(len(idx) and idx[0] < window_rows)
    return out


def main() -> dict:
    man = json.loads((ROOT / "data" / "manifest.json").read_text())
    spl = json.loads((ROOT / "data" / "splits.json").read_text())
    fz = load_frozen(ROOT / "results" / "d1_frozen.json")
    by = {e["id"]: e for e in man["episodes"]}
    sc = build_scene()
    kin = DLSIK(sc.kin_model, sc.tip_site, sc.arm_qadr, sc.arm_dofadr, HOME_Q)
    delay = man["configs"]["sensors"]["depth"]["delay"]
    tmp = ROOT / "results" / "_ros_tmp"
    tmp.mkdir(exist_ok=True)
    per = []
    for eid in choose(spl, by):
        out = tmp / f"{eid}.json"
        out.unlink(missing_ok=True)
        cmd = (f"source /opt/ros/jazzy/setup.bash && cd {ROOT} && "
               f"ros2 launch ros2/launch/demo.launch.py episode_id:={eid} latency_out:={out}")
        t0 = time.time()
        subprocess.run(["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
                       env={**os.environ})
        live = json.loads(out.read_text()) if out.exists() else None
        off = offline(by[eid], fz, kin, delay, 200)
        rec = {"episode_id": eid, "fault_type": by[eid]["fault_type"], "wall_s": time.time() - t0,
               "live_ok": live is not None}
        if live:
            ls = np.array(live["scores"])
            n = min(len(ls), len(off["scores"]))
            diff = np.abs(ls[:n] - off["scores"][:n])
            j = int(np.argmax(diff))
            thr = fz["threshold_op_zero"]
            first_alarm = np.nonzero(off["scores"] > thr)[0]
            rec.update({"rows_scored_live": int(len(ls)), "rows_offline": int(len(off["scores"])),
                        "max_abs_score_diff_live_vs_offline": float(diff[j]),
                        "max_diff_row": j, "offline_score_at_max_diff_row": float(off["scores"][j]),
                        "rows_with_score_diff_gt_1e-6_rel": int(np.sum(diff > 1e-6 * np.maximum(1.0, np.abs(off["scores"][:n])))),
                        "max_abs_score_diff_before_first_offline_alarm": float(diff[: first_alarm[0]].max())
                        if len(first_alarm) else float(diff.max()),
                        "alarm_events_live": live["alarm_events_total"], "alarm_events_offline": off["alarm_events"],
                        "e2e_latency_s": live["e2e_latency_s"]})
        rec["offline_latency_s"] = off.get("latency_s")
        if by[eid]["fault_type"] != "N0":
            rec["detected_within_2s_live"] = rec.get("e2e_latency_s") is not None and rec["e2e_latency_s"] < 2.0
            rec["detected_within_2s_offline"] = off.get("detected_within_window")
        if rec.get("e2e_latency_s") is not None and rec["offline_latency_s"] is not None:
            rec["ros_overhead_s"] = rec["e2e_latency_s"] - rec["offline_latency_s"]
        per.append(rec)
        print({k: v for k, v in rec.items()}, flush=True)
    for f in tmp.glob("*.json"):
        f.unlink()
    tmp.rmdir()
    faulty = [r for r in per if r["fault_type"] != "N0"]
    lat = [r["e2e_latency_s"] for r in faulty if r.get("e2e_latency_s") is not None]
    lat_w = [r["e2e_latency_s"] for r in faulty if r.get("detected_within_2s_live")]
    ovh = [r["ros_overhead_s"] for r in faulty if r.get("ros_overhead_s") is not None]
    res = {"description": "End-to-end alarm latency of the live ROS 2 pipeline: fault onset header stamp -> "
                          "receive time of the first /monitor/alarm=True (simulated Franka Panda, MuJoCo, real-time paced)",
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "machine": {"platform": platform.platform(), "python": platform.python_version(), "note": "WSL2, CPU only, OSMesa rendering"},
           "detector": "D1 (frozen Day-3 parameters, OP-zero threshold)", "threshold": fz["threshold_op_zero"],
           "n_episodes": len(per), "n_faulty": len(faulty),
           "n_faulty_alarmed_live": len(lat),
           "n_faulty_detected_within_2s_live": len(lat_w),
           "n_faulty_detected_within_2s_offline": sum(bool(r.get("detected_within_2s_offline")) for r in faulty),
           "e2e_latency_s_median_within_2s": float(np.median(lat_w)) if lat_w else None,
           "e2e_latency_s_max_within_2s": float(np.max(lat_w)) if lat_w else None,
           "e2e_latency_s_all_alarms": lat,
           "ros_overhead_s_median": float(np.median(ovh)) if ovh else None,
           "ros_overhead_s_max": float(np.max(ovh)) if ovh else None,
           "nominal_alarm_events_live": int(sum(r.get("alarm_events_live", 0) for r in per if r["fault_type"] == "N0")),
           "max_abs_score_diff_live_vs_offline": float(max(r.get("max_abs_score_diff_live_vs_offline", np.nan) for r in per)),
           "max_abs_score_diff_before_first_offline_alarm": float(max(r.get("max_abs_score_diff_before_first_offline_alarm", np.nan) for r in per)),
           "rows_with_score_diff_gt_1e-6_rel_total": int(sum(r.get("rows_with_score_diff_gt_1e-6_rel", 0) for r in per)),
           "rows_scored_total": int(sum(r.get("rows_scored_live", 0) for r in per)),
           "score_diff_note": "/monitor/score is float32; live and offline scores agree to float32 precision except on rows where a depth sample was applied one "
                              "row later live (cross-topic callback order in the monitor's executor); see per-episode counts",
           "alarm_decisions_identical_live_vs_offline": all(r.get("alarm_events_live") == r.get("alarm_events_offline") for r in per),
           "episodes": per}
    (ROOT / "results" / "ros2_latency.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=1))
    return res


if __name__ == "__main__":
    main()
