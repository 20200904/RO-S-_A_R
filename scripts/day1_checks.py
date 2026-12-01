"""Day-1 acceptance checks on the simulated Franka Panda (MuJoCo).

Writes:
  results/calibration.json            sensor calibration used by episodes
  results/day1_checks.json            every number reported for Day 1 (with pass/fail)
  results/day1_ft_insertion.png       F/T during one nominal insertion
Nothing here is tuned: the acceptance seeds are (config seed, episode index 0..N-1).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sim.episode import CALIB_PATH, run_calibration, run_episode  # noqa: E402
from sim.scene import build_scene  # noqa: E402
from sim.sensors.depth import DepthCamera  # noqa: E402
from sim.sensors.sync import depth_kin_residual  # noqa: E402
from sim.task_peg import PHASES  # noqa: E402

RESULTS = ROOT / "results"
FREE_PHASES = [PHASES.index(p) for p in ("settle", "approach", "align", "retract")]


def stats(x) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def plot_ft(ep: dict, path: Path) -> None:
    S = ep["streams"]
    t = S["t"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    colors = plt.cm.Pastel1(np.arange(len(PHASES)))
    for a in ax:
        for i, name in enumerate(PHASES):
            m = S["phase"] == i
            if m.any():
                a.axvspan(t[m][0], t[m][-1], color=colors[i], alpha=0.5, lw=0,
                          label=name if a is ax[0] else None)
        c = S["gt_contact"].astype(bool)
        a.fill_between(t, 0, 1, where=c, transform=a.get_xaxis_transform(), color="k", alpha=0.08,
                       lw=0, label="peg-fixture contact (ground truth)" if a is ax[0] else None)
    ax[0].plot(t, S["ft_raw"][:, 2], lw=0.8, label="raw F_z (sensor frame)")
    ax[0].plot(t, S["ft_comp"][:, 2], lw=0.8, label="compensated F_z")
    ax[0].set_ylabel("force z [N]")
    ax[0].legend(fontsize=7, ncol=3, loc="upper left")
    ax[1].plot(t, np.linalg.norm(S["ft_comp"][:, :3], axis=1), lw=0.8, label="|F| compensated")
    ax[1].plot(t, np.linalg.norm(S["gt_contact_wrench"][:, :3], axis=1), lw=0.8, ls="--",
               label="|contact force| ground truth")
    ax[1].set_ylabel("force [N]")
    ax[1].legend(fontsize=7)
    ax[2].plot(t, np.linalg.norm(S["ft_comp_tip"][:, 3:], axis=1), lw=0.8, label="|torque| at peg tip (compensated)")
    ax[2].set_ylabel("torque [N m]")
    ax[2].set_xlabel("time [s]")
    ax[2].legend(fontsize=7)
    fig.suptitle("Wrist F/T during a nominal peg insertion (simulated Franka Panda, MuJoCo)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(n_episodes: int) -> dict:
    t0 = time.time()
    RESULTS.mkdir(exist_ok=True)
    sc = build_scene()
    cam = DepthCamera(sc.model, sc.sensor_cfg["depth"])
    seed = sc.task_cfg["seed"]
    calib = run_calibration(sc, seed, cam)
    CALIB_PATH.write_text(json.dumps(calib, indent=2))
    top = sc.task_cfg["hole"]["top_z"]

    succ, depth_reached, fmax_insert = [], [], []
    ft_raw_f, ft_comp_f, ft_raw_t, ft_comp_t = [], [], [], []
    depth_err_free, depth_valid_free, worst = [], [], []
    resid = {f"{src}_{mode}": [] for src in ("intended", "reported") for mode in ("on", "off")}
    sensor_fault_ticks, total_ticks = 0, 0
    for i in range(n_episodes):
        ep = run_episode(sc, calib, seed, i, cam)
        S, D, M = ep["streams"], ep["depth"], ep["meta"]
        succ.append(M["success"])
        depth_reached.append(M["insertion_depth_m"])
        ins = S["phase"] == PHASES.index("insert")
        fmax_insert.append(float(np.linalg.norm(S["ft_comp"][ins, :3], axis=1).max()))
        free = np.isin(S["phase"], FREE_PHASES) & ~S["gt_contact"].astype(bool) & (S["gt_tip_pos"][:, 2] > top + 0.01)
        ft_raw_f += np.linalg.norm(S["ft_raw"][free, :3], axis=1).tolist()
        ft_comp_f += np.linalg.norm(S["ft_comp"][free, :3], axis=1).tolist()
        ft_raw_t += np.linalg.norm(S["ft_raw"][free, 3:], axis=1).tolist()
        ft_comp_t += np.linalg.norm(S["ft_comp"][free, 3:], axis=1).tolist()
        j = np.searchsorted(S["t"], D["t_capture"] - 1e-9)
        dfree = free[j]
        err = np.linalg.norm(D["tip_est"] - S["gt_tip_pos"][j], axis=1)
        depth_err_free += (1000 * err[dfree]).tolist()
        worst += [{"episode": i, "t_capture": float(D["t_capture"][f]), "err_mm": float(1000 * err[f])}
                  for f in np.nonzero(dfree & (err > 0.005))[0]]
        depth_valid_free += (~np.isnan(err[dfree])).tolist()
        ok = ~np.isnan(D["tip_est"][:, 0])
        for src in ("intended", "reported"):
            for mode in ("on", "off"):
                r = depth_kin_residual(S["t"], S[f"tip_fk_{src}"], D["t_capture"][ok], D["t_arrival"][ok],
                                       D["tip_est"][ok], mode)
                resid[f"{src}_{mode}"] += (1000 * r).tolist()
        sensor_fault_ticks += int((S["ft_health"] > 0).sum()) + int((D["health"] > 0).sum())
        total_ticks += len(S["t"]) + len(D["t_capture"])
        if i == 0:
            plot_ft(ep, RESULTS / "day1_ft_insertion.png")
        print(f"episode {i:02d}: success={M['success']} depth={1000 * M['insertion_depth_m']:.2f} mm", flush=True)
    cam.close()

    rate = float(np.mean(succ))
    d_err = stats(depth_err_free)
    ftb, fta = stats(ft_raw_f), stats(ft_comp_f)
    r_stats = {k: stats(v) for k, v in resid.items()}
    out = {
        "description": "Day-1 checks, simulated Franka Panda (MuJoCo) peg-in-hole",
        "seed": seed, "n_episodes": n_episodes,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "insertion": {"success_rate": rate, "n_success": int(np.sum(succ)),
                      "insertion_depth_mm": stats(1000 * np.array(depth_reached)),
                      "max_force_during_insert_N": stats(fmax_insert),
                      "pass": rate >= 0.95},
        "depth_tip_error_free_motion_mm": {**d_err, "valid_fraction": float(np.mean(depth_valid_free)),
                                           "frac_over_5mm": float(np.mean(np.array(depth_err_free)[~np.isnan(depth_err_free)] > 5.0)),
                                           "worst_frames": sorted(worst, key=lambda w: -w["err_mm"])[:10],
                                           "pass": bool(d_err.get("p95", np.inf) <= 5.0)},
        "ft_free_motion_residual": {
            "force_N": {"before": ftb, "after": fta},
            "torque_Nm": {"before": stats(ft_raw_t), "after": stats(ft_comp_t)},
            "pass": fta["mean"] < 0.2 * ftb["mean"]},
        "ft_calibration": {"estimate": calib["ft"], "truth": calib["ft_truth_for_report_only"]},
        "camera_calibration": {**{k: calib["camera"][k] for k in ("before", "after", "fit_residual_mm",
                                                                    "n_poses", "n_used")},
                               "pass": calib["camera"]["after"]["trans_err_mm"] < calib["camera"]["before"]["trans_err_mm"]
                               and calib["camera"]["after"]["rot_err_deg"] < calib["camera"]["before"]["rot_err_deg"]},
        "sync_depth_vs_kinematics_residual_mm": {
            **r_stats, "delay_s": sc.sensor_cfg["depth"]["delay"],
            "pass": r_stats["intended_on"]["median"] < r_stats["intended_off"]["median"]
            and r_stats["reported_on"]["median"] < r_stats["reported_off"]["median"]},
        "sensor_health_nominal": {"flagged_samples": sensor_fault_ticks, "total_samples": total_ticks},
        "ft_plot": "results/day1_ft_insertion.png",
        "runtime_s": time.time() - t0,
    }
    (RESULTS / "day1_checks.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    a = ap.parse_args()
    res = main(a.episodes)
    summary = {k: v for k, v in res.items() if k not in ("ft_calibration",)}
    print(json.dumps(summary, indent=2))
