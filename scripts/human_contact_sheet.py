"""M1 check: one episode per human behaviour (H0-H6) in the simulated Franka Panda (MuJoCo) cell,
safety camera on. Writes

  results/human_contact_sheet.png   RGB at two early times, then RGB / depth / human mask at the
                                    frame of closest human-robot approach, one row per H type
  results/human_m1_checks.json      per type: mask pixels, frames with the human visible,
                                    min human-robot separation (preview of the M2 ground truth),
                                    render time per safety frame, wall time, peak memory

  MUJOCO_GL=osmesa .venv/bin/python scripts/human_contact_sheet.py
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from sim.episode import EpisodeStepper  # noqa: E402
from sim.human import HUMAN_TYPES, peg_camera_groups  # noqa: E402
from sim.scene import build_scene, load_config  # noqa: E402
from sim.sensors.depth import DepthCamera  # noqa: E402
from sim.sensors.safety_camera import SafetyCamera  # noqa: E402

RESULTS = ROOT / "results"
INDEX0 = 100_000          # episode indices for these preview episodes; disjoint from the peg dataset
EARLY_T = (1.5, 3.5)      # s, times of the two early RGB columns
SEP_CAP = 5.0             # m, distance search cap (mj_geomDistance distmax); H0 is parked beyond it


def min_separation(m, d, human_geoms, robot_geoms) -> float:
    return float(min(mujoco.mj_geomDistance(m, d, int(h), int(r), SEP_CAP, None)
                     for h in human_geoms for r in robot_geoms))


def run_one(sc, calib, seed, index, kind, peg_cam, safety_cam):
    st = EpisodeStepper(sc, calib, seed, index, peg_cam, human_type=kind, safety_camera=safety_cam)
    seps, render_s, peg_pts = [], [], []
    t0 = time.time()
    try:
        while not st.done:
            n_before = len(st.safety)
            tr = time.perf_counter()
            _, depth = st.step()
            if len(st.safety) > n_before:
                render_s.append(time.perf_counter() - tr)   # whole row incl. safety render
                seps.append(min_separation(sc.model, st.rig.d, sc.human.geom_ids, sc.robot_geoms))
            if depth is not None:
                peg_pts.append(int(depth["n_points"]))
        meta = st.behaviour.to_dict() | {"appearance": st.human_meta}
    finally:
        st.close()
    return st.safety, np.array(seps), render_s, time.time() - t0, meta


def main() -> dict:
    hcfg = load_config("human.yaml")
    hcfg["enabled"] = True                    # this script always builds the human layer
    seed = load_config("dataset.yaml")["seed"]
    calib = json.loads((ROOT / "data" / "manifest.json").read_text())["calibration"]
    sc = build_scene(human_cfg=hcfg)
    peg_cam = DepthCamera(sc.model, sc.sensor_cfg["depth"], extra_groups=peg_camera_groups(sc))
    safety_cam = SafetyCamera(sc.model, hcfg["safety_camera"], sc.human.geom_ids)
    stop, slow = hcfg["zones"]["stop_m"], hcfg["zones"]["slow_m"]
    rows, checks = [], {"seed": seed, "index0": INDEX0, "zones": hcfg["zones"],
                        "safety_camera": {k: hcfg["safety_camera"][k] for k in ("width", "height", "rate_hz")},
                        "per_type": {}}
    try:
        for j, kind in enumerate(HUMAN_TYPES):
            frames, seps, render_s, wall, meta = run_one(sc, calib, seed, INDEX0 + j, kind, peg_cam, safety_cam)
            area = np.array([f.mask.sum() for f in frames])
            k_max = int(np.argmax(area))
            k_close = int(np.argmin(seps)) if area.any() else len(frames) - 1
            early = [min(range(len(frames)), key=lambda i: abs(frames[i].t - t)) for t in EARLY_T]
            rows.append((kind, [frames[i] for i in early], frames[k_close]))
            parked = not area.any() and float(seps.min()) >= SEP_CAP
            min_sep = float(seps.min())
            checks["per_type"][kind] = {
                "episode_index": INDEX0 + j, "n_frames": len(frames),
                "frames_with_human_pixels": int((area > 0).sum()),
                "mask_pixels_max": int(area.max()), "mask_pixels_max_t": float(frames[k_max].t),
                "min_separation_m": None if parked else min_sep,
                "min_separation_t": None if parked else float(frames[int(np.argmin(seps))].t),
                "mask_pixels_at_min_separation": int(area[k_close]),
                "zone_reached": "safe" if parked else "stop" if min_sep < stop else "slow" if min_sep < slow else "safe",
                "row_time_with_safety_frame_ms_median": 1000 * float(np.median(render_s)),
                "episode_wall_s": wall, "behaviour": meta}
            print(f"{kind}: mask max {area.max()} px, min sep {'parked' if parked else f'{min_sep:.2f} m'}, "
                  f"{wall:.1f} s", flush=True)
    finally:
        peg_cam.close()
        safety_cam.close()
    checks["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    _sheet(rows, RESULTS / "human_contact_sheet.png")
    (RESULTS / "human_m1_checks.json").write_text(json.dumps(checks, indent=1, default=float))
    print(f"wrote {RESULTS / 'human_contact_sheet.png'} and human_m1_checks.json")
    return checks


def _sheet(rows, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(rows), 5, figsize=(13, 2.1 * len(rows)))
    for i, (kind, early, best) in enumerate(rows):
        panels = [(f.rgb, f"RGB t={f.t:.1f}s") for f in early] + [
            (best.rgb, f"RGB t={best.t:.1f}s (closest approach)"),
            (best.depth, "depth (m, noisy; 0 = invalid)"), (best.mask, f"human mask ({int(best.mask.sum())} px)")]
        for c, (img, title) in enumerate(panels):
            a = ax[i, c]
            if img.ndim == 2 and img.dtype != bool:
                a.imshow(np.ma.masked_equal(img, 0), cmap="viridis", vmin=0, vmax=float(np.percentile(img[img > 0], 99)))
            else:
                a.imshow(img, cmap="gray" if img.dtype == bool else None)
            a.set_title(title, fontsize=7)
            a.set_xticks([]), a.set_yticks([])
        ax[i, 0].set_ylabel(kind, fontsize=11, rotation=0, labelpad=18)
    fig.suptitle("Human safety layer, M1: safety camera per behaviour (simulated Franka Panda, MuJoCo)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
