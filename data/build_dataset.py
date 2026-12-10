"""Generate the labelled dataset (simulated Franka Panda, MuJoCo).

For each episode writes  <out>/<id>.parquet  (100 Hz streams) and  <out>/<id>_depth.npz
(10 Hz float16 depth frames), then  data/manifest.json  with configs, seed, calibration,
per-episode fault metadata and the SHA-256 of every file. Files are written deterministically
(no timestamps), so the same config + seed gives the same hashes.

  .venv/bin/python data/build_dataset.py [--jobs 2] [--out DIR] [--manifest PATH]
"""
from __future__ import annotations

import argparse
import os
import hashlib
import io
import json
import sys
import time
import zipfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "osmesa")

from sim.episode import run_calibration, run_episode  # noqa: E402
from sim.faults import ALL_TYPES  # noqa: E402
from sim.scene import build_scene, load_config  # noqa: E402

VEC_NAMES = {
    "q_intended": [f"q_intended_{i}" for i in range(7)],
    "q_executed": [f"q_executed_{i}" for i in range(7)],
    "q_reported": [f"q_reported_{i}" for i in range(7)],
    "qd_reported": [f"qd_reported_{i}" for i in range(7)],
    "ft_raw": [f"ft_raw_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")],
    "ft_comp": [f"ft_comp_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")],
    "ft_comp_tip": [f"ft_comp_tip_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")],
    "tip_fk_intended": [f"tip_fk_intended_{a}" for a in "xyz"],
    "tip_fk_reported": [f"tip_fk_reported_{a}" for a in "xyz"],
    "depth_tip_est": [f"depth_tip_est_{a}" for a in "xyz"],
    "gt_qpos": [f"gt_qpos_{i}" for i in range(7)],
    "gt_tip_pos": [f"gt_tip_pos_{a}" for a in "xyz"],
    "gt_tip_quat": [f"gt_tip_quat_{a}" for a in "wxyz"],
    "gt_contact_wrench": [f"gt_contact_wrench_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")],
}
SCALARS = ["t", "phase", "depth_stamp", "ft_health", "gt_contact", "label", "sensor_fault_label"]


def episode_plan(cfg: dict) -> list[dict]:
    """Deterministic list of (id, type, global index)."""
    out, i = [], 0
    for kind in ALL_TYPES:
        for j in range(cfg["counts"].get(kind, 0)):
            out.append({"id": f"{kind}_{j:03d}", "fault_type": kind, "index": i})
            i += 1
    return out


def streams_to_frame(S: dict) -> pd.DataFrame:
    cols = {}
    for k in SCALARS:
        v = S[k]
        cols[k] = v.astype(np.int8) if k in ("phase", "gt_contact", "label", "sensor_fault_label") else (
            v.astype(np.int16) if k == "ft_health" else v.astype(np.float64))
    for k, names in VEC_NAMES.items():
        for j, n in enumerate(names):
            cols[n] = S[k][:, j].astype(np.float64)
    return pd.DataFrame(cols)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, compression="zstd")


def write_npz_deterministic(arrays: dict, path: Path) -> None:
    """Like np.savez_compressed but with fixed zip timestamps (byte-reproducible)."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arrays[name]), allow_pickle=False)
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, buf.getvalue())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ worker
_W: dict = {}


def _init_worker(calib: dict, seed: int, out_dir: str):
    from sim.sensors.depth import DepthCamera
    sc = build_scene()
    _W.update(scene=sc, cam=DepthCamera(sc.model, sc.sensor_cfg["depth"]), calib=calib, seed=seed,
              out=Path(out_dir), fcfg=load_config("faults.yaml"))


def _build_one(item: dict) -> dict:
    sc, cam, calib, seed = _W["scene"], _W["cam"], _W["calib"], _W["seed"]
    rec = None
    if item["fault_type"] == "C2":   # strongest-case replay source: same episode, no fault
        rec = run_episode(sc, calib, seed, item["index"], None)["streams"]
    ep = run_episode(sc, calib, seed, item["index"], cam, item["fault_type"], _W["fcfg"], rec)
    S, D, M = ep["streams"], ep["depth"], ep["meta"]
    pq_path = _W["out"] / f"{item['id']}.parquet"
    npz_path = _W["out"] / f"{item['id']}_depth.npz"
    write_parquet(streams_to_frame(S), pq_path)
    write_npz_deterministic({"frames": D["frame"].astype(np.float16), "t_capture": D["t_capture"],
                             "t_arrival": D["t_arrival"], "tip_est": D["tip_est"], "n_points": D["n_points"],
                             "occluded": D["occluded"], "dropout_frac": D["dropout_frac"],
                             "health": D["health"]}, npz_path)
    nominal_s = (M["onset_row"] if M["onset_row"] is not None else len(S["t"])) * 0.01
    return {"id": item["id"], **M, "n_rows": int(len(S["t"])), "nominal_seconds": float(nominal_s),
            "files": {pq_path.name: sha256(pq_path), npz_path.name: sha256(npz_path)}}


def build(cfg: dict, out_dir: Path, manifest_path: Path, jobs: int = 1, calib: dict | None = None,
          items: list[dict] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    if calib is None:
        from sim.sensors.depth import DepthCamera
        sc = build_scene()
        cam = DepthCamera(sc.model, sc.sensor_cfg["depth"])
        calib = run_calibration(sc, seed, cam)
        cam.close()
    items = items if items is not None else episode_plan(cfg)
    t0 = time.time()
    if jobs > 1:
        # spawn: workers start clean, so no GL context is inherited from the calibration above
        with get_context("spawn").Pool(jobs, _init_worker, (calib, seed, str(out_dir))) as pool:
            eps = []
            for r in pool.imap(_build_one, items):
                eps.append(r)
                print(f"[{len(eps)}/{len(items)}] {r['id']} success={r['success']}", flush=True)
    else:
        _init_worker(calib, seed, str(out_dir))
        eps = []
        for it in items:
            eps.append(_build_one(it))
            print(f"[{len(eps)}/{len(items)}] {eps[-1]['id']} success={eps[-1]['success']}", flush=True)
        _W.pop("cam").close()           # free the OSMesa context now, not at interpreter shutdown
    all_files = sorted((n, h) for e in eps for n, h in e["files"].items())
    dataset_hash = hashlib.sha256("\n".join(f"{n} {h}" for n, h in all_files).encode()).hexdigest()
    summary = {}
    for kind in ALL_TYPES:
        ek = [e for e in eps if e["fault_type"] == kind]
        if ek:
            summary[kind] = {"n": len(ek), "n_success": int(sum(e["success"] for e in ek)),
                             "nominal_minutes": sum(e["nominal_seconds"] for e in ek) / 60.0}
    summary["total_nominal_minutes"] = sum(v["nominal_minutes"] for v in summary.values())
    manifest = {
        "description": "Labelled peg-insertion episodes, simulated Franka Panda (MuJoCo)",
        "seed": seed,
        "configs": {"dataset": cfg, "task": load_config("task.yaml"), "sensors": load_config("sensors.yaml"),
                    "faults": load_config("faults.yaml")},
        "calibration": calib,
        "dataset_sha256": dataset_hash,
        "summary": summary,
        "episodes": eps,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {manifest_path} ({len(eps)} episodes, {time.time() - t0:.0f} s), dataset_sha256={dataset_hash}")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.json")
    a = ap.parse_args()
    cfg = load_config("dataset.yaml")
    build(cfg, a.out or ROOT / cfg["out_dir"], a.manifest, a.jobs)
