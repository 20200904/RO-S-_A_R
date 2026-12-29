"""Generate the human-detection dataset (simulated Franka Panda, MuJoCo).

One episode = one chunk on disk, written atomically:
  <out>/<id>.parquet     100 Hz ground truth (separation, zone, collision) + robot joints
  <out>/<id>_frames.npz  10 Hz safety-camera RGB, depth and human mask (compressed)
  <out>/<id>.json        written last: metadata, file hashes and a fingerprint of configs + code
An interrupted build resumes: an episode whose .json fingerprint and file hashes still match is
skipped. Episodes made with other configs/code stop the build unless --rebuild-stale is given.
data/human_manifest.json is written only when every episode is present. Only one episode per
worker is ever in memory, and workers restart every --recycle episodes.

  .venv/bin/python data/build_human_dataset.py [--jobs 2] [--out DIR] [--manifest PATH] [--rebuild-stale]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.build_dataset import sha256, write_npz_deterministic, write_parquet  # noqa: E402
from data.human_splits import human_episode_plan  # noqa: E402
from sim.human import SEGMENTS, ZONES  # noqa: E402
from sim.scene import load_config  # noqa: E402

MANIFEST = ROOT / "data" / "human_manifest.json"
CODE = ["data/build_human_dataset.py", "data/build_dataset.py", "sim/*.py", "sim/sensors/*.py"]


def domain_configs(human_cfg: dict, ds_cfg: dict) -> dict:
    """human.yaml with the layer on: as is (`main`), and with hard_overrides applied (`hard`)."""
    main = copy.deepcopy(human_cfg)
    main["enabled"] = True
    hard = copy.deepcopy(main)
    for section, values in ds_cfg["hard_overrides"].items():
        for key, v in values.items():
            if key not in hard[section]:
                raise KeyError(f"hard_overrides.{section}.{key} is not in human.yaml")
            hard[section][key] = v
    return {"main": main, "hard": hard}


def fingerprint(cfgs: dict, task: dict, sensors: dict, calib: dict, seed: int) -> str:
    """Hash of everything that determines an episode's content apart from its own item."""
    h = hashlib.sha256(json.dumps([cfgs, task, sensors, calib, seed, mujoco.__version__, np.__version__],
                                  sort_keys=True).encode())
    for pat in CODE:
        for p in sorted(ROOT.glob(pat)):
            h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


# ------------------------------------------------------------------ worker
_W: dict = {}


def _init_worker(cfgs, calib, seed, out_dir, fp, shifts=None, base="main"):
    """shifts: {domain: shift cfg} for test_shift domains (data/build_human_shift.py); the scene is
    built from cfgs[base]."""
    from sim.scene import build_scene
    from sim.sensors.safety_camera import SafetyCamera
    sc = build_scene(human_cfg=cfgs[base])
    cam = SafetyCamera(sc.model, cfgs[base]["safety_camera"], sc.human.geom_ids)
    _W.update(scene=sc, cam=cam, cfgs=cfgs, calib=calib, seed=seed, out=Path(out_dir), fp=fp, shifts=shifts or {})


def simulate(item: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Run one episode; returns (100 Hz table, frame arrays, metadata)."""
    from sim.episode import EpisodeStepper
    sc = _W["scene"]
    sc.human.cfg = _W["cfgs"][item["domain"]]
    sh = _W["shifts"].get(item["domain"])
    st = EpisodeStepper(sc, _W["calib"], _W["seed"], item["index"], None,
                        human_type=item["human_type"], safety_camera=_W["cam"],
                        shift={"kind": item["domain"], "cfg": sh} if sh else None)
    try:
        cam_id = sc.human.safety_cam_id
        human = {**st.behaviour.to_dict(), "appearance": st.human_meta,
                 "true_cam_pos": sc.model.cam_pos[cam_id].tolist(), "true_cam_quat": sc.model.cam_quat[cam_id].tolist()}
        if sh:      # the pose the models believe (calibrated before the shift), and what changed
            human.update(calib_cam_pos=st.shift_meta["calib_cam_pos"], calib_cam_quat=st.shift_meta["calib_cam_quat"],
                         shift=st.shift_meta)
        rows, frame_rows = [], []
        while not st.done:
            n = len(st.safety)
            row, _ = st.step()
            rows.append({k: row[k] for k in ("t", "phase", "q_reported", "gt_tip_pos", "gt_sep_min", "gt_zone",
                                             "gt_collision", "gt_nearest_segment")})
            if len(st.safety) > n:
                frame_rows.append(len(rows) - 1)
        frames = st.safety
    finally:
        st.close()
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    df = pd.DataFrame({"t": col["t"], "phase": col["phase"].astype(np.int8),
                       **{f"q_reported_{i}": col["q_reported"][:, i] for i in range(7)},
                       **{f"gt_tip_pos_{a}": col["gt_tip_pos"][:, i] for i, a in enumerate("xyz")},
                       "gt_sep_min": col["gt_sep_min"], "gt_zone": col["gt_zone"].astype(np.int8),
                       "gt_collision": col["gt_collision"].astype(np.int8),
                       "gt_nearest_segment": col["gt_nearest_segment"].astype(np.int8)})
    fr = np.array(frame_rows, np.int32)
    arrays = {"rgb": np.stack([f.rgb for f in frames]), "depth": np.stack([f.depth for f in frames]).astype(np.float16),
              "mask": np.stack([f.mask for f in frames]).astype(np.uint8), "t": col["t"][fr], "row": fr,
              "gt_sep_min": col["gt_sep_min"][fr], "gt_zone": col["gt_zone"][fr].astype(np.int8)}
    px = arrays["mask"].reshape(len(fr), -1).sum(1)
    sep = float(col["gt_sep_min"].min())
    meta = {**item, "human": human, "n_rows": len(df), "n_frames": len(fr),
            "rows_per_zone": {z: int((col["gt_zone"] == i).sum()) for i, z in enumerate(ZONES)},
            "frames_per_zone": {z: int((arrays["gt_zone"] == i).sum()) for i, z in enumerate(ZONES)},
            "frames_with_human": int((px > 0).sum()),
            "unseen_frames_per_zone": {z: int(((arrays["gt_zone"] == i) & (px == 0)).sum()) for i, z in enumerate(ZONES)},
            "human_pixels": int(px.sum()),
            "min_separation_m": sep if np.isfinite(sep) else None, "collision_rows": int(col["gt_collision"].sum())}
    return df, arrays, meta


def _build_one(item: dict) -> tuple[dict, dict]:
    t0, out = time.time(), _W["out"]
    df, arrays, meta = simulate(item)
    files = {}
    for name, write in ((f"{item['id']}.parquet", lambda p: write_parquet(df, p)),
                        (f"{item['id']}_frames.npz", lambda p: write_npz_deterministic(arrays, p))):
        tmp = out / (name + ".tmp")
        write(tmp)
        files[name] = sha256(tmp)
        os.replace(tmp, out / name)
    meta["files"] = files
    tmp = out / f"{item['id']}.json.tmp"
    tmp.write_text(json.dumps({"fingerprint": _W["fp"], "meta": meta}))
    os.replace(tmp, out / f"{item['id']}.json")
    return meta, {"wall_s": time.time() - t0, "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  "bytes": sum((out / n).stat().st_size for n in files)}


# ------------------------------------------------------------------ build
def existing(item: dict, out: Path, fp: str) -> tuple[str, dict | None]:
    """'done' (with metadata), 'stale' (other configs/code) or 'missing' (absent or damaged)."""
    side = out / f"{item['id']}.json"
    try:
        s = json.loads(side.read_text())
        meta = s["meta"]
        if s["fingerprint"] != fp or any(meta[k] != item[k] for k in item):
            return "stale", None
        ok = all((out / n).exists() and sha256(out / n) == h for n, h in meta["files"].items())
        return ("done", meta) if ok else ("missing", None)
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return "missing", None


def build(cfg: dict, out: Path, manifest_path: Path, jobs: int = 2, recycle: int = 20, rebuild_stale: bool = False,
          items: list[dict] | None = None) -> tuple[dict, dict]:
    """The M2 human-detection dataset (configs/human_dataset.yaml)."""
    human = load_config("human.yaml")
    return build_episodes(items if items is not None else human_episode_plan(cfg), domain_configs(human, cfg), None,
                          "main", cfg["seed"], {"human_dataset": cfg, "human": human},
                          "Human-detection episodes, simulated Franka Panda (MuJoCo)",
                          out, manifest_path, jobs, recycle, rebuild_stale)


def build_episodes(items, cfgs, shifts, base, seed, man_configs, description, out: Path, manifest_path: Path,
                   jobs: int = 2, recycle: int = 20, rebuild_stale: bool = False) -> tuple[dict, dict]:
    out.mkdir(parents=True, exist_ok=True)
    task, sensors = load_config("task.yaml"), load_config("sensors.yaml")
    # same F/T and peg-camera calibration as the peg dataset (does not affect the safety camera)
    calib = json.loads((ROOT / "data" / "manifest.json").read_text())["calibration"]
    fp = fingerprint(cfgs if shifts is None else [cfgs, shifts], task, sensors, calib, seed)
    metas, todo, stale = {}, [], []
    for it in items:
        state, meta = existing(it, out, fp)
        if state == "done":
            metas[it["id"]] = meta
        else:
            todo.append(it)
            if state == "stale":
                stale.append(it["id"])
    if stale and not rebuild_stale:
        raise SystemExit(f"{len(stale)} episodes in {out} were made with other configs or code (e.g. {stale[0]}). "
                         "Pass --rebuild-stale to replace them, or use another --out.")
    print(f"{len(metas)} of {len(items)} episodes already built, {len(todo)} to do, {jobs} job(s)", flush=True)
    t0, stats = time.time(), []
    # A fresh pool per batch frees worker memory (max_tasks_per_child can deadlock in Python 3.12).
    # ProcessPoolExecutor raises if a worker is killed (e.g. out of memory) instead of hanging;
    # finished episodes are on disk, so running the same command again resumes.
    for b in range(0, len(todo), jobs * recycle):
        batch = todo[b:b + jobs * recycle]
        with ProcessPoolExecutor(min(jobs, len(batch)), mp_context=get_context("spawn"), initializer=_init_worker,
                                 initargs=(cfgs, calib, seed, str(out), fp, shifts, base)) as ex:
            futs = [ex.submit(_build_one, it) for it in batch]
            try:
                for f in as_completed(futs):
                    meta, st = f.result()
                    metas[meta["id"]] = meta
                    stats.append(st)
                    print(f"[{len(metas)}/{len(items)}] {meta['id']} {st['wall_s']:.1f} s, "
                          f"{st['bytes'] / 1e6:.1f} MB, worker peak {st['rss_mb']:.0f} MB", flush=True)
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise
    eps = [metas[it["id"]] for it in items]
    files = sorted((n, h) for e in eps for n, h in e["files"].items())
    man = {"description": description, "seed": seed,
           "configs": {**man_configs, "task": task, "sensors": sensors},
           "segments": list(SEGMENTS), "zones": list(ZONES),
           "dataset_sha256": hashlib.sha256("\n".join(f"{n} {h}" for n, h in files).encode()).hexdigest(),
           "bytes_total": sum((out / n).stat().st_size for n, _ in files), "episodes": eps}
    manifest_path.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {manifest_path} ({len(eps)} episodes, {man['bytes_total'] / 1e6:.0f} MB, {time.time() - t0:.0f} s)")
    return man, {"wall_s": time.time() - t0, "episodes": stats}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--recycle", type=int, default=20, help="restart workers after this many episodes each")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--rebuild-stale", action="store_true")
    a = ap.parse_args()
    cfg = load_config("human_dataset.yaml")
    build(cfg, a.out or ROOT / cfg["out_dir"], a.manifest, a.jobs, a.recycle, a.rebuild_stale)
