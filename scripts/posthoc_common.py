"""Shared helpers for the M3 post-hoc error analysis (docs/M3_ERROR_ANALYSIS_PLAN.md).
Simulated Franka Panda (MuJoCo) human-detection models. Analysis only: nothing here changes a
model, a threshold or a present rule, and nothing writes results/perception_*_final.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "posthoc"
RUNS = ROOT / "runs" / "posthoc"
MODELS = ("P0", "P1", "P1_jitter", "P3")
SPLITS = ("test", "test_hard", "test_shift_scene", "test_shift_camera", "test_shift_depth")
SCRIPTS = ("scripts/posthoc_common.py", "scripts/posthoc_dump_predictions.py", "scripts/posthoc_scene_labels.py",
           "scripts/posthoc_analysis.py", "scripts/run_posthoc.sh")
LABELS = ("none", "robot", "obstacle", "box", "floor", "other")      # pixel classes (stage B)
POSTHOC_NOTE = ("POST-HOC analysis of the final M3 test runs. No model, threshold or present rule was changed; "
                "the M3 test results remain those in results/perception_test_table.md.")


def script_shas() -> dict:
    return {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in SCRIPTS if (ROOT / s).exists()}


def provenance(require_clean: bool = True) -> dict:
    from perception.provenance import git_state, require_clean_commit
    g = require_clean_commit() if require_clean else git_state()
    return {"posthoc": True, "note": POSTHOC_NOTE, **g, "posthoc_scripts_sha256": script_shas(),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}


def write_json(path: Path, obj: dict) -> None:
    from perception.provenance import write_json_atomic
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, obj)


def final_json(model: str) -> dict:
    return json.loads((RESULTS / f"perception_{model}_final.json").read_text())


# ------------------------------------------------------------------ masks and runs
def pack(masks: np.ndarray) -> np.ndarray:
    """(F,H,W) bool -> (F, ceil(H*W/8)) uint8."""
    return np.packbits(masks.reshape(len(masks), -1).astype(bool), axis=1)


def unpack(packed: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    n = shape[0] * shape[1]
    return np.unpackbits(packed, axis=1, count=n).astype(bool).reshape(len(packed), *shape)


def runs_of(flags: np.ndarray) -> list[int]:
    """Lengths of the runs of consecutive True values."""
    f = np.concatenate([[False], np.asarray(flags, bool), [False]])
    d = np.diff(f.astype(np.int8))
    return (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist()


def largest_cc(mask: np.ndarray) -> tuple[int, int]:
    """(size of the largest 8-connected component, number of components)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    if n == 0:
        return 0, 0
    return int(np.bincount(lab.ravel())[1:].max()), int(n)


# ------------------------------------------------------------------ bootstrap
def bootstrap_ci(per_episode: dict[str, np.ndarray], stat, n_boot: int = 2000, seed: int = 0,
                 idx: np.ndarray | None = None) -> dict:
    """Percentile 95% interval of stat(sums over resampled episodes). per_episode: name -> (E,) sums.
    idx (n_boot, E) can be passed to pair two models on the same resamples."""
    E = len(next(iter(per_episode.values())))
    if idx is None:
        idx = np.random.default_rng(seed).integers(0, E, size=(n_boot, E))
    vals = np.array([stat({k: v[i].sum() for k, v in per_episode.items()}) for i in idx], float)
    point = stat({k: v.sum() for k, v in per_episode.items()})
    ok = vals[np.isfinite(vals)]
    return {"point": point, "lo": float(np.percentile(ok, 2.5)) if len(ok) else None,
            "hi": float(np.percentile(ok, 97.5)) if len(ok) else None, "n_boot": len(idx)}


# ------------------------------------------------------------------ geometry
def cam_rotation(quat) -> np.ndarray:
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    return R.reshape(3, 3)          # columns: camera x (right), y (up), z (backwards) in world


def backproject(depth: np.ndarray, sel: np.ndarray, pos, quat, fovy_deg: float) -> np.ndarray:
    """World points (N,3) of the pixels in sel with valid depth (MuJoCo camera looks along -z;
    depth is the distance along the optical axis; image row 0 at the top)."""
    H, W = depth.shape
    v, u = np.nonzero(sel & (depth > 0))
    d = depth[v, u].astype(float)
    f = 0.5 * H / np.tan(np.deg2rad(fovy_deg) / 2)
    pc = np.stack([(u + 0.5 - W / 2) / f * d, -(v + 0.5 - H / 2) / f * d, -d], 1)
    return np.asarray(pos, float) + pc @ cam_rotation(quat).T


class RobotDistance:
    """Distance from points to the robot's full collision geometry (link convex hulls incl. the
    base, and the peg) at given joint angles. Candidates come from a k-d tree over surface samples;
    the closest ones are refined exactly with mj_geomDistance against a tiny sphere placed at the
    point."""

    def __init__(self, scene, spacing: float = 0.01, refine: int = 3, seed: int = 0):
        import mujoco
        from scipy.spatial import ConvexHull
        self.mj, self.m = mujoco, scene.model
        self.d = mujoco.MjData(self.m)
        self.geoms = [int(g) for g in scene.robot_geoms]
        self.refine = refine
        rng = np.random.default_rng(seed)
        self.local, self.owner = [], []
        m = self.m
        for gi, g in enumerate(self.geoms):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
                h = ConvexHull(v)
                pts = [v[h.vertices]]
                for tri in h.simplices:
                    a, b, c = v[tri]
                    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a))
                    n = int(np.ceil(area / spacing ** 2))
                    r1, r2 = rng.random(n), rng.random(n)
                    s = np.sqrt(r1)
                    pts.append((1 - s)[:, None] * a + (s * (1 - r2))[:, None] * b + (s * r2)[:, None] * c)
                p = np.concatenate(pts)
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                r, hl = m.geom_size[g][:2]
                nz, nt = max(2, int(2 * hl / spacing) + 1), max(8, int(2 * np.pi * r / spacing))
                t = np.linspace(0, 2 * np.pi, nt, endpoint=False)
                z = np.linspace(-hl, hl, nz)
                side = np.stack([np.repeat(r * np.cos(t)[None], nz, 0).ravel(), np.repeat(r * np.sin(t)[None], nz, 0).ravel(),
                                 np.repeat(z[:, None], nt, 1).ravel()], 1)
                rr = np.linspace(0, r, max(2, int(r / spacing) + 1))
                disc = np.stack([np.outer(rr, np.cos(t)).ravel(), np.outer(rr, np.sin(t)).ravel()], 1)
                caps = [np.c_[disc, np.full(len(disc), s * hl)] for s in (-1, 1)]
                p = np.concatenate([side, *caps])
            else:
                raise ValueError(f"unsupported robot geom type {m.geom_type[g]}")
            self.local.append(p)
            self.owner.append(np.full(len(p), gi))
        self.owner = np.concatenate(self.owner)
        # the probe: a human sphere geom shrunk to a point (this MjModel copy is used for nothing else)
        self.probe = next(int(g) for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                          and int(g) not in self.geoms and m.geom_group[g] == 4)
        m.geom_size[self.probe, 0] = 1e-5
        m.geom_rbound[self.probe] = 1e-5
        self.tree = None

    def set_q(self, q: np.ndarray) -> None:
        from scipy.spatial import cKDTree
        self.d.qpos[:len(q)] = q
        self.mj.mj_kinematics(self.m, self.d)
        world = [self.d.geom_xpos[g] + p @ self.d.geom_xmat[g].reshape(3, 3).T for g, p in zip(self.geoms, self.local)]
        self.tree = cKDTree(np.concatenate(world))

    def exact(self, p: np.ndarray, geoms) -> float:
        self.d.geom_xpos[self.probe] = p
        self.d.geom_xmat[self.probe] = np.eye(3).ravel()
        return min(self.mj.mj_geomDistance(self.m, self.d, self.probe, self.geoms[g], 10.0, None) for g in geoms) + 1e-5

    def min_distance(self, pts: np.ndarray) -> float:
        """Minimum distance from any point to the robot (inf if no points)."""
        if len(pts) == 0:
            return float("inf")
        dist, idx = self.tree.query(pts)
        best = float("inf")
        for j in np.argsort(dist)[:self.refine]:
            near = self.tree.query_ball_point(pts[j], dist[j] + 0.02)
            best = min(best, self.exact(pts[j], sorted(set(self.owner[near].tolist()))))
        return best
