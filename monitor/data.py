"""Memory-light episode loading for the monitors (simulated Franka Panda, MuJoCo dataset).

Only monitor-visible parquet columns are read; `gt_*` columns never are. From the depth .npz
only the tiny per-frame `health` array is read (lazy per-key access), and the file is closed
at once; the depth `frames` array is never loaded. Frame timing follows the dataset convention:
frame i is captured at 0.1*(i+1) s and arrives `depth.delay` later.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

VEC = {
    "q_intended": [f"q_intended_{i}" for i in range(7)],
    "q_reported": [f"q_reported_{i}" for i in range(7)],
    "qd_reported": [f"qd_reported_{i}" for i in range(7)],
    "ft_raw": [f"ft_raw_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")],
    "ft_comp": [f"ft_comp_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")],
    "tip_fk_intended": [f"tip_fk_intended_{a}" for a in "xyz"],
    "depth_tip_est": [f"depth_tip_est_{a}" for a in "xyz"],
}
SCALAR = ["t", "phase", "depth_stamp", "ft_health"]
LABELS = ["label", "sensor_fault_label"]       # evaluation only, never given to a detector


@dataclass
class Episode:
    id: str
    fault_type: str
    onset_row: int | None
    end_row: int | None
    x: dict            # monitor-visible arrays (float32 / int)
    labels: dict       # label arrays, evaluation only

    @property
    def n(self) -> int:
        return len(self.x["t"])

    def nominal_mask(self) -> np.ndarray:
        """Rows that count as nominal time: whole N0 episode, or rows before the onset."""
        m = np.ones(self.n, bool)
        if self.onset_row is not None:
            m[self.onset_row:] = False
        return m


def load_manifest() -> dict:
    return json.loads((DATA / "manifest.json").read_text())


def load_splits() -> dict:
    return json.loads((DATA / "splits.json").read_text())


def depth_health_rows(npz_path: Path, t: np.ndarray, delay: float) -> np.ndarray:
    """Per-row depth-health code: the code of the most recently *arrived* frame (0 before)."""
    with np.load(npz_path) as z:          # lazy: only `health` is decompressed
        h = np.asarray(z["health"]).astype(np.int16)
    t_arr = 0.1 * (np.arange(len(h)) + 1) + delay
    idx = np.searchsorted(t_arr, t + 1e-9, side="right") - 1
    out = np.zeros(len(t), np.int16)
    out[idx >= 0] = h[idx[idx >= 0]]
    return out


def load_episode(meta: dict, delay: float, episodes_dir: Path | None = None) -> Episode:
    d = episodes_dir or DATA / "episodes"
    cols = SCALAR + LABELS + [c for v in VEC.values() for c in v]
    df = pd.read_parquet(d / f"{meta['id']}.parquet", columns=cols)
    x = {k: df[k].to_numpy() for k in SCALAR}
    for k, names in VEC.items():
        x[k] = df[names].to_numpy(np.float64)
    x["depth_health"] = depth_health_rows(d / f"{meta['id']}_depth.npz", x["t"], delay)
    labels = {k: df[k].to_numpy(np.int8) for k in LABELS}
    return Episode(meta["id"], meta["fault_type"], meta["onset_row"], meta["end_row"], x, labels)


def intended_orientations(q_intended: np.ndarray, kin) -> np.ndarray:
    """Sensor (= tip) orientation from FK of the intended command, (n, 3, 3)."""
    return np.stack([kin.fk(q)[1] for q in q_intended])
