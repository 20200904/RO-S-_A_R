"""Streaming access to the human-detection dataset: one episode chunk in memory at a time.

`episodes(split)` lists the manifest entries of a split; `load_frames(id)` reads one episode's
safety-camera frames; `FrameStream` is a torch IterableDataset that streams shuffled frames
from a small buffer of episodes (never the whole dataset). `verify` checks every file hash and
the dataset SHA-256 against the manifest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZONE_NAMES = ("safe", "slow", "stop")


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class HumanData:
    def __init__(self, cfg: dict, root: Path | None = None):
        d = cfg["data"]
        self.root = Path(root) if root else resolve(d["root"])
        self.manifest = json.loads(resolve(d["manifest"]).read_text())
        self.splits = json.loads(resolve(d["splits"]).read_text())["splits"]
        self.by_id = {e["id"]: e for e in self.manifest["episodes"]}
        self.roots = {i: self.root for i in self.by_id}
        sh = cfg.get("data_shift")
        if sh and root is None and resolve(sh["manifest"]).exists():     # test_shift_* splits
            m = json.loads(resolve(sh["manifest"]).read_text())
            self.shift_manifest = m
            for e in m["episodes"]:
                if e["id"] in self.by_id:
                    raise ValueError(f"episode id {e['id']} in both datasets")
                self.by_id[e["id"]] = e
                self.roots[e["id"]] = resolve(sh["root"])
            self.splits = {**self.splits, **json.loads(resolve(sh["splits"]).read_text())["splits"]}

    def path(self, eid: str, suffix: str) -> Path:
        return self.roots[eid] / f"{eid}{suffix}"

    def episodes(self, split: str) -> list[dict]:
        return [self.by_id[i] for i in self.splits[split]]

    def load_frames(self, eid: str, keys=("rgb", "depth", "mask", "gt_zone", "row", "t")) -> dict:
        with np.load(self.path(eid, "_frames.npz")) as z:
            return {k: np.asarray(z[k]) for k in keys}

    def verify(self, progress: bool = False) -> str:
        """Recompute every file's SHA-256 and the dataset hash; raise on any mismatch."""
        files = []
        for i, e in enumerate(self.manifest["episodes"]):
            for name, want in e["files"].items():
                h = hashlib.sha256()
                with open(self.root / name, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                if h.hexdigest() != want:
                    raise ValueError(f"hash mismatch: {name}")
                files.append((name, want))
            if progress and (i + 1) % 100 == 0:
                print(f"verified {i + 1}/{len(self.manifest['episodes'])} episodes", flush=True)
        ds = hashlib.sha256("\n".join(f"{n} {h}" for n, h in sorted(files)).encode()).hexdigest()
        if ds != self.manifest["dataset_sha256"]:
            raise ValueError("dataset_sha256 mismatch")
        return ds


# ---------------------------------------------------------------------- model inputs
def to_input(rgb: np.ndarray, depth: np.ndarray | None, norm: dict) -> np.ndarray:
    """(N,H,W,3) uint8 [+ (N,H,W) depth] -> (N,C,H,W) float32, normalised with train statistics."""
    x = (rgb.astype(np.float32) / 255.0 - np.asarray(norm["rgb_mean"], np.float32)) / np.asarray(norm["rgb_std"], np.float32)
    x = x.transpose(0, 3, 1, 2)
    if depth is not None:
        d = depth.astype(np.float32)
        dn = np.where(d > 0, (d - norm["depth_mean"]) / norm["depth_std"], 0.0).astype(np.float32)
        x = np.concatenate([x, dn[:, None]], 1)       # invalid depth (0) -> 0 after normalisation
    return np.ascontiguousarray(x)


def norm_stats(data: HumanData, split: str = "train") -> dict:
    """Per-channel RGB mean/std (0-1 scale) and valid-depth mean/std, streamed over a split."""
    s, s2, n, ds, ds2, dn = np.zeros(3), np.zeros(3), 0, 0.0, 0.0, 0
    for e in data.episodes(split):
        f = data.load_frames(e["id"], ("rgb", "depth"))
        x = f["rgb"].reshape(-1, 3).astype(np.float64) / 255.0
        s += x.sum(0)
        s2 += (x ** 2).sum(0)
        n += len(x)
        d = f["depth"].astype(np.float64)
        d = d[d > 0]
        ds += d.sum()
        ds2 += (d ** 2).sum()
        dn += d.size
    mean, dmean = s / n, ds / dn
    return {"split": split, "rgb_mean": mean.tolist(), "rgb_std": np.sqrt(s2 / n - mean ** 2).tolist(),
            "depth_mean": float(dmean), "depth_std": float(np.sqrt(ds2 / dn - dmean ** 2))}


try:
    import torch
    from torch.utils.data import IterableDataset, get_worker_info
except ImportError:            # P0 and the tools that only read data do not need torch
    torch = None
    IterableDataset = object


class FrameStream(IterableDataset):
    """Shuffled frames from a buffer of `buffer_episodes` episodes. Workers take disjoint
    episodes. Call set_epoch(e) before each epoch for a new, reproducible order."""

    def __init__(self, data: HumanData, ids: list[str], norm: dict, rgbd: bool, seed: int, shuffle: bool = True,
                 buffer_episodes: int = 8, hflip: float = 0.0, colour_jitter: float = 0.0, max_frames: int | None = None):
        self.data, self.ids, self.norm, self.rgbd = data, list(ids), norm, rgbd
        self.seed, self.shuffle, self.buf, self.hflip, self.cj = seed, shuffle, buffer_episodes, hflip, colour_jitter
        self.max_frames, self.epoch = max_frames, 0

    def set_epoch(self, e: int) -> None:
        self.epoch = e

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = np.random.default_rng([self.seed, self.epoch, wid])
        order = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.ids)) if self.shuffle \
            else np.arange(len(self.ids))
        mine = [self.ids[i] for i in order[wid::nw]]
        n_out, limit = 0, None if self.max_frames is None else self.max_frames // nw
        for b in range(0, len(mine), self.buf if self.shuffle else 1):
            chunk = [self.data.load_frames(i, ("rgb", "depth", "mask")) for i in mine[b:b + (self.buf if self.shuffle else 1)]]
            rgb = np.concatenate([c["rgb"] for c in chunk])
            depth = np.concatenate([c["depth"] for c in chunk]) if self.rgbd else None
            mask = np.concatenate([c["mask"] for c in chunk])
            idx = rng.permutation(len(rgb)) if self.shuffle else np.arange(len(rgb))
            for k in idx:
                r, m = rgb[k], mask[k]
                dd = depth[k] if depth is not None else None
                if self.shuffle and rng.random() < self.hflip:
                    r, m = r[:, ::-1], m[:, ::-1]
                    dd = dd[:, ::-1] if dd is not None else None
                if self.shuffle and self.cj > 0:          # brightness/contrast jitter (train only)
                    a, c = 1 + rng.uniform(-self.cj, self.cj), rng.uniform(-self.cj, self.cj) * 255
                    r = np.clip(r.astype(np.float32) * a + c, 0, 255).astype(np.uint8)
                x = to_input(r[None], None if dd is None else dd[None], self.norm)[0]
                yield torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(m[None], dtype=np.float32))
                n_out += 1
                if limit is not None and n_out >= limit:
                    return
