"""Wide RGB-D safety camera over the simulated Franka Panda (MuJoCo) cell.

Separate from the 128x128 peg depth camera (sim/sensors/depth.py), which is unchanged.
Each frame renders RGB, depth and segmentation from the same scene; the segmentation's geom
ids give a free per-pixel binary `human` mask. Depth gets the same noise/dropout model as the
peg camera (sim/sensors/noise.py), drawn from its own RNG stream.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from sim.sensors.depth import Intrinsics
from sim.sensors.noise import DepthNoise


@dataclass
class SafetyFrame:
    t: float
    rgb: np.ndarray        # (H, W, 3) uint8
    depth: np.ndarray      # (H, W) float32, m, noisy (0 = dropout or out of range)
    mask: np.ndarray       # (H, W) bool, ground-truth human pixels


class SafetyCamera:
    def __init__(self, model: mujoco.MjModel, cfg: dict, human_geoms, cam_name: str = "safety_cam"):
        self.cfg = cfg
        self.cam = cam_name
        self.K = Intrinsics.from_fovy(cfg["width"], cfg["height"], cfg["fovy_deg"])
        self.r = mujoco.Renderer(model, cfg["height"], cfg["width"])
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        for g in cfg["visible_groups"]:
            self.opt.geomgroup[g] = 1
        self.human = np.zeros(model.ngeom, bool)
        self.human[np.asarray(human_geoms, int)] = True
        self.model = model
        self.dark = None          # test_shift_depth: {"albedo_lo", "albedo_hi", "p_max", "rng"}

    def render(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Noise-free (rgb uint8, depth float32, human mask bool)."""
        self.r.update_scene(data, camera=self.cam, scene_option=self.opt)
        rgb = self.r.render().copy()
        self.r.enable_depth_rendering()
        depth = self.r.render().astype(np.float32)
        depth[depth > self.cfg["max_range"]] = 0.0           # out of range / no surface: invalid
        self.r.disable_depth_rendering()
        self.r.enable_segmentation_rendering()
        seg = self.r.render()
        self.r.disable_segmentation_rendering()
        ids, types = seg[..., 0], seg[..., 1]
        is_geom = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        mask = np.zeros(ids.shape, bool)
        mask[is_geom] = self.human[ids[is_geom]]
        self._ids = np.where(is_geom, ids, -1)
        return rgb, depth, mask

    def albedo(self, ids: np.ndarray) -> np.ndarray:
        """Base-colour luminance of the surface in each pixel (1 where no geom)."""
        m = self.model
        rgba = np.where((m.geom_matid >= 0)[:, None], m.mat_rgba[np.maximum(m.geom_matid, 0)], m.geom_rgba)
        lum = rgba[:, :3] @ np.array([0.2126, 0.7152, 0.0722])
        return np.where(ids >= 0, lum[np.maximum(ids, 0)], 1.0)

    def capture(self, data: mujoco.MjData, t: float, noise: DepthNoise) -> SafetyFrame:
        rgb, depth, mask = self.render(data)
        d = noise.apply(depth)
        if self.dark is not None:              # dark, absorbent surfaces return no depth
            c = self.dark
            a = self.albedo(self._ids)
            p = c["p_max"] * np.clip((c["albedo_hi"] - a) / (c["albedo_hi"] - c["albedo_lo"]), 0.0, 1.0)
            d[c["rng"].random(d.shape) < p] = 0.0
        return SafetyFrame(t, rgb, d, mask)

    def close(self) -> None:
        self.r.close()
