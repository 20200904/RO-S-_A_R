"""External depth camera: rendering, intrinsics, back-projection, peg-tip estimate
(integration step 3, first half).

Peg-tip estimate (uses known peg geometry; assumes the task keeps the peg vertical):
  1. foreground = valid pixels closer than a background depth image (captured with the arm
     parked out of view) by more than max(`fg_threshold`, 4 sigma_noise(z)); isolated
     foreground pixels (no 4-connected foreground neighbour) are removed as noise speckle;
  2. back-project foreground to 3D and transform to the base frame with the current
     camera extrinsic estimate; keep points inside the workspace region of interest
     (`roi_min`/`roi_max`, excludes the static robot base and the floor);
  3. peg cluster = points within `tip_band` above the lowest foreground point and within
     3 cm of it horizontally (the peg points down, so it is the lowest part of the arm);
  4. axis (x, y): least-squares circle fit of radius r to the lower peg points (visible
     half-cylinder); tip z: median of the 5 lowest points. If the visible peg is shorter than
     its known length (tip inside the hole), tip z = lower rim of the adapter disc - peg length.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from sim.scene import GROUP_ENV


@dataclass
class Intrinsics:
    width: int
    height: int
    f: float
    cx: float
    cy: float

    @classmethod
    def from_fovy(cls, width: int, height: int, fovy_deg: float) -> "Intrinsics":
        f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2)
        return cls(width, height, f, width / 2.0, height / 2.0)

    def matrix(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])


def backproject(depth: np.ndarray, mask: np.ndarray, K: Intrinsics) -> np.ndarray:
    """Pixels -> points in the MuJoCo camera frame (x right, y up, looking along -z)."""
    v, u = np.nonzero(mask)
    z = depth[v, u].astype(np.float64)
    x = (u + 0.5 - K.cx) * z / K.f
    y = -(v + 0.5 - K.cy) * z / K.f
    return np.column_stack([x, y, -z])


def project(p_cam: np.ndarray, K: Intrinsics) -> np.ndarray:
    z = -p_cam[..., 2]
    u = K.f * p_cam[..., 0] / z + K.cx - 0.5
    v = -K.f * p_cam[..., 1] / z + K.cy - 0.5
    return np.stack([u, v], -1)


class DepthCamera:
    def __init__(self, model: mujoco.MjModel, cfg: dict, cam_name: str = "depth_cam", extra_groups=()):
        """extra_groups: geom groups shown in addition to MuJoCo's default (0-2), e.g. the human
        group 4 when the peg camera should also see the mannequin. Never in the background."""
        self.cfg = cfg
        self.cam = cam_name
        self.extra_groups = tuple(extra_groups)
        self.K = Intrinsics.from_fovy(cfg["width"], cfg["height"], cfg["fovy_deg"])
        self.r = mujoco.Renderer(model, cfg["height"], cfg["width"])
        self.r.enable_depth_rendering()

    def render(self, data: mujoco.MjData, env_only: bool = False) -> np.ndarray:
        opt = mujoco.MjvOption()
        if env_only:
            opt.geomgroup[:] = 0
            opt.geomgroup[GROUP_ENV] = 1
        else:
            for g in self.extra_groups:
                opt.geomgroup[g] = 1
        self.r.update_scene(data, camera=self.cam, scene_option=opt)
        return self.r.render().astype(np.float32)

    def close(self):
        self.r.close()


@dataclass
class TipEstimate:
    ok: bool
    tip_base: np.ndarray     # (3,) NaN if not ok
    n_points: int
    dropout_frac: float
    occluded: bool = False   # tip hidden (e.g. inside the hole); z from the adapter rim instead


def _circle_fit(xy: np.ndarray, c0: np.ndarray, r: float) -> np.ndarray:
    """Gauss-Newton fit of a circle of known radius r to points on part of its circumference."""
    c = c0.copy()
    for _ in range(10):
        d = xy - c
        rr = np.linalg.norm(d, axis=1) + 1e-12
        J = -d / rr[:, None]
        step, *_ = np.linalg.lstsq(J, -(rr - r), rcond=None)
        c = c + step
        if np.linalg.norm(step) < 1e-6:
            break
    return c


def _low_median(z: np.ndarray, k: int = 5) -> float:
    """Median of the k lowest values: robust to a single outlier point."""
    k = min(k, len(z))
    return float(np.median(np.partition(z, k - 1)[:k]))


def remove_speckle(mask: np.ndarray) -> np.ndarray:
    """Drop foreground pixels with no 4-connected foreground neighbour (depth-noise speckle)."""
    f = mask.astype(np.int8)
    n = np.zeros(mask.shape, np.int8)
    n[1:] += f[:-1]
    n[:-1] += f[1:]
    n[:, 1:] += f[:, :-1]
    n[:, :-1] += f[:, 1:]
    return mask & (n > 0)


def estimate_tip(depth: np.ndarray, background: np.ndarray, K: Intrinsics, R_bc: np.ndarray,
                 p_bc: np.ndarray, cfg: dict, peg_cfg: dict, min_points: int = 8) -> TipEstimate:
    """R_bc, p_bc: camera pose in the base frame (current extrinsic estimate).
    peg_cfg: known peg geometry (radius, length, adapter_radius)."""
    r, L, ra = peg_cfg["radius"], peg_cfg["length"], peg_cfg["adapter_radius"]
    valid = depth > 0
    dropout = float(1.0 - valid.mean())
    thr = np.maximum(cfg["fg_threshold"], 4.0 * cfg["noise_k"] * background.astype(np.float64) ** 2)
    fg = remove_speckle(valid & (background - depth > thr))
    nan = np.full(3, np.nan)
    if fg.sum() < min_points:
        return TipEstimate(False, nan, int(fg.sum()), dropout)
    pts = backproject(depth, fg, K) @ R_bc.T + p_bc
    roi = np.all((pts >= cfg["roi_min"]) & (pts <= cfg["roi_max"]), axis=1)
    pts = pts[roi]
    if len(pts) < min_points:
        return TipEstimate(False, nan, int(len(pts)), dropout)
    zmin = _low_median(pts[:, 2])
    i0 = np.argmin(np.abs(pts[:, 2] - zmin))
    near = np.linalg.norm(pts[:, :2] - pts[i0, :2], axis=1) < 0.03
    band = near & (pts[:, 2] < zmin + cfg["tip_band"])
    cl = pts[band]
    if len(cl) < min_points:
        return TipEstimate(False, nan, int(len(cl)), dropout)
    # axis (x, y): start from the centroid pushed away from the camera by 2r/pi (visible half-cylinder)
    peg_pts = cl[cl[:, 2] < zmin + min(cfg["tip_band"], 0.02)]
    peg_pts = peg_pts if len(peg_pts) >= min_points else cl
    view = peg_pts[:, :2].mean(0) - p_bc[:2]
    view /= np.linalg.norm(view) + 1e-12
    c = _circle_fit(peg_pts[:, :2], peg_pts[:, :2].mean(0) + view * 2 * r / np.pi, r)
    # tip z: lowest visible rim, unless the visible peg is shorter than its length (occluded);
    # then use the adapter's lower rim (known geometry: tip = adapter rim - L).
    rad = np.linalg.norm(pts[:, :2] - c, axis=1)
    # adapter candidates sit well above the tip: the visible peg is >= ~30 mm even fully inserted
    adapter = ((rad > r + 0.005) & (rad < ra + 0.004) & (pts[:, 2] > zmin + cfg["adapter_min_height"])
               & (pts[:, 2] < zmin + L + 0.02))
    tip_z, occluded = zmin, False
    if adapter.sum() >= 3:
        z_adapter = _low_median(pts[adapter, 2])
        if z_adapter - zmin < L - cfg["occlusion_tol"]:
            tip_z, occluded = z_adapter - L, True
    return TipEstimate(True, np.array([c[0], c[1], tip_z]), int(len(cl)), dropout, occluded)
