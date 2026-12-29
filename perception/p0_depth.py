"""P0: classical human detector from the safety camera's depth (no learning).

Adapted from the peg camera's foreground step (sim/sensors/depth.py):
  1. foreground = valid pixels closer than the empty-cell background by more than
     max(fg_min, k_sigma * noise_k * bg^2) (the depth-noise model);
  2. remove pixels explained by the robot: the robot's depth image is rendered from the
     REPORTED joint states (available at runtime) with the calibrated camera pose; a foreground
     pixel inside the robot silhouette (grown by robot_dilate px) whose depth is not more than
     robot_tol in front of the robot surface is the robot, not a person;
  3. close 1-px dropout holes, drop components smaller than min_area (8-connected).
Inputs at runtime: depth frame, background, reported joints, camera pose. It never sees RGB, the
segmentation or any ground-truth human data. Camera pose: the episode's mounted (jittered) pose,
i.e. a calibrated camera, as for the background image.
"""
from __future__ import annotations

import itertools

import mujoco
import numpy as np
from scipy import ndimage

from sim.scene import GROUP_ENV, GROUP_PEG

ROBOT_GROUPS = (GROUP_PEG, 2)          # peg + panda visual geoms (what the camera sees)


class P0Renderer:
    """Background and robot depth for the safety camera, from a human-layer scene."""

    def __init__(self, scene, cam_cfg: dict):
        self.sc, self.m = scene, scene.model
        self.d = mujoco.MjData(self.m)
        self.cam = scene.human.safety_cam_id
        self.cfg = cam_cfg
        self.r = mujoco.Renderer(self.m, cam_cfg["height"], cam_cfg["width"])
        self.r.enable_depth_rendering()
        self.o_env, self.o_rob = mujoco.MjvOption(), mujoco.MjvOption()
        self.o_env.geomgroup[:] = 0
        self.o_env.geomgroup[GROUP_ENV] = 1
        self.o_rob.geomgroup[:] = 0
        for g in ROBOT_GROUPS:
            self.o_rob.geomgroup[g] = 1
        scene.reset(self.d)
        scene.human.apply(None, self.d)                 # mannequin parked (and hidden by groups anyway)

    def set_camera(self, pos, quat) -> None:
        self.m.cam_pos[self.cam], self.m.cam_quat[self.cam] = pos, quat

    def _render(self, opt) -> np.ndarray:
        self.r.update_scene(self.d, camera="safety_cam", scene_option=opt)
        return self.r.render().astype(np.float32)

    def background(self) -> np.ndarray:
        """Noise-free depth of the empty cell; no surface / beyond range -> max_range."""
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)          # camera poses are not part of mj_kinematics
        bg = self._render(self.o_env)
        return np.minimum(bg, self.cfg["max_range"]).astype(np.float32)

    def robot(self, q_reported: np.ndarray) -> np.ndarray:
        """Robot depth from reported joints; 0 where the robot is not in the pixel."""
        self.d.qpos[self.sc.arm_qadr] = q_reported
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)          # camera poses are not part of mj_kinematics
        rd = self._render(self.o_rob)
        rd[rd >= self.cfg["max_range"]] = 0.0
        return rd

    def close(self) -> None:
        self.r.close()


def param_grid(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*(grid[k] for k in keys))]


def _robot_min(rd: np.ndarray, r: int) -> np.ndarray:
    """Nearest robot depth within r px (inf where no robot nearby)."""
    x = np.where(rd > 0, rd, np.inf)
    return ndimage.minimum_filter(x, size=2 * r + 1, mode="constant", cval=np.inf) if r > 0 else x


_EIGHT = np.ones((3, 3), bool)


def detect(depth: np.ndarray, bg: np.ndarray, rd: np.ndarray, p: dict, noise_k: float, close_px: int = 1,
           robot_min: np.ndarray | None = None) -> np.ndarray:
    """One frame -> human mask (bool). p: k_sigma, fg_min, robot_tol, robot_dilate, min_area."""
    d = depth.astype(np.float32)
    valid = d > 0
    thr = np.maximum(p["fg_min"], p["k_sigma"] * noise_k * bg ** 2)
    fg = valid & (bg - d > thr)
    rmin = robot_min if robot_min is not None else _robot_min(rd, p["robot_dilate"])
    fg &= ~(d > rmin - p["robot_tol"])                  # explained by the robot
    if close_px:
        fg = ndimage.binary_closing(fg, structure=_EIGHT, iterations=close_px) & (fg | ~valid)
    lab, n = ndimage.label(fg, structure=_EIGHT)
    if n == 0:
        return fg
    area = np.bincount(lab.ravel())
    keep = area >= p["min_area"]
    keep[0] = False
    return keep[lab]


def detect_grid(depth, bg, rd, grid: dict, noise_k: float, close_px: int = 1) -> tuple[list[dict], np.ndarray]:
    """Every setting of the grid for one frame: (settings, (S,H,W) masks). Shares the work:
    one robot min-filter per dilation, one labelling per (k_sigma, fg_min, robot_tol, robot_dilate),
    then each min_area is a cheap filter on the component areas."""
    d = depth.astype(np.float32)
    valid = d > 0
    rmins = {r: _robot_min(rd, r) for r in grid["robot_dilate"]}
    params, masks = [], []
    for ks, fm in itertools.product(grid["k_sigma"], grid["fg_min"]):
        fg0 = valid & (bg - d > np.maximum(fm, ks * noise_k * bg ** 2))
        for tol, r in itertools.product(grid["robot_tol"], grid["robot_dilate"]):
            fg = fg0 & ~(d > rmins[r] - tol)
            if close_px:
                fg = ndimage.binary_closing(fg, structure=_EIGHT, iterations=close_px) & (fg | ~valid)
            lab, n = ndimage.label(fg, structure=_EIGHT)
            area = np.bincount(lab.ravel(), minlength=1)
            for a in grid["min_area"]:
                keep = area >= a
                keep[0] = False
                params.append({"k_sigma": ks, "fg_min": fm, "robot_tol": tol, "robot_dilate": r, "min_area": a})
                masks.append(keep[lab])
    return params, np.stack(masks)
