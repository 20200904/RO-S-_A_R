"""Sensor-health checks (integration step 6).

These flag a broken *sensor*, reported as `sensor_fault`, so the monitor does not blame
the robot for it:
  * frozen F/T: every channel's std over the last `frozen_window` samples < `frozen_std`
    (a live sensor always has noise);
  * F/T saturation: any channel at >= `saturation_frac` of its range;
  * depth dropout: fraction of zero (invalid) pixels in a frame > `depth_dropout_max`;
  * F/T bias: |compensated force| > `ft_bias_threshold` for `ft_bias_window` consecutive
    samples while the planner expects free motion (no contact possible). A bias jump that
    happens during contact is therefore only flagged once the peg is free again.
"""
from __future__ import annotations

from collections import deque

import numpy as np

CODES = {"ft_frozen": 1, "ft_saturated": 2, "depth_dropout": 4, "ft_bias": 8}


class SensorHealth:
    def __init__(self, health_cfg: dict, ft_cfg: dict):
        self.cfg = health_cfg
        self.buf: deque = deque(maxlen=health_cfg["frozen_window"])
        self.limit = np.array([ft_cfg["force_limit"]] * 3 + [ft_cfg["torque_limit"]] * 3)
        self.depth_bad = False
        self._bias_count = 0

    def update_ft(self, wrench: np.ndarray) -> dict:
        self.buf.append(np.asarray(wrench, float))
        frozen = (len(self.buf) == self.buf.maxlen
                  and bool(np.all(np.std(np.array(self.buf), axis=0) < self.cfg["frozen_std"])))
        saturated = bool(np.any(np.abs(wrench) >= self.cfg["saturation_frac"] * self.limit))
        return {"ft_frozen": frozen, "ft_saturated": saturated}

    def update_ft_bias(self, comp_wrench: np.ndarray, expect_free: bool) -> dict:
        over = expect_free and float(np.linalg.norm(comp_wrench[:3])) > self.cfg["ft_bias_threshold"]
        self._bias_count = self._bias_count + 1 if over else 0
        return {"ft_bias": self._bias_count >= self.cfg["ft_bias_window"]}

    def update_depth(self, frame: np.ndarray) -> dict:
        frac = float(np.mean(np.asarray(frame) <= 0))
        self.depth_bad = frac > self.cfg["depth_dropout_max"]
        return {"depth_dropout": self.depth_bad, "depth_dropout_frac": frac}

    @staticmethod
    def code(flags: dict) -> int:
        return sum(v for k, v in CODES.items() if flags.get(k, False))
