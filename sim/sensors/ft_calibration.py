"""F/T gravity and bias compensation (integration step 1).

Model, in the sensor frame, for a static tool of mass m with CoM c:
    F = m * R^T g + b_f
    tau = c x (m * R^T g) + b_t
where R is the sensor-to-base rotation and g = (0, 0, -9.81). Both equations are linear
in the unknowns, so they are solved by ordinary least squares over several static poses.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

G = np.array([0.0, 0.0, -9.81])


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


@dataclass
class FTCalibration:
    mass: float
    com: np.ndarray
    force_bias: np.ndarray
    torque_bias: np.ndarray

    def gravity_wrench(self, R: np.ndarray) -> np.ndarray:
        Fg = self.mass * R.T @ G
        return np.concatenate([Fg, np.cross(self.com, Fg)])

    def compensate(self, wrench: np.ndarray, R: np.ndarray) -> np.ndarray:
        """External (contact) wrench on the tool at the sensor origin, sensor frame."""
        return wrench - self.gravity_wrench(R) - np.concatenate([self.force_bias, self.torque_bias])

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "FTCalibration":
        return cls(float(d["mass"]), np.array(d["com"]), np.array(d["force_bias"]), np.array(d["torque_bias"]))


def fit(rotations, wrenches) -> FTCalibration:
    """rotations: list of 3x3 sensor->base; wrenches: (N,6) mean static readings."""
    rotations = [np.asarray(R) for R in rotations]
    W = np.asarray(wrenches, float)
    A = np.vstack([np.hstack([(R.T @ G)[:, None], np.eye(3)]) for R in rotations])
    x, *_ = np.linalg.lstsq(A, W[:, :3].ravel(), rcond=None)
    mass, bf = x[0], x[1:4]
    B = np.vstack([np.hstack([-skew(mass * R.T @ G), np.eye(3)]) for R in rotations])
    y, *_ = np.linalg.lstsq(B, W[:, 3:].ravel(), rcond=None)
    return FTCalibration(float(mass), y[:3], bf, y[3:6])


def calibration_orientations(R_down: np.ndarray, n: int) -> list[np.ndarray]:
    """n tool orientations: tilts of 0-60 deg at spread azimuths, plus spins about the tool axis,
    so gravity in the sensor frame spans a wide cone (makes bias and CoM identifiable)."""
    out = []
    tilts = [0.0, 0.6, 1.0]
    k = 0
    while len(out) < n:
        tilt = tilts[k % 3]
        az = 2 * np.pi * (k * 0.381966) % (2 * np.pi)       # golden-ratio azimuth spread
        spin = (-1) ** k * 0.8 * (k % 4) / 3
        axis = np.array([np.cos(az), np.sin(az), 0.0])
        out.append(_rot(axis, tilt) @ R_down @ _rot(np.array([0, 0, 1.0]), spin))
        k += 1
    return out


def _rot(axis: np.ndarray, ang: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = skew(a)
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
