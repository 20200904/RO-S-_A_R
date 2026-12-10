"""Shared topic names and message conversions for the ROS 2 layer (simulated Franka Panda, MuJoCo)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builtin_interfaces.msg import Time  # noqa: E402
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402

JOINTS = [f"joint{i}" for i in range(1, 8)]
PHASES = ["settle", "approach", "align", "insert", "hold", "retract"]
T_JOINT_CMD = "/joint_command"
T_JOINT_STATES = "/joint_states"
T_WRENCH = "/ft_sensor/wrench"
T_DEPTH = "/camera/depth/image_raw"
T_DEPTH_INFO = "/camera/depth/camera_info"
T_DEPTH_BG = "/camera/depth/background"
T_HEALTH = "/monitor/sensor_health"
T_PHASE = "/planner/phase"
T_GT = "/ground_truth/label"          # evaluation only: the monitor never subscribes
T_SCORE = "/monitor/score"
T_ALARM = "/monitor/alarm"
BASE, CAM_OPT, FLANGE, FT, TIP = "base_link", "depth_camera_optical_frame", "flange", "ft_sensor", "peg_tip"
# MuJoCo camera frame (x right, y up, looking along -z) -> ROS optical frame (x right, y down, z forward)
MJ_TO_OPT = np.diag([1.0, -1.0, -1.0])


def stamp_from_ns(ns: int) -> Time:
    return Time(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))


def ns_from_stamp(st) -> int:
    return int(st.sec) * 1_000_000_000 + int(st.nanosec)


def image_32fc1(arr: np.ndarray, stamp, frame_id: str) -> Image:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    m = Image()
    m.header.stamp, m.header.frame_id = stamp, frame_id
    m.height, m.width = a.shape
    m.encoding, m.is_bigendian, m.step = "32FC1", 0, a.shape[1] * 4
    m.data = a.tobytes()
    return m


def image_to_array(m: Image) -> np.ndarray:
    return np.frombuffer(bytes(m.data), dtype=np.float32).reshape(m.height, m.width)


def camera_info(K, stamp, frame_id: str) -> CameraInfo:
    """ROS convention: pixel centres at integer coordinates, so cx_ros = cx - 0.5 for our
    intrinsics (which put pixel centres at u + 0.5)."""
    m = CameraInfo()
    m.header.stamp, m.header.frame_id = stamp, frame_id
    m.width, m.height = K.width, K.height
    m.distortion_model, m.d = "plumb_bob", [0.0] * 5
    cx, cy = K.cx - 0.5, K.cy - 0.5
    m.k = [K.f, 0.0, cx, 0.0, K.f, cy, 0.0, 0.0, 1.0]
    m.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    m.p = [K.f, 0.0, cx, 0.0, 0.0, K.f, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return m


def intrinsics_from_info(m: CameraInfo):
    from sim.sensors.depth import Intrinsics
    return Intrinsics(int(m.width), int(m.height), float(m.k[0]), float(m.k[2]) + 0.5, float(m.k[5]) + 0.5)


def diag(stamp, statuses: list[tuple[str, int, str, dict]]) -> DiagnosticArray:
    m = DiagnosticArray()
    m.header.stamp = stamp
    for name, level, msg, values in statuses:
        s = DiagnosticStatus(name=name, level=bytes([level]), message=msg, hardware_id=name)
        s.values = [KeyValue(key=k, value=str(v)) for k, v in values.items()]
        m.status.append(s)
    return m


def diag_values(m: DiagnosticArray, name: str) -> dict:
    for s in m.status:
        if s.name == name:
            return {kv.key: kv.value for kv in s.values}
    return {}
