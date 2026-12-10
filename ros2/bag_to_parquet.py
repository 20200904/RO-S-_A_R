"""Convert an mcap bag recorded from the live ROS 2 bridge back into the dataset format.

Rebuilds the 100 Hz columns that travel on topics (t, phase, q_intended_*, q_reported_*,
qd_reported_*, ft_raw_*, label, sensor_fault_label) and the 10 Hz depth frames + capture times.
Time = header stamp - episode start (t0_ns carried on /ground_truth/label).

  .venv/bin/python ros2/bag_to_parquet.py data/bags/N0_000 out.parquet [out_depth.npz]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import rosbag2_py  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from rosidl_runtime_py.utilities import get_message  # noqa: E402


def read_bag(path: str) -> dict:
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
           rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    out: dict = {}
    while r.has_next():
        topic, data, _ = r.read_next()
        out.setdefault(topic, []).append(deserialize_message(data, get_message(types[topic])))
    return out


def bag_to_frames(path: str) -> tuple[pd.DataFrame, dict]:
    msgs = read_bag(path)
    gt = [m for m in msgs[C.T_GT] if C.diag_values(m, "ground_truth").get("end") == "0"]
    t0 = int(C.diag_values(gt[0], "ground_truth")["t0_ns"])
    rows: dict = {}

    def put(ns, **kw):
        rows.setdefault(ns, {}).update(kw)

    for m in msgs[C.T_JOINT_CMD]:
        put(C.ns_from_stamp(m.header.stamp), **{f"q_intended_{i}": v for i, v in enumerate(m.points[0].positions)})
    for m in msgs[C.T_JOINT_STATES]:
        put(C.ns_from_stamp(m.header.stamp), **{f"q_reported_{i}": v for i, v in enumerate(m.position)},
            **{f"qd_reported_{i}": v for i, v in enumerate(m.velocity)})
    for m in msgs[C.T_WRENCH]:
        w = m.wrench
        put(C.ns_from_stamp(m.header.stamp), ft_raw_fx=w.force.x, ft_raw_fy=w.force.y, ft_raw_fz=w.force.z,
            ft_raw_tx=w.torque.x, ft_raw_ty=w.torque.y, ft_raw_tz=w.torque.z)
    for m in msgs[C.T_PHASE]:
        put(C.ns_from_stamp(m.stamp), phase=C.PHASES.index(m.frame_id))
    for m in gt:
        v = C.diag_values(m, "ground_truth")
        put(C.ns_from_stamp(m.header.stamp), label=int(v["label"]), sensor_fault_label=int(v["sensor_fault_label"]))
    ns = sorted(rows)
    df = pd.DataFrame([rows[k] for k in ns])
    df.insert(0, "t", (np.array(ns) - t0) / 1e9)
    imgs = msgs.get(C.T_DEPTH, [])
    depth = {"frames": np.stack([C.image_to_array(m) for m in imgs]).astype(np.float16) if imgs else np.zeros((0,)),
             "t_capture": np.array([(C.ns_from_stamp(m.header.stamp) - t0) / 1e9 for m in imgs])}
    return df, depth


if __name__ == "__main__":
    df, depth = bag_to_frames(sys.argv[1])
    df.to_parquet(sys.argv[2], index=False)
    if len(sys.argv) > 3:
        np.savez_compressed(sys.argv[3], **depth)
    print(f"{len(df)} rows, {len(depth['t_capture'])} depth frames")
