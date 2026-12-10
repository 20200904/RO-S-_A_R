"""Evaluation-only node: records fault onset (from /ground_truth/label) and the first
/monitor/alarm=True after it, then writes a JSON file. Not part of the monitor."""
from __future__ import annotations

import json
import time

import common as C  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import Bool, Float32  # noqa: E402


class LatencyRecorder(Node):
    def __init__(self):
        super().__init__("latency_recorder")
        self.declare_parameter("out", "")
        self.out = self.get_parameter("out").value
        self.onset_ns = None
        self.first_alarm_after_ns = None
        self.alarm_events_before_onset = 0
        self.alarm_events_total = 0
        self.prev = False
        self.n_alarm_msgs = 0
        self.info: dict = {}
        self.end_at = None
        self.create_subscription(C.DiagnosticArray, C.T_GT, self.on_gt, 100)
        self.create_subscription(Bool, C.T_ALARM, self.on_alarm, 100)
        self.scores: list = []
        self.create_subscription(Float32, C.T_SCORE, lambda m: self.scores.append(float(m.data)), 100)
        self.create_timer(0.05, self.check_done)

    def on_gt(self, m):
        v = C.diag_values(m, "ground_truth")
        self.info.update({k: v[k] for k in ("episode_id", "fault_type") if k in v})
        if int(v.get("end", 0)):
            self.end_at = time.monotonic() + 0.7          # let the last alarms arrive
            return
        lab = int(v.get("label", 0)) or int(v.get("sensor_fault_label", 0))
        if lab and self.onset_ns is None:
            self.onset_ns = C.ns_from_stamp(m.header.stamp)

    def on_alarm(self, m):
        now = self.get_clock().now().nanoseconds
        self.n_alarm_msgs += 1
        if m.data and not self.prev:
            self.alarm_events_total += 1
            if self.onset_ns is None or now < self.onset_ns:
                self.alarm_events_before_onset += 1
        if m.data and self.onset_ns is not None and self.first_alarm_after_ns is None and now >= self.onset_ns:
            self.first_alarm_after_ns = now
        self.prev = m.data

    def check_done(self):
        if self.end_at is not None and time.monotonic() > self.end_at:
            lat = None if (self.onset_ns is None or self.first_alarm_after_ns is None) else \
                (self.first_alarm_after_ns - self.onset_ns) / 1e9
            res = {**self.info, "onset_stamp_ns": self.onset_ns, "first_alarm_receive_ns": self.first_alarm_after_ns,
                   "e2e_latency_s": lat, "alarm_events_total": self.alarm_events_total,
                   "alarm_events_before_onset": self.alarm_events_before_onset, "alarm_msgs": self.n_alarm_msgs, "scores": self.scores}
            if self.out:
                with open(self.out, "w") as f:
                    json.dump(res, f, indent=1)
            self.get_logger().info(f"latency result: e2e={lat} alarms={self.alarm_events_total}")
            raise SystemExit


def main():
    rclpy.init()
    node = LatencyRecorder()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
