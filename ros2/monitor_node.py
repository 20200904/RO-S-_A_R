"""ROS 2 monitor node: runs D1 (independent cross-check) live with the frozen Day-3 parameters
(results/d1_frozen.json) and publishes /monitor/score and /monitor/alarm.

Inputs: intended command, raw F/T, depth image (+ camera_info, background), planner phase and
sensor health. The camera pose comes from /tf_static through tf2. It never subscribes to
/joint_states (reported joints) or /ground_truth/label.
Rows are synchronised by header stamp: a row is processed once its command, wrench, phase and
health messages (same stamp) have all arrived.
"""
from __future__ import annotations

import numpy as np

import common as C  # noqa: E402

import rclpy  # noqa: E402
from geometry_msgs.msg import WrenchStamped  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from rclpy.time import Time  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import Bool, Float32, Header  # noqa: E402
from tf2_ros import Buffer, TransformListener  # noqa: E402
from trajectory_msgs.msg import JointTrajectory  # noqa: E402

from monitor.d1_online import D1Online, load_frozen  # noqa: E402
from sim.controller import DLSIK  # noqa: E402
from sim.scene import HOME_Q, build_scene  # noqa: E402
from sim.sensors.depth import estimate_tip  # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class MonitorNode(Node):
    def __init__(self):
        super().__init__("motion_monitor")
        self.declare_parameter("frozen", str(C.ROOT / "results" / "d1_frozen.json"))
        fz = load_frozen(self.get_parameter("frozen").value)
        self.d1 = D1Online(fz)
        self.thr = self.d1.threshold
        sc = build_scene()
        self.kin = DLSIK(sc.kin_model, sc.tip_site, sc.arm_qadr, sc.arm_dofadr, HOME_Q)
        self.depth_cfg, self.peg_cfg = sc.sensor_cfg["depth"], sc.task_cfg["peg"]
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.K = self.bg = None
        self.rows: dict = {}
        self.pending_depth: list = []
        self.last_ns = -1
        self.create_subscription(JointTrajectory, C.T_JOINT_CMD, lambda m: self.part(m, "cmd"), 50)
        self.create_subscription(WrenchStamped, C.T_WRENCH, lambda m: self.part(m, "w"), 50)
        self.create_subscription(Header, C.T_PHASE, lambda m: self.part(m, "ph"), 50)
        self.create_subscription(C.DiagnosticArray, C.T_HEALTH, lambda m: self.part(m, "h"), 50)
        self.create_subscription(Image, C.T_DEPTH, self.on_image, 10)
        self.create_subscription(CameraInfo, C.T_DEPTH_INFO, self.on_info, 10)
        self.create_subscription(Image, C.T_DEPTH_BG, self.on_bg, LATCHED)
        self.p_score = self.create_publisher(Float32, C.T_SCORE, 50)
        self.p_alarm = self.create_publisher(Bool, C.T_ALARM, 50)
        self.get_logger().info(f"D1 monitor ready (frozen threshold {self.thr:.3f})")

    def on_info(self, m):
        self.K = C.intrinsics_from_info(m)

    def on_bg(self, m):
        self.bg = C.image_to_array(m).copy()

    def camera_pose(self):
        tr = self.tf_buf.lookup_transform(C.BASE, C.CAM_OPT, Time())
        q = tr.transform.rotation
        import mujoco
        R_opt = np.zeros(9)
        mujoco.mju_quat2Mat(R_opt, np.array([q.w, q.x, q.y, q.z]))
        t = tr.transform.translation
        return R_opt.reshape(3, 3) @ C.MJ_TO_OPT, np.array([t.x, t.y, t.z])

    def on_image(self, m):
        if self.K is None or self.bg is None:
            return
        R_bc, p_bc = self.camera_pose()
        est = estimate_tip(C.image_to_array(m), self.bg, self.K, R_bc, p_bc, self.depth_cfg, self.peg_cfg)
        self.pending_depth.append((C.ns_from_stamp(m.header.stamp), est.tip_base))

    def part(self, m, kind):
        st = m.stamp if kind == "ph" else m.header.stamp
        ns = C.ns_from_stamp(st)
        if ns <= self.last_ns:
            return
        r = self.rows.setdefault(ns, {})
        r[kind] = m
        if len(r) == 4:
            for k in sorted(k for k in self.rows if k <= ns):      # process completed rows in stamp order
                if len(self.rows[k]) == 4:
                    self.process(k, self.rows.pop(k))
                else:
                    self.rows.pop(k)                                 # incomplete older row: drop
            self.last_ns = ns

    def process(self, ns, r):
        q = np.array(r["cmd"].points[0].positions)
        tip, R = self.kin.fk(q)
        w = r["w"].wrench
        ft = np.array([w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z])
        ft_code = int(C.diag_values(r["h"], "ft_sensor").get("code", 0))
        d_code = int(C.diag_values(r["h"], "depth_camera").get("code", 0))
        depth = self.pending_depth.pop(0) if self.pending_depth else None
        score = self.d1.step(C.PHASES.index(r["ph"].frame_id), tip, R, ft, ft_code, d_code, depth, key=ns)
        self.p_score.publish(Float32(data=float(score)))
        self.p_alarm.publish(Bool(data=bool(score > self.thr)))


def main():
    rclpy.init()
    node = MonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
