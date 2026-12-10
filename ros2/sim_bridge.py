"""ROS 2 bridge: runs the *live* simulated Franka Panda (MuJoCo) episode through the shared
EpisodeStepper (same seed and fault configuration as the chosen dataset episode_id), renders
depth and generates the sensor streams in real time, and publishes them as ROS 2 topics.

  .venv/bin/python ros2/sim_bridge.py --ros-args -p episode_id:=C2_000
"""
from __future__ import annotations

import json
import time

import numpy as np

import common as C  # noqa: E402  (also puts the repo root on sys.path)

import rclpy  # noqa: E402
from geometry_msgs.msg import TransformStamped, WrenchStamped  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, JointState  # noqa: E402
from std_msgs.msg import Header  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

from sim.episode import EpisodeStepper, run_episode  # noqa: E402
from sim.scene import build_scene, load_config  # noqa: E402
from sim.sensors.depth import DepthCamera  # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class SimBridge(Node):
    def __init__(self):
        super().__init__("sim_bridge")
        self.declare_parameter("episode_id", "N0_000")
        self.declare_parameter("wait_subscribers", 1)       # subscribers on /joint_command before starting
        self.declare_parameter("wait_gt_subscribers", 0)    # subscribers on /ground_truth/label (latency recorder)
        self.declare_parameter("linger_s", 1.5)
        self.eid = self.get_parameter("episode_id").value
        man = json.loads((C.ROOT / "data" / "manifest.json").read_text())
        meta = next(e for e in man["episodes"] if e["id"] == self.eid)
        self.calib = man["calibration"]
        sc = build_scene()
        self.cam = DepthCamera(sc.model, sc.sensor_cfg["depth"])
        fcfg = load_config("faults.yaml")
        rec = None
        if meta["fault_type"] == "C2":     # strongest-case replay source: the same episode without the fault
            rec = run_episode(sc, self.calib, man["seed"], meta["index"], None)["streams"]
        self.st = EpisodeStepper(sc, self.calib, man["seed"], meta["index"], self.cam, meta["fault_type"], fcfg, rec)
        self.delay = sc.sensor_cfg["depth"]["delay"]
        self.tip_z = float(sc.tip_offset[2])

        self.p_cmd = self.create_publisher(JointTrajectory, C.T_JOINT_CMD, 50)
        self.p_js = self.create_publisher(JointState, C.T_JOINT_STATES, 50)
        self.p_w = self.create_publisher(WrenchStamped, C.T_WRENCH, 50)
        self.p_img = self.create_publisher(Image, C.T_DEPTH, 10)
        self.p_info = self.create_publisher(CameraInfo, C.T_DEPTH_INFO, 10)
        self.p_bg = self.create_publisher(Image, C.T_DEPTH_BG, LATCHED)
        self.p_h = self.create_publisher(C.DiagnosticArray, C.T_HEALTH, 50)
        self.p_ph = self.create_publisher(Header, C.T_PHASE, 50)
        self.p_gt = self.create_publisher(C.DiagnosticArray, C.T_GT, 50)
        self.tf = StaticTransformBroadcaster(self)
        self.meta = meta

    # ------------------------------------------------------------------ static data
    def publish_static(self, now):
        R_bc = np.array(self.calib["camera"]["R_base_cam"])
        p_bc = np.array(self.calib["camera"]["p_base_cam"])
        R_opt = R_bc @ C.MJ_TO_OPT
        q = np.zeros(4)
        import mujoco
        mujoco.mju_mat2Quat(q, R_opt.ravel())
        tfs = []
        for parent, child, p, quat in [(C.BASE, C.CAM_OPT, p_bc, q), (C.FLANGE, C.FT, np.zeros(3), [1, 0, 0, 0]),
                                       (C.FT, C.TIP, np.array([0, 0, self.tip_z]), [1, 0, 0, 0])]:
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = now, parent, child
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, p)
            t.transform.rotation.w, t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z = map(float, quat)
            tfs.append(t)
        self.tf.sendTransform(tfs)
        self.p_bg.publish(C.image_32fc1(self.st.rig.background, now, C.CAM_OPT))

    def wait_for_graph(self, timeout_s=30.0):
        n_cmd = self.get_parameter("wait_subscribers").value
        n_gt = self.get_parameter("wait_gt_subscribers").value
        t0 = time.time()
        while (self.count_subscribers(C.T_JOINT_CMD) < n_cmd or self.count_subscribers(C.T_GT) < n_gt) \
                and time.time() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
        time.sleep(0.5)                      # let the monitor receive tf_static and the background

    # ------------------------------------------------------------------ run
    def run(self):
        now = self.get_clock().now().to_msg()
        self.publish_static(now)
        self.wait_for_graph()
        t0_ns = self.get_clock().now().nanoseconds
        wall0 = time.monotonic()
        queue = []                            # depth frames waiting for their arrival time
        depth_code = 0
        self.get_logger().info(f"episode {self.eid} ({self.meta['fault_type']}) started, {self.st.n} rows")
        while not self.st.done:
            row, depth = self.st.step()
            t = row["t"]
            lag = wall0 + t - time.monotonic()
            if lag > 0:
                time.sleep(lag)              # real-time pacing (runs late if rendering is slower)
            st = C.stamp_from_ns(t0_ns + int(round(t * 1e9)))
            if depth is not None:
                queue.append(depth)
            while queue and queue[0]["t_arrival"] <= t + 1e-9:
                dpt = queue.pop(0)
                cst = C.stamp_from_ns(t0_ns + int(round(dpt["t_capture"] * 1e9)))
                self.p_info.publish(C.camera_info(self.cam.K, cst, C.CAM_OPT))
                self.p_img.publish(C.image_32fc1(dpt["frame_f32"], cst, C.CAM_OPT))
                depth_code = int(dpt["health"])
            self.publish_row(row, st, depth_code, t0_ns)
        while queue:                         # frames captured near the end arrive after the last row
            dpt = queue.pop(0)
            lag = wall0 + dpt["t_arrival"] - time.monotonic()
            if lag > 0:
                time.sleep(lag)
            cst = C.stamp_from_ns(t0_ns + int(round(dpt["t_capture"] * 1e9)))
            self.p_info.publish(C.camera_info(self.cam.K, cst, C.CAM_OPT))
            self.p_img.publish(C.image_32fc1(dpt["frame_f32"], cst, C.CAM_OPT))
        end = self.st.k == self.st.n
        self.p_gt.publish(C.diag(C.stamp_from_ns(t0_ns + int(round(self.st.rig.t * 1e9))),
                                 [("ground_truth", 0, "end", {"end": int(end), "episode_id": self.eid,
                                                              "t0_ns": t0_ns})]))
        self.st.close()
        self.get_logger().info(f"episode {self.eid} finished")
        time.sleep(self.get_parameter("linger_s").value)

    def publish_row(self, row, st, depth_code, t0_ns):
        ph = Header(stamp=st, frame_id=C.PHASES[row["phase"]])
        self.p_ph.publish(ph)
        self.p_h.publish(C.diag(st, [("ft_sensor", 0 if row["ft_health"] == 0 else 2, "", {"code": int(row["ft_health"])}),
                                     ("depth_camera", 0 if depth_code == 0 else 2, "", {"code": depth_code})]))
        w = WrenchStamped()
        w.header.stamp, w.header.frame_id = st, C.FT
        f = row["ft_raw"]
        w.wrench.force.x, w.wrench.force.y, w.wrench.force.z = map(float, f[:3])
        w.wrench.torque.x, w.wrench.torque.y, w.wrench.torque.z = map(float, f[3:])
        self.p_w.publish(w)
        js = JointState()
        js.header.stamp, js.name = st, C.JOINTS
        js.position, js.velocity = row["q_reported"].tolist(), row["qd_reported"].tolist()
        self.p_js.publish(js)
        self.p_gt.publish(C.diag(st, [("ground_truth", 0, "", {"label": row["label"],
                                                               "sensor_fault_label": row["sensor_fault_label"],
                                                               "fault_type": self.meta["fault_type"],
                                                               "episode_id": self.eid, "t0_ns": t0_ns, "end": 0})]))
        jt = JointTrajectory()
        jt.header.stamp, jt.joint_names = st, C.JOINTS
        jt.points = [JointTrajectoryPoint(positions=row["q_intended"].tolist())]
        self.p_cmd.publish(jt)                 # published last: completes the row for the monitor


def main():
    rclpy.init()
    node = SimBridge()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
