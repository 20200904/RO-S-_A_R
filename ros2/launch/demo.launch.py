"""Headless demo: live simulated Franka Panda (MuJoCo) bridge + D1 monitor (+ optional latency
recorder and mcap bag). Shuts down when the bridge finishes the episode.

  ros2 launch ros2/launch/demo.launch.py episode_id:=C2_000 [latency_out:=/path.json] [bag:=data/bags/C2_000]
"""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PythonExpression

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "bin" / "python")
TOPICS = ["/joint_command", "/joint_states", "/ft_sensor/wrench", "/camera/depth/image_raw",
          "/camera/depth/camera_info", "/camera/depth/background", "/tf_static", "/monitor/sensor_health",
          "/planner/phase", "/ground_truth/label", "/monitor/score", "/monitor/alarm"]


def generate_launch_description():
    eid, lat, bag = LaunchConfiguration("episode_id"), LaunchConfiguration("latency_out"), LaunchConfiguration("bag")
    has_lat = PythonExpression(["'", lat, "' != ''"])
    has_bag = PythonExpression(["'", bag, "' != ''"])
    bridge = ExecuteProcess(cmd=[PY, str(ROOT / "ros2" / "sim_bridge.py"), "--ros-args", "-p", ["episode_id:=", eid],
                                 "-p", ["wait_gt_subscribers:=", PythonExpression(["1 if ", has_lat, " else 0"])]],
                            output="screen", name="sim_bridge")
    return LaunchDescription([
        DeclareLaunchArgument("episode_id", default_value="N0_000"),
        DeclareLaunchArgument("latency_out", default_value=""),
        DeclareLaunchArgument("bag", default_value=""),
        ExecuteProcess(cmd=[PY, str(ROOT / "ros2" / "monitor_node.py")], output="screen", name="monitor"),
        ExecuteProcess(cmd=[PY, str(ROOT / "ros2" / "latency_recorder.py"), "--ros-args", "-p", ["out:=", lat]],
                       output="screen", name="latency_recorder", condition=IfCondition(has_lat)),
        ExecuteProcess(cmd=["ros2", "bag", "record", "-s", "mcap", "-o", bag] + TOPICS,
                       output="screen", name="bag_record", condition=IfCondition(has_bag)),
        bridge,
        RegisterEventHandler(OnProcessExit(target_action=bridge, on_exit=[EmitEvent(event=Shutdown(reason="episode done"))])),
    ])
