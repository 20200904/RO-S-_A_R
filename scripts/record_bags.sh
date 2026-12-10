#!/usr/bin/env bash
# Record mcap bags of live simulated Franka Panda (MuJoCo) episodes into data/bags/ (not committed).
# Usage: scripts/record_bags.sh [episode_id ...]   (default: N0_000 C2_000)
source /opt/ros/jazzy/setup.bash   # before `set -u`: the ROS setup script reads unset variables
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/bags
for eid in "${@:-N0_000 C2_000}"; do
  for e in $eid; do
    rm -rf "data/bags/$e"
    ros2 launch ros2/launch/demo.launch.py episode_id:="$e" bag:="data/bags/$e"
  done
done
