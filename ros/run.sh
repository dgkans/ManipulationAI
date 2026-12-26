#!/usr/bin/env bash
# ros/run.sh CHECKPOINT PREFIX OUT.json BAG_DIR EPISODE...   (builds the message package on first use)
set -eo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH VIRTUAL_ENV
export PATH=/usr/bin:/bin ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
source /opt/ros/jazzy/setup.bash
[ -d ros/install ] || (cd ros && colcon build --packages-select manipai_msgs)
source ros/install/setup.bash
exec /usr/bin/python3 ros/adapter/run.py "$@"
