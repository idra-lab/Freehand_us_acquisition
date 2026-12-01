#!/usr/bin/env bash
set -eo pipefail

HANDLE_CASE="${1:-case_1}"
if [[ "$HANDLE_CASE" != "case_1" && "$HANDLE_CASE" != "case_2" ]]; then
  echo "Usage: $0 [case_1|case_2]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

source /opt/ros/jazzy/setup.bash
if [[ -f "$WORKSPACE_DIR/install/local_setup.bash" ]]; then
  source "$WORKSPACE_DIR/install/local_setup.bash"
fi
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/clarius_ros_logs}"
mkdir -p "$ROS_LOG_DIR"
set -u
exec ros2 launch clarius_ros2 view_standalone_chain.launch.py \
  handle_case:="$HANDLE_CASE"
