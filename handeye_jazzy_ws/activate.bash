# Source this file from any directory.
HANDEYE_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$HANDEYE_WS/../ros2_ws/install/local_setup.bash"
source "$HANDEYE_WS/.venv/bin/activate"
export PYTHONPATH="$HANDEYE_WS/.venv/lib/python3.12/site-packages:${PYTHONPATH:-}"
if [ -f "$HANDEYE_WS/install/local_setup.bash" ]; then
    source "$HANDEYE_WS/install/local_setup.bash"
fi
