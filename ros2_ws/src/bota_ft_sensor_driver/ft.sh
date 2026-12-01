#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

RATE=1000
LAUNCH_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --100) RATE=100 ;;
    --1000) RATE=1000 ;;
    -h|--help)
      echo "Usage: sudo -E bash $0 [--100|--1000] [ROS launch arguments]"
      echo "Default: 1000 Hz. Both profiles enable FIR and disable CHOP/FAST."
      exit 0
      ;;
    *) LAUNCH_ARGS+=("$arg") ;;
  esac
done

if [ "$RATE" = 100 ]; then
  TIME_STEP=0.01
  SINC_SIZE=512
else
  TIME_STEP=0.001
  SINC_SIZE=51
fi

if [ ! -f /opt/ros/jazzy/setup.bash ]; then
  echo "Could not find /opt/ros/jazzy/setup.bash." >&2
  exit 1
fi

source /opt/ros/jazzy/setup.bash
source "$WS_DIR/install/local_setup.bash"

echo "Bota profile: $RATE Hz, SINC=$SINC_SIZE, FIR enabled, CHOP/FAST disabled"
exec ros2 launch rokubimini_ethercat rokubimini_ethercat.launch.py \
  "${LAUNCH_ARGS[@]}" \
  time_step:="$TIME_STEP" sinc_filter_size:="$SINC_SIZE" \
  fir_disable:=false chop_enable:=false fast_enable:=false
