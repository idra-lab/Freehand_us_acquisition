#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# The native UVC backend intermittently times out on this host. RSUSB passed
# simultaneous D415/D435 RGB+depth capture at 1280x720, 30 FPS.
SDK_BUILD="$ROOT/third_party/librealsense-2.59.2/build-rsusb"
VIEWER="$SDK_BUILD/Release/realsense-viewer"
if [[ ! -x "$VIEWER" ]]; then
    echo "RealSense Viewer 2.59.2 is not built: $VIEWER" >&2
    exit 1
fi
export LD_LIBRARY_PATH="$SDK_BUILD/Release${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$VIEWER" "$@"
