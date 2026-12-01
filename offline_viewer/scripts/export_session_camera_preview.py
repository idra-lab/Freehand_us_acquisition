#!/usr/bin/env python3
"""Compatibility entry point; preview export is also installed with realsense_dual_camera."""
from pathlib import Path
import runpy
import sys
root = Path(__file__).resolve().parents[2]
scripts = root / "ros2_ws/src/realsense_dual_camera/scripts"
sys.path.insert(0, str(scripts))
if len(sys.argv)>1 and not sys.argv[1].startswith("-") and "--output" not in sys.argv:
    session = Path(sys.argv[1]).resolve()
    sys.argv.extend(["--output", str(root / "offline_viewer/cache" / session.name / "camera_preview")])
runpy.run_path(str(scripts / "export_session_camera_preview.py"), run_name="__main__")
