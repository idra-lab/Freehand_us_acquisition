# Mocap sample logger

Default setup: phantom streaming ID **1**, PAL_FINAL probe streaming ID **2**.
Base and camera rigid bodies are optional and disabled (`""`) by default.
Only enabled bodies appear in the CSV schema; every enabled body must be present.

```bash
ros2 run mocap_sample_logger mocap_sample_logger --ros-args \
  -p capture_samples:=100 -p csv_path:=optitrack_pal_final_samples.csv
```

Keep the assembly still with all six probe and four phantom markers visible. The logger records
100 distinct complete probe + phantom observations and exits. It overwrites the destination
by default. Use `capture_samples:=0` for manual ENTER capture and `append_csv:=true`
only with a matching existing header. Duplicate timestamps are not saved twice.

The active driver configuration publishes IDs `[1, 2, 10, 11, 12]`. To use other camera/base bodies,
configure the driver's `rigid_body_ids` and the corresponding logger parameters.

Camera associations are persisted in `calibration/cameras/optitrack_camera_mapping.json` in the
workspace (override with `camera_mapping_path`). To swap camera streaming IDs,
pass both parameters:

```bash
ros2 run mocap_sample_logger mocap_sample_logger --ros-args \
  -p d435_rigid_body_name:=11 -p d415_rigid_body_name:=10
```

This records an association; it does not change Motive IDs. Empty camera parameters
leave the saved association unchanged. Calibration belongs to the physical camera
serial and mount; a changed Motive rigid-body origin/orientation requires recalibration.
