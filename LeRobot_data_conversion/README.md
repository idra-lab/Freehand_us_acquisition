# Acquisition session → Open-H LeRobot v3

`session_to_lerobot.py` converts an acquisition into the standardized layout used
by `session_001_operator_004` and `session_001_operator_005`. It leaves acquisition
files untouched and never overwrites an existing export or its annotations.
No data is uploaded.

## Convert

Use the project's LeRobot 0.6.0 environment with ROS 2 / MCAP support:

Set `SESSION_DIR` to the acquisition session directory and `DATASET_ROOT` to its parent directory before using the examples below.

```bash
.venv-openh/bin/python LeRobot_data_conversion/session_to_lerobot.py \
  "$SESSION_DIR" \
  --task "Perform a freehand ultrasound sweep across the breast phantom"
```

The default destination is `<session-parent>/LeRobot_us_dataset/<session-name>`.
`--output` selects another new directory. `--inspect` reports source availability
and timing without creating an export. Session names can also be resolved from
the working directory or the project's sibling `output` directory.

The command now performs the full pipeline automatically:

1. Export synchronized observation bundles onto the LeRobot frame timeline.
2. Embed lossless uint16 camera depth in standard LeRobot image features, add
   calibration features, and rotate force vectors (and explicitly requested point clouds) into
   OptiTrack world coordinates.
3. Separate accelerometer/gyroscope, magnetometer and native IMU orientation.
4. Run the official Open-H `validate_formatting.py` validator.
5. Move the validated result to the requested destination.

`--validate` remains accepted for compatibility; final official validation is
always performed. Validation logs are outside the dataset in `<output-parent>/logs`.
On failure, the destination is not published and the temporary conversion
folder is retained for diagnosis. On success, intermediate provenance files
and duplicate intermediate data are removed with that temporary folder.

The batch command uses the same pipeline for new sessions:

```bash
.venv-openh/bin/python LeRobot_data_conversion/convert_all_sessions.py \
  --root "$DATASET_ROOT"
```

Existing complete exports are validated without reconversion. Use `--dry-run`
to inspect the selected commands. Legacy existing exports are not silently
migrated by the batch command.

The legacy maintenance scripts also require explicit data paths: `migrate_native_sessions.py --root "$DATASET_ROOT"` and `remove_precomputed_clouds.py --root "$DATASET_ROOT/LeRobot_us_dataset"`. The diagnostic `check_common_frames.py` requires `--session`, `--dataset`, `--original`, and `--output`. These scripts retain their existing session selection and processing behavior.

## Final layout

- `data/`: standard LeRobot Parquet data, including embedded ultrasound and depth.
- `videos/`: RGB streams and the ultrasound video copy for compatible viewers.
- `meta/`: `info.json`, `stats.json`, `tasks.parquet`, episode metadata,
  `README.md`, and `calibration/camera_intrinsics.json`.
- `POINTCLOUDS.md`: reconstruction instructions using depth and calibration.
- Optional `pointclouds/` (only with `--pointclouds auto|required`): XYZ-only NPZ clouds and `index.json`, associated only through
  LeRobot `episode_index`, `frame_index` and `timestamp`.

Feature definitions and coordinate conventions are recorded in `meta/info.json`.
The final export does not contain `frame_provenance.jsonl`,
`conversion_report.json`, acquisition archives, source indices or absolute source
paths. When normalizing an existing export, annotation files are preserved.
The dataset README is copied from `dataset_readme_template.md` without changes.

## Features and reference frames

- `observation.state`: measured probe rigid-body pose in OptiTrack world,
  `[x, y, z, qx, qy, qz, qw, gripper]`, metres, quaternion xyzw, gripper zero.
- `action`: absolute pose of the next exported row in the episode, a derived target rather than a recorded
  robot command. Episode-final transitions hold the state with `action_valid=0`.
- `observation.meta.force_torque` and `contact_force_torque`: forces and torques
  rotated into OptiTrack world axes. Existing compensation is not repeated;
  torque remains about the force sensor origin. `_sensor` features retain the
  corresponding sensor-axis vectors.
- `observation.images.<camera>_depth`: native uint16 depth PNGs embedded in Parquet,
  millimetres, with `is_depth_map=true`. RGB/depth images remain in their optical
  planes, related to world by the stored transforms.
- `observation.meta.us_depth_mm`: displayed ultrasound axial extent from recorded
  image height and pixel spacing. No frequency parameter is inferred.
- `observation.meta.imu_accel_gyro`: angular velocity (rad/s) and acceleration
  (g, including gravity) rotated into OptiTrack axes, measured at the IMU origin.
- `observation.meta.magnetometer`: magnetic field rotated into OptiTrack axes,
  measured at the separate magnetometer origin; Clarius documents Gauss units.
- `observation.meta.imu_orientation`: unchanged xyzw quaternion in the native
  Clarius magnetic/gravity reference; it is not labelled OptiTrack-aligned.
- `probe_from_*`, `world_from_*`, camera intrinsics/distortion and
  `imu_cad_from_clarius_rotation`: numeric calibration features. Homogeneous
  transforms use row-major storage, column vectors and metre translations.

Sensor locations come from the session's PAL_FINAL CAD snapshot. Cast vector
axes are mapped to CAD separately; the historical RB5 alignment is not used.
Acceleration is not transferred to another origin or gravity-compensated.
The official format validator does not certify physical calibration accuracy.

## Required calibration and timing

Standardized conversion requires the acquisition's `calibration/transforms.yaml`,
`probe_image_plane_calibration.json`, `phantom_alignment.yaml`, `imu_frames.json`
and ultrasound frame metadata. Camera exports also use factory calibration,
OptiTrack extrinsics and recorded TF. Missing confirmed calibration stops the
conversion rather than inventing a transform.

`timestamp` is the LeRobot timeline (`frame_index / fps`). Open-H capture clocks
are preserved as int64 Unix-epoch nanoseconds: `observation.meta.host_stamp_ns`
and the selected cameras' color/depth timestamp features. Original raw Clarius
clock values and intermediate export/association clocks are not distributed.

Export selects the nearest whole synchronized observation bundle; it does not
interpolate sensors independently of the image. Default FPS is the integer
floor of the measured median acquisition rate. `--fps`, `--tolerance-ms`, and
`--max-repeat-ms` control sampling; the default maximum absolute offset for
filling unmatched slots is 68 ms. Unfillable slots split the recording into
separate episodes. Repeated/gap-filled bundles retain their masks, and invalid
sensor values remain zero placeholders with validity flags.

`--quality recorded` is the default; `--quality clean` uses the existing clean
manifest. `--cameras off`, `--camera d415` / `--camera d435`,
`--camera-invalid mask|error|drop`, and `--pointclouds auto|required|off` (default: `off`) remain
available. `--image-plane-calibration` and `--calibration-file` are legacy
archive-only options for the intermediate export; applied transforms come from
the required session calibration files, and these archives are not distributed.

## Tests

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HOME=/tmp/openh-converter-tests \
  .venv-openh/bin/python -m unittest discover -s LeRobot_data_conversion -p 'test_converter.py'
```

Tests cover the public command end to end with synthetic MCAP, depth and TF,
source-value preservation, world-coordinate clouds, split IMU features,
multi-episode metadata, mandatory official validation, and refusal to publish
on validation failure or overwrite existing annotations.
