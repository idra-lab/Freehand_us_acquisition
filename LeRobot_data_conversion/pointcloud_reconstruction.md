# Generate point clouds from the LeRobot dataset

Precomputed point clouds are omitted to reduce download size. The bundled
`generate_pointclouds.py` reconstructs XYZ directly from the native depth PNGs
embedded in LeRobot Parquet rows, using the intrinsics and poses in the same row.
Geometry is computed for each full frame by the official RealSense SDK through
`pyrealsense2`. No ROS, rosbag, or connected camera is required.

## Libraries

- numpy
- pillow
- pyarrow
- pyrealsense2 (tested with 2.59.2.11152)

```bash
python -m pip install numpy pillow pyarrow pyrealsense2
```

## Generate

Run from this session's dataset folder (the folder containing `meta/info.json`,
`data/`, and this guide):

```bash
# All frames of episode 0, in the D415 depth optical frame:
python generate_pointclouds.py . --camera d415 --episode 0 --output clouds/d415

# Generate an episode using 4 CPU workers:
python generate_pointclouds.py . --camera d415 --episode 0 --workers 4 --output clouds/d415_parallel

# A single frame (replace 100 with a valid frame in your episode):
python generate_pointclouds.py . --camera d435 --episode 0 --frame 100 --output clouds/example

# D435 clouds in OptiTrack world coordinates, as binary PLY:
python generate_pointclouds.py . --camera d435 --episode 0 --reference world --format ply --output clouds/world
```

Omit `--episode` to process the whole session.
`--workers` defaults to `1`; use `--workers 4` for parallel CPU processing and
saving. Each worker reuses its own RealSense processor.

NPZ files contain `xyz` (N × 3, float32), `units`, `reference_frame`, `camera`,
`episode_index`, `frame_index`, `timestamp`, and `depth_stamp_ns`.
PLY stores XYZ and comments identifying units and reference frame. Outputs are
in metres and contain no RGB colors.

## Geometry and validity

- Native depth values are millimetres; zero depth pixels are excluded.
- `observation.meta.<camera>_depth_intrinsics` supplies the row-major 3 × 3 matrix.
- Camera coordinates are depth optical: X right, Y down, Z forward.
- `--reference world` applies the saved depth-camera pose. Invalid depth frames
  are skipped; world output also skips frames with invalid poses.
- By default, only points projecting inside the RGB image are retained, matching
  the original ROS 2 export. Use `--keep-untextured` to retain all valid depth points.
- The script targets this dataset's zero-distortion calibration and rejects
  nonzero distortion coefficients.
