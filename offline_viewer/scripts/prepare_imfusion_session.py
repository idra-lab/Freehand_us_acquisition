#!/usr/bin/env python3
"""Prepare a recorded dataset-acquisition session for ImFusion.

The portable export (PNG + CSV + JSON) is always produced.  When the ImFusion
Python SDK is available, --write-imf additionally writes an Ultrasound Sweep
container that can be opened directly in ImFusion Suite.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import zlib


def matmul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def quat_pose_mm(x, y, z, qx, qy, qz, qw):
    n = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    return [
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw), 1000*x],
        [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw), 1000*y],
        [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy), 1000*z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def euler_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr, 0.0],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr, 0.0],
        [-sp, cp*sr, cp*cr, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def parse_vec(text):
    return [float(v.strip()) for v in text.strip().strip("[]").split(",")]


def load_image_plane_config(path):
    values = {}
    section = None
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line:
            continue
        if not line.startswith(" ") and line.endswith(":"):
            section = line[:-1]
            continue
        if section == "probe_image_plane" and ":" in line:
            key, value = line.strip().split(":", 1)
            values[key] = value.strip()
    reference_frame = values.get("reference_frame", "probe_tip").strip('"\'')
    if reference_frame not in ("rigid_body", "probe_tip"):
        raise ValueError(f"Unsupported image-plane reference frame: {reference_frame}")
    return {
        "reference_frame": reference_frame,
        "reference_image_center_from_probe_origin_m": (
            parse_vec(values["reference_image_center_from_probe_origin_m"])
            if "reference_image_center_from_probe_origin_m" in values else None),
        "translation_m": parse_vec(values.get("translation_m", "[0,0,0]")),
        "rpy_rad": parse_vec(values.get("rpy_rad", "[0,0,0]")),
        "flip_lr": values.get("flip_lr", "false").lower() == "true",
        "flip_ud": values.get("flip_ud", "false").lower() == "true",
        "swap_axes": values.get("swap_axes", "false").lower() == "true",
    }


def calibration_matrix(config, frame=None):
    # Image coordinates are centred, in mm, as in offline_viewer.
    sx = -1.0 if config["flip_lr"] else 1.0
    sy = -1.0 if config["flip_ud"] else 1.0
    axes = [[sx, 0, 0, 0], [0, sy, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    if config["swap_axes"]:
        axes = [[0, sy, 0, 0], [sx, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    out = matmul(euler_matrix(config["rpy_rad"]), axes)
    for i, value in enumerate(config["translation_m"]):
        out[i][3] = 1000.0 * value
    reference_center = config.get("reference_image_center_from_probe_origin_m")
    if reference_center is not None and frame is not None:
        centre = image_center_from_probe_origin_mm(frame)
        delta = [centre[i] - 1000*reference_center[i] for i in range(3)]
        for i in range(3):
            out[i][3] += sum(out[i][j]*delta[j] for j in range(3))
    return out


def image_center_from_probe_origin_mm(frame):
    width, height, spacing = int(frame["width"]), int(frame["height"]), float(frame["pixel_spacing_mm"])
    if width <= 0 or height <= 0 or not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Invalid image geometry for calibration transfer")
    if frame.get("origin_x_microns", "") != "" and frame.get("origin_y_microns", "") != "":
        x, y = float(frame["origin_x_microns"])/1000, float(frame["origin_y_microns"])/1000
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Invalid image origin")
        return [x+(width-1)*spacing/2, y+(height-1)*spacing/2, 0]
    return [0, height*spacing/2, 0]  # Legacy, top-centred linear geometry.


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)


def rgba_to_png(source, destination, width, height, greyscale):
    raw = source.read_bytes()
    expected = width * height * 4
    if len(raw) != expected:
        raise ValueError(f"{source}: expected {expected} RGBA bytes, found {len(raw)}")
    if greyscale:
        pixels = bytearray(width * height)
        for i in range(width * height):
            # B-mode is normally grey; this also handles coloured overlays.
            pixels[i] = (77*raw[4*i] + 150*raw[4*i+1] + 29*raw[4*i+2]) >> 8
        color_type, stride = 0, width
    else:
        pixels = bytearray(width * height * 3)
        for i in range(width * height):
            pixels[3*i:3*i+3] = raw[4*i:4*i+3]
        color_type, stride = 2, width * 3
    scanlines = b"".join(b"\x00" + pixels[y*stride:(y+1)*stride] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    destination.write_bytes(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", zlib.compress(scanlines, 6)) + png_chunk(b"IEND", b""))


def flatten_matrix(matrix):
    return [matrix[r][c] for r in range(4) for c in range(4)]


@contextmanager
def filter_native_stderr(enabled=True):
    """Hide one noisy ImFusion legacy-interface message from native stderr."""
    if not enabled:
        yield
        return
    ignored = "mainInstrumentId function is not supported by the old interface!"
    saved_stderr = os.dup(2)
    try:
        with tempfile.TemporaryFile(mode="w+b") as captured:
            os.dup2(captured.fileno(), 2)
            try:
                yield
            finally:
                # Flush both Python and C stdio before restoring the descriptor.
                sys.stderr.flush()
                try:
                    import ctypes
                    ctypes.CDLL(None).fflush(None)
                except Exception:
                    pass
                os.dup2(saved_stderr, 2)
                captured.seek(0)
                for line in captured.read().decode(errors="replace").splitlines(keepends=True):
                    if ignored not in line:
                        os.write(2, line.encode())
    finally:
        os.close(saved_stderr)


def write_imf(export_dir, records, calibration, quiet_legacy_log=True, tracking_name="probe_tip"):
    try:
        import imfusion
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("ImFusion Python SDK not found; run this option in the ImFusion Python environment") from exc

    with filter_native_stderr(quiet_legacy_log):
        calibration = records[0]["calibration_matrix"]
        if any(not np.allclose(r["calibration_matrix"], calibration, atol=1e-8, rtol=0)
               or not math.isclose(r["spacing_mm"], records[0]["spacing_mm"], abs_tol=1e-8, rel_tol=0)
               or (r["width"],r["height"]) != (records[0]["width"],records[0]["height"])
               for r in records):
            raise ValueError("Native IMF export requires constant image geometry; split depth changes into separate sweeps. Portable CSV preserves per-frame geometry.")
        images = imfusion.SharedImageSet.from_images([str(r["png_path"]) for r in records])
        tracked = imfusion.TrackedSharedImageSet()
        for image in images:
            image.spacing = np.asarray([records[0]["spacing_mm"], records[0]["spacing_mm"], 1.0])
            tracked.add(image)
        tracking = imfusion.TrackingSequence(tracking_name)
        tracking.calibration = np.asarray(calibration, dtype=np.float64)
        for i, record in enumerate(records):
            tracked.set_timestamp(record["timestamp_s"], i)
            tracking.add(np.asarray(record["tracking_matrix"], dtype=np.float64), record["timestamp_s"], 1.0)
        tracked.add_tracking(tracking)
        tracked.use_timestamps = True
        tracked.name = "Clarius tracked ultrasound sweep"
        output = export_dir / "ultrasound_sweep.imf"
        imfusion.save(tracked, output)
    return output


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--config", type=Path, default=root / "config" / "phantom_alignment.yaml")
    parser.add_argument("--output-name", default="imfusion_export")
    parser.add_argument("--rgb", action="store_true", help="keep RGB instead of exporting compact greyscale PNGs")
    parser.add_argument("--write-imf", action="store_true", help="also create ultrasound_sweep.imf (requires ImFusion Python SDK)")
    parser.add_argument("--verbose-imfusion", action="store_true",
                        help="show also the noisy ImFusion legacy-interface message")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    session = args.session.resolve()
    frame_csv = session / "clarius/processed/frame_metadata.csv"
    mocap_csv = session / "mocap/rigid_bodies_by_frame.csv"
    for required in (session / "session.json", frame_csv, mocap_csv, args.config):
        if not required.is_file():
            parser.error(f"required file not found: {required}")

    export_dir = session / args.output_name
    if export_dir.exists():
        if not args.overwrite:
            parser.error(f"output already exists: {export_dir} (use --overwrite)")
        shutil.rmtree(export_dir)
    images_dir = export_dir / "images"
    images_dir.mkdir(parents=True)

    with frame_csv.open(newline="") as stream:
        frames = {int(r["frame_index"]): r for r in csv.DictReader(stream)}
    poses_by_role = {"probe": {}, "probe_tip": {}, "phantom": {}}
    with mocap_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["role"] in poses_by_role and row["pose_valid"] == "1":
                poses_by_role[row["role"]][int(row["frame_index"])] = row
    config = load_image_plane_config(args.config)
    tracking_role = "probe" if config["reference_frame"] == "rigid_body" else "probe_tip"
    tracking_name = "probe_rigid_body" if tracking_role == "probe" else "probe_tip"
    tracking_file = f"tracking_{tracking_name}_to_world.csv"
    poses = poses_by_role[tracking_role]
    calibration = calibration_matrix(config)
    records = []
    for index in sorted(set(frames) & set(poses)):
        if args.max_frames and len(records) >= args.max_frames:
            break
        frame, pose = frames[index], poses[index]
        frame_calibration = calibration_matrix(config, frame)
        width, height = int(frame["width"]), int(frame["height"])
        source = session / frame["path"]
        png_path = images_dir / f"frame_{index:08d}.png"
        rgba_to_png(source, png_path, width, height, not args.rgb)
        tracking = quat_pose_mm(*(float(pose[k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw")))
        timestamp_ns = int(frame["ros_stamp_sec"]) * 1_000_000_000 + int(frame["ros_stamp_nanosec"])
        records.append({
            "frame_index": index, "timestamp_ns": timestamp_ns,
            "timestamp_s": timestamp_ns * 1e-9, "width": width, "height": height,
            "spacing_mm": float(frame["pixel_spacing_mm"]), "png_path": png_path,
            "tracking_matrix": tracking, "calibration_matrix": frame_calibration,
            "image_to_world_matrix": matmul(tracking, frame_calibration),
        })
    if not records:
        raise RuntimeError(f"no frame has both an image and a valid {tracking_role} pose")

    matrix_names = [f"m{r}{c}" for r in range(4) for c in range(4)]
    for filename, key in ((tracking_file, "tracking_matrix"),
                          ("image_to_world.csv", "image_to_world_matrix"),
                          ("image_to_rigid_body.csv" if tracking_role == "probe" else "image_to_probe_tip.csv", "calibration_matrix")):
        with (export_dir / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame_index", "timestamp_s", "image_path", "pixel_spacing_mm", *matrix_names])
            for record in records:
                writer.writerow([record["frame_index"], f'{record["timestamp_s"]:.9f}',
                                 record["png_path"].relative_to(export_dir), record["spacing_mm"],
                                 *flatten_matrix(record[key])])

    phantom_file = export_dir / "tracking_phantom_to_world.csv"
    with phantom_file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "timestamp_s", *matrix_names])
        for record in records:
            pose = poses_by_role["phantom"].get(record["frame_index"])
            if pose is None:
                continue
            matrix = quat_pose_mm(*(float(pose[k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw")))
            writer.writerow([record["frame_index"], f'{record["timestamp_s"]:.9f}', *flatten_matrix(matrix)])

    manifest = {
        "format": "dataset_acquisition_imfusion_export_v1",
        "source_session": str(session), "frame_count": len(records),
        "images": "images/*.png", "units": {"matrices": "millimetres", "timestamps": "seconds"},
        "tracking": tracking_file, "phantom_tracking": "tracking_phantom_to_world.csv",
        "final_image_poses": "image_to_world.csv",
        "matrix_convention": "column vectors; p_world = M * p_image; row-major CSV fields",
        "reference_calibration_image_to_" + tracking_name: calibration,
        "per_frame_calibration": "image_to_rigid_body.csv" if tracking_role == "probe" else "image_to_probe_tip.csv",
        "sound_speed_policy": "Use saved Clarius spacing and origin; no extra sound-speed ratio",
        "tracking_reference_frame": config["reference_frame"],
        "calibration_source": str(args.config), "probe_image_plane": config,
        "warning": "Spatial calibration only; recovered temporal offset is not applied. Physical validation remains required.",
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (export_dir / "README.txt").write_text(
        "ImFusion export\n\nimages/ contains the ordered B-mode PNG sequence.\n"
        "image_to_world.csv contains one final image-to-world 4x4 matrix per PNG.\n"
        f"{tracking_file} contains the synchronized tracker poses.\n"
        "tracking_phantom_to_world.csv contains the synchronized phantom reference poses.\n"
        "All translations and pixel spacing are in millimetres.\n\n"
        "For a directly openable tracked Ultrasound Sweep, run this converter with\n"
        "--write-imf inside the Python environment shipped/configured with ImFusion.\n"
    )

    imf_path = write_imf(export_dir, records, calibration,
                         quiet_legacy_log=not args.verbose_imfusion,
                         tracking_name=tracking_name) if args.write_imf else None
    print(f"Prepared {len(records)} synchronized frames in {export_dir}")
    print(f"Direct ImFusion file: {imf_path}" if imf_path else "Portable export ready; use --write-imf with the ImFusion Python SDK for .imf output")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
