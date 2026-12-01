#!/usr/bin/env python3
"""Generate official-geometry losslessly compressed XYZ-only clouds for a recorded session."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import os
import time
import zipfile
from tqdm import tqdm
import csv
import ctypes
import json
from pathlib import Path
import sys

from ament_index_python.packages import get_package_prefix
import numpy as np
from rclpy.serialization import deserialize_message
import rosbag2_py
from rosidl_runtime_py.utilities import get_message
import yaml


CAMERAS = ("d415", "d435")
DEPTH_SCALE_M = 0.001


class RsIntrinsics(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("ppx", ctypes.c_float),
        ("ppy", ctypes.c_float),
        ("fx", ctypes.c_float),
        ("fy", ctypes.c_float),
        ("model", ctypes.c_int),
        ("coeffs", ctypes.c_float * 5),
    ]


class RsExtrinsics(ctypes.Structure):
    _fields_ = [
        ("rotation", ctypes.c_float * 9),
        ("translation", ctypes.c_float * 3),
    ]


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Recorded session folder")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="Concurrent cloud/compression workers (default: up to 4)")
    parser.add_argument("--compression-level", type=int, choices=range(10), default=1,
                        help="Lossless NPZ compression: 0 fastest/largest, 1 fast (default), 6 old default")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Geometry backend: auto uses CUDA for pinhole calibration when available, otherwise CPU")
    parser.add_argument("--format", choices=("npz", "ply"), default="npz", help="Lossless compressed NPZ (default) or binary PLY for external tools")
    parser.add_argument(
        "--camera", action="append", choices=CAMERAS, dest="cameras",
        help="Camera to export; repeat for both. Defaults to both cameras.",
    )
    parser.add_argument(
        "--include-invalid-associations", action="store_true",
        help="Also export pairs outside the configured temporal tolerance.",
    )
    parser.add_argument(
        "--include-tare", action="store_true",
        help="Also export frames marked as tare/non-dataset by Clarius.",
    )
    parser.add_argument(
        "--keep-untextured", action="store_true",
        help="Keep valid depth points outside the RGB field; clouds store XYZ only.",
    )
    parser.add_argument(
        "--max-depth-m", type=float, default=0.0,
        help="Discard points beyond this range; zero disables the limit.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite point clouds from an earlier conversion.",
    )
    parser.add_argument("--all-depth-frames", action="store_true",
                        help="Export every recorded depth frame, paired to its nearest RGB frame; preserve all US associations and timing flags.")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.workers > 32:
        parser.error("--workers must be between 1 and 32")
    return args


def load_geometry_library(backend="cpu"):
    prefix = Path(get_package_prefix("realsense_dual_camera"))
    library_path = prefix / "lib" / ("librealsense_pointcloud_geometry_cuda.so"
                                     if backend == "cuda" else "librealsense_pointcloud_geometry.so")
    if not library_path.is_file():
        raise FileNotFoundError(
            f"Missing {library_path}; rebuild realsense_dual_camera first"
        )
    library = ctypes.CDLL(str(library_path))
    if backend == "cuda" and not library.realsense_cuda_available():
        raise RuntimeError("CUDA library found but no accessible CUDA device")
    function = library.realsense_deproject_and_project
    function.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.uint16, ndim=2, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(RsIntrinsics),
        ctypes.POINTER(RsExtrinsics),
        ctypes.POINTER(RsIntrinsics),
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS"),
    ]
    function.restype = ctypes.c_int
    version_function = library.realsense_geometry_api_version
    version_function.argtypes = []
    version_function.restype = ctypes.c_char_p
    version = version_function().decode("ascii")
    return function, library_path, version


def select_geometry_backend(args, calibrations):
    if args.backend == "cpu":
        return (*load_geometry_library(), "cpu")
    compatible = all(cal[key].model == 0 for cal in calibrations.values()
                     for key in ("depth", "color"))
    reason = "saved calibration requires distortion handling supported by the CPU backend"
    if compatible:
        try:
            return (*load_geometry_library("cuda"), "cuda")
        except (OSError, RuntimeError) as error:
            reason = str(error)
    if args.backend == "cuda":
        raise RuntimeError("CUDA requested but unavailable: " + reason)
    print("CUDA unavailable; using CPU: " + reason, flush=True)
    return (*load_geometry_library(), "cpu")


def _matrix_for_image(calibration, rectified):
    if rectified:
        projection = calibration.get("P", [])
        if len(projection) == 12 and projection[0] and projection[5]:
            return (
                float(projection[0]), float(projection[5]),
                float(projection[2]), float(projection[6]),
            )
    matrix = calibration.get("K", [])
    if len(matrix) != 9 or not matrix[0] or not matrix[4]:
        raise ValueError("Camera calibration has no usable K/P matrix")
    return float(matrix[0]), float(matrix[4]), float(matrix[2]), float(matrix[5])


def make_intrinsics(calibration, rectified):
    fx, fy, ppx, ppy = _matrix_for_image(calibration, rectified)
    distortion = [float(value) for value in calibration.get("D", [])[:5]]
    distortion.extend([0.0] * (5 - len(distortion)))
    model_name = calibration.get("distortion_model", "")
    if rectified or not any(abs(value) > 1e-12 for value in distortion):
        model = 0  # RS2_DISTORTION_NONE
        distortion = [0.0] * 5
    elif model_name in ("plumb_bob", "rational_polynomial"):
        model = 4  # RS2_DISTORTION_BROWN_CONRADY
    elif model_name == "equidistant":
        model = 5  # RS2_DISTORTION_KANNALA_BRANDT4
    else:
        raise ValueError(f"Unsupported distortion model: {model_name!r}")
    return RsIntrinsics(
        int(calibration["width"]), int(calibration["height"]),
        ppx, ppy, fx, fy, model, (ctypes.c_float * 5)(*distortion),
    )


def load_calibrations(session, cameras):
    path = session / "realsense" / "factory_calibration.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}; point clouds require the per-session factory calibration"
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    result = {}
    for camera in cameras:
        source = data.get("cameras", {}).get(camera, {})
        for key in ("depth", "color", "depth_to_color"):
            if key not in source:
                raise ValueError(f"Calibration for {camera} has no {key}")
        extrinsics = source["depth_to_color"]
        rotation = [float(value) for value in extrinsics["rotation_column_major"]]
        translation = [float(value) for value in extrinsics["translation_m"]]
        if len(rotation) != 9 or len(translation) != 3:
            raise ValueError(f"Invalid depth-to-color extrinsics for {camera}")
        result[camera] = {
            "depth": make_intrinsics(source["depth"], rectified=True),
            "color": make_intrinsics(source["color"], rectified=False),
            "depth_to_color": RsExtrinsics(
                (ctypes.c_float * 9)(*rotation),
                (ctypes.c_float * 3)(*translation),
            ),
            "source": source,
        }
    return result, path, data.get("camera_namespace", "realsense").strip("/")


def read_requests(session, cameras, args):
    path = session / "synchronization" / "realsense_by_frame.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}; finish camera/Clarius association first"
        )
    requests = {}
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if not args.include_tare and row.get("dataset_valid") != "1":
                continue
            for camera in cameras:
                depth_valid = row.get(f"{camera}_depth_association_valid") == "1"
                color_valid = row.get(f"{camera}_color_association_valid") == "1"
                if not (args.include_invalid_associations or args.all_depth_frames) and not (
                    depth_valid and color_valid
                ):
                    continue
                try:
                    depth_index = int(row[f"{camera}_depth_index"])
                    color_index = int(row[f"{camera}_color_index"])
                except (KeyError, TypeError, ValueError):
                    continue
                key = (camera, depth_index, color_index)
                requests.setdefault(key, []).append(row)
                rows.append((camera, key, row))
    if not requests and not args.all_depth_frames:
        raise RuntimeError("No associated RealSense frame pairs were selected")
    return requests, rows, path


def decode_depth(message):
    if message.encoding not in ("16UC1", "mono16"):
        raise ValueError(f"Unsupported depth encoding: {message.encoding}")
    raw = np.frombuffer(message.data, dtype=np.uint8)
    expected = int(message.step) * int(message.height)
    if raw.size < expected or message.step < message.width * 2:
        raise ValueError("Truncated RealSense depth image")
    rows = raw[:expected].reshape(message.height, message.step)
    pixels = rows[:, : message.width * 2].copy().view(np.uint16)
    if bool(message.is_bigendian) != (sys.byteorder == "big"):
        pixels.byteswap(inplace=True)
    return np.ascontiguousarray(pixels.reshape(message.height, message.width))


def decode_color(message):
    channels = {
        "rgb8": (3, (0, 1, 2)),
        "bgr8": (3, (2, 1, 0)),
        "rgba8": (4, (0, 1, 2)),
        "bgra8": (4, (2, 1, 0)),
        "mono8": (1, (0, 0, 0)),
    }
    if message.encoding not in channels:
        raise ValueError(f"Unsupported color encoding: {message.encoding}")
    channel_count, order = channels[message.encoding]
    raw = np.frombuffer(message.data, dtype=np.uint8)
    expected = int(message.step) * int(message.height)
    if raw.size < expected or message.step < message.width * channel_count:
        raise ValueError("Truncated RealSense color image")
    rows = raw[:expected].reshape(message.height, message.step)
    pixels = rows[:, : message.width * channel_count].reshape(
        message.height, message.width, channel_count
    )
    return np.ascontiguousarray(pixels[:, :, order])


def write_ply(path, xyz):
    cloud = np.asarray(xyz, dtype='<f4')
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(cloud)}\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n").encode('ascii')
    with path.open('wb') as stream:
        stream.write(header);stream.write(cloud.tobytes())


def write_npz(path, xyz, compression_level=1):
    """Standard NPZ, exact arrays, configurable DEFLATE effort, atomic publish."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    compression = zipfile.ZIP_STORED if compression_level == 0 else zipfile.ZIP_DEFLATED
    try:
        with zipfile.ZipFile(temporary, 'w', compression=compression,
                             compresslevel=compression_level, allowZip64=True) as archive:
            for name, array in (('xyz', xyz),):
                with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array(stream, array, allow_pickle=False)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def generate_cloud(depth, color, calibration, geometry, output, args):
    height, width = depth.shape
    if (width, height) != (
        calibration["depth"].width, calibration["depth"].height
    ):
        raise ValueError(
            f"Depth image {width}x{height} does not match saved calibration"
        )
    count = width * height
    xyz = np.empty((count, 3), dtype=np.float32)
    color_pixels = np.empty((count, 2), dtype=np.float32)
    valid = np.empty(count, dtype=np.uint8)
    result = geometry(
        depth, width, height, DEPTH_SCALE_M,
        ctypes.byref(calibration["depth"]),
        ctypes.byref(calibration["depth_to_color"]),
        ctypes.byref(calibration["color"]), xyz, color_pixels, valid,
    )
    if result != 0:
        raise RuntimeError(f"librealsense geometry helper failed with {result}")

    color_x = color_pixels[:, 0].astype(np.int32)
    color_y = color_pixels[:, 1].astype(np.int32)
    textured = (
        (color_pixels[:, 0] >= 0.0) & (color_pixels[:, 1] >= 0.0)
        & (color_x < color.shape[1]) & (color_y < color.shape[0])
    )
    keep = valid.astype(bool)
    if args.max_depth_m > 0.0:
        keep &= xyz[:, 2] <= args.max_depth_m
    if not args.keep_untextured:
        keep &= textured
    if output.suffix == '.npz':
        write_npz(output, np.ascontiguousarray(xyz[keep], dtype='<f4'),
                  getattr(args, 'compression_level', 1))
    else:
        write_ply(output, xyz[keep])
    return int(np.count_nonzero(keep)), int(np.count_nonzero(valid))


def export_clouds(
    session, cameras, requests, calibrations, camera_namespace, geometry,
    geometry_library_path, geometry_version, args
):
    bag = session / "realsense" / "raw_bag"
    if not (bag / "metadata.yaml").is_file():
        raise FileNotFoundError(f"Missing completed RealSense bag: {bag}")
    output_root = session / "realsense" / "pointclouds"
    manifest_path = output_root / "manifest.json"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{manifest_path} already exists; use --overwrite to regenerate"
        )
    for camera in cameras:
        (output_root / camera).mkdir(parents=True, exist_ok=True)

    topics = {}
    needed_depth = {}
    needed_color = {}
    for key in requests:
        camera, depth_index, color_index = key
        needed_depth.setdefault((camera, depth_index), set()).add(key)
        needed_color.setdefault((camera, color_index), set()).add(key)
        root = f"/{camera_namespace}/{camera}"
        topics[f"{root}/depth/image_rect_raw"] = (camera, "depth")
        topics[f"{root}/color/image_raw"] = (camera, "color")

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topic_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    missing_topics = sorted(set(topics) - set(topic_types))
    if missing_topics:
        raise RuntimeError(f"Missing image topics in RealSense bag: {missing_topics}")
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    message_types = {topic: get_message(topic_types[topic]) for topic in topics}
    counters = {topic: 0 for topic in topics}
    depth_cache = {}
    color_cache = {}
    results = {}
    pending = {}
    started = time.monotonic()
    workers = getattr(args, 'workers', 1)

    def collect(block=False):
        if not pending:
            return
        done, _ = wait(pending, timeout=None if block else 0,
                       return_when=FIRST_COMPLETED)
        for future in done:
            key, relative = pending.pop(future)
            point_count, raw_valid_count = future.result()
            results[key] = {
                "path": str(Path("realsense") / "pointclouds" / relative),
                "point_count": point_count,
                "valid_depth_pixel_count": raw_valid_count,
                "frame_id": calibrations[key[0]]["source"]["depth"]["frame_id"],
            }
            progress.update(1)
            if not sys.stderr.isatty() and (len(results) == 1 or len(results) % 100 == 0 or len(results) == len(requests)):
                rate = len(results) / max(time.monotonic() - started, .001)
                remaining = (len(requests) - len(results)) / rate
                print(f"Generated {len(results)}/{len(requests)} unique point clouds "
                      f"({rate:.1f}/s, estimated {remaining/60:.1f} min left)", flush=True)

    def try_generate(key):
        camera, depth_index, color_index = key
        depth_key = (camera, depth_index)
        color_key = (camera, color_index)
        if depth_key not in depth_cache or color_key not in color_cache:
            return
        relative = Path(camera) / (
            f"depth_{depth_index:08d}_color_{color_index:08d}.{args.format}"
        )
        output = output_root / relative
        # Limit queued image references and output buffers; errors propagate before manifests.
        while len(pending) >= workers * 2:
            collect(block=True)
        future = executor.submit(generate_cloud,
            depth_cache[depth_key], color_cache[color_key],
            calibrations[camera], geometry, output, args)
        pending[future] = (key, relative)
        needed_depth[depth_key].discard(key)
        needed_color[color_key].discard(key)
        if not needed_depth[depth_key]:
            depth_cache.pop(depth_key, None)
        if not needed_color[color_key]:
            color_cache.pop(color_key, None)
        collect()

    print(f"Exporting with {workers} workers, NPZ compression level "
          f"{getattr(args, 'compression_level', 1)}", flush=True)
    with tqdm(total=len(requests), desc="Saving point clouds", unit="cloud",
              dynamic_ncols=True, mininterval=1.0, disable=not sys.stderr.isatty()) as progress, \
         ThreadPoolExecutor(max_workers=workers) as executor:
        while reader.has_next() and len(results) + len(pending) < len(requests):
            topic, serialized, _ = reader.read_next()
            if topic not in topics:
                continue
            index = counters[topic]
            counters[topic] += 1
            camera, stream = topics[topic]
            lookup = (camera, index)
            needed = needed_depth if stream == "depth" else needed_color
            if lookup not in needed or not needed[lookup]:
                continue
            message = deserialize_message(serialized, message_types[topic])
            if stream == "depth":
                depth_cache[lookup] = decode_depth(message)
            else:
                color_cache[lookup] = decode_color(message)
            for key in list(needed[lookup]):
                try_generate(key)

        while pending:
            collect(block=True)

    missing = sorted(set(requests) - set(results))
    manifest = {
        "schema_version": 1,
        "storage_format": args.format,
        "compression_level": getattr(args, "compression_level", 1) if args.format == "npz" else None,
        "workers": workers,
        "npz_schema": {"xyz": "Nx3 little-endian float32 metres"} if args.format == "npz" else None,
        "session": str(session),
        "geometry_backend": ("CUDA pinhole projection" if getattr(args, "selected_backend", "cpu") == "cuda"
                             else "librealsense rs2_deproject/project/transform"),
        "geometry_library": str(geometry_library_path),
        "librealsense_api_version": geometry_version,
        "depth_scale_m": DEPTH_SCALE_M,
        "depth_scale_source": "realsense-ros publishes 16UC1 depth normalized to millimetres",
        "coordinate_frame": "per-camera depth optical frame",
        "colored": False,
        "all_depth_frames": bool(args.all_depth_frames),
        "keep_untextured": bool(args.keep_untextured),
        "max_depth_m": float(args.max_depth_m),
        "requested_unique_clouds": len(requests),
        "generated_unique_clouds": len(results),
        "missing_pairs": [list(key) for key in missing],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return results, missing, manifest_path


def write_frame_manifest(session, request_rows, results):
    output = session / "synchronization" / "pointcloud_by_frame.csv"
    columns = [
        "frame_index", "camera", "depth_index", "color_index",
        "depth_dt_ms", "color_dt_ms", "color_to_depth_dt_ms",
        "pointcloud_valid", "association_valid", "path",
        "point_count", "valid_depth_pixel_count", "frame_id",
    ]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for camera, key, source in request_rows:
            result = results.get(key, {})
            writer.writerow(
                {
                    "frame_index": source["frame_index"],
                    "camera": camera,
                    "depth_index": key[1],
                    "color_index": key[2],
                    "depth_dt_ms": source.get(f"{camera}_depth_dt_ms", ""),
                    "color_dt_ms": source.get(f"{camera}_color_dt_ms", ""),
                    "color_to_depth_dt_ms": source.get(
                        f"{camera}_color_to_depth_dt_ms", ""
                    ),
                    "pointcloud_valid": int(bool(result)),
                    "association_valid": int(source.get(f"{camera}_depth_association_valid")=="1" and source.get(f"{camera}_color_association_valid")=="1"),
                    "path": result.get("path", ""),
                    "point_count": result.get("point_count", ""),
                    "valid_depth_pixel_count": result.get(
                        "valid_depth_pixel_count", ""
                    ),
                    "frame_id": result.get("frame_id", ""),
                }
            )
    return output


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    session = args.session.resolve()
    if not session.is_dir():
        raise NotADirectoryError(session)
    cameras = tuple(dict.fromkeys(args.cameras or CAMERAS))
    calibrations, calibration_path, camera_namespace = load_calibrations(
        session, cameras
    )
    geometry, library_path, geometry_version, args.selected_backend = select_geometry_backend(args, calibrations)
    print(f"Point-cloud geometry backend: {args.selected_backend}", flush=True)
    requests, request_rows, association_path = read_requests(
        session, cameras, args
    )
    all_depth_rows = []
    if args.all_depth_frames:
        from associate_realsense_to_clarius import read_camera_frames, nearest
        streams = read_camera_frames(session / "realsense/raw_bag", camera_namespace, cameras)
        for camera in cameras:
            for depth in streams[camera + "_depth"]:
                color = nearest(streams[camera + "_color"], depth[0])
                if color is None:
                    raise RuntimeError(f"{camera}: no RGB frame available for the recorded depth/RGB association")
                key = (camera, depth[1], color[1])
                requests.setdefault(key, [])
                all_depth_rows.append((key, depth[0], color[0]))
    print(f"Using librealsense geometry: {library_path}")
    print(f"librealsense API version: {geometry_version}")
    print(f"Using calibration: {calibration_path}")
    print(f"Using associations: {association_path}")
    results, missing, manifest = export_clouds(
        session, cameras, requests, calibrations, camera_namespace, geometry,
        library_path, geometry_version, args
    )
    frame_manifest = write_frame_manifest(session, request_rows, results)
    if args.all_depth_frames:
        with (manifest.parent / "all_frames.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("camera", "depth_index", "color_index", "depth_timestamp_ns", "color_timestamp_ns", "color_to_depth_dt_ms", "path", "point_count"))
            for key, depth_stamp, color_stamp in all_depth_rows:
                result = results.get(key, {})
                writer.writerow((*key, depth_stamp, color_stamp, (color_stamp-depth_stamp)/1e6, result.get("path", ""), result.get("point_count", 0)))
    print(f"Saved {len(results)} unique point clouds under {manifest.parent}")
    print(f"Saved per-US-frame mapping to {frame_manifest}")
    if missing:
        print(f"ERROR: {len(missing)} requested frame pairs were not found", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
