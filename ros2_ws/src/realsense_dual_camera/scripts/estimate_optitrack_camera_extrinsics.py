#!/usr/bin/env python3
"""Estimate OptiTrack rigid-body to RealSense mechanical-frame transforms."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml


CAMERAS = {
    "d415": {"rigid_body_name": "11", "frame_id": "d415_link"},
    "d435": {"rigid_body_name": "10", "frame_id": "d435_link"},
}


def quaternion_to_rotation(quaternion_xyzw: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion_xyzw, dtype=float)
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("invalid zero/non-finite quaternion")
    x, y, z, w = quaternion / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=float)
    symmetric = np.array(
        [
            [matrix[0, 0] - matrix[1, 1] - matrix[2, 2], matrix[0, 1] + matrix[1, 0], matrix[0, 2] + matrix[2, 0], matrix[2, 1] - matrix[1, 2]],
            [matrix[0, 1] + matrix[1, 0], matrix[1, 1] - matrix[0, 0] - matrix[2, 2], matrix[1, 2] + matrix[2, 1], matrix[0, 2] - matrix[2, 0]],
            [matrix[0, 2] + matrix[2, 0], matrix[1, 2] + matrix[2, 1], matrix[2, 2] - matrix[0, 0] - matrix[1, 1], matrix[1, 0] - matrix[0, 1]],
            [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1], matrix[0, 0] + matrix[1, 1] + matrix[2, 2]],
        ],
        dtype=float,
    ) / 3.0
    values, vectors = np.linalg.eigh(symmetric)
    quaternion = vectors[:, int(np.argmax(values))]
    if quaternion[3] < 0:
        quaternion = -quaternion
    return quaternion / np.linalg.norm(quaternion)


def average_rotations(rotations: list[np.ndarray]) -> np.ndarray:
    accumulator = np.zeros((4, 4), dtype=float)
    for rotation in rotations:
        quaternion = rotation_to_quaternion(rotation)
        accumulator += np.outer(quaternion, quaternion)
    values, vectors = np.linalg.eigh(accumulator)
    quaternion = vectors[:, int(np.argmax(values))]
    if quaternion[3] < 0:
        quaternion = -quaternion
    return quaternion_to_rotation(quaternion)


def rotation_distance_deg(first: np.ndarray, second: np.ndarray) -> float:
    cosine = (float(np.trace(first.T @ second)) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def rigid_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return target_T_source using a proper-rotation Kabsch fit."""
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    left, _, right_transposed = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(right_transposed.T @ left.T)
    rotation = right_transposed.T @ correction @ left.T
    translation = target_center - rotation @ source_center
    residual = target - ((rotation @ source.T).T + translation)
    rmse = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return rotation, translation, rmse


def best_marker_fit(
    cad_points: np.ndarray, observed_markers: list[dict[str, object]]
) -> tuple[np.ndarray, np.ndarray, float, tuple[int, ...]]:
    if len(observed_markers) < len(cad_points):
        raise ValueError(f"only {len(observed_markers)} markers are visible")

    best = None
    for permutation in itertools.permutations(observed_markers, len(cad_points)):
        observed = np.array(
            [[float(marker[axis]) for axis in ("x", "y", "z")] for marker in permutation]
        )
        rotation, translation, rmse = rigid_fit(cad_points, observed)
        indices = tuple(int(marker["marker_index"]) for marker in permutation)
        candidate = (rotation, translation, rmse, indices)
        if best is None or rmse < best[2]:
            best = candidate
    assert best is not None
    return best


def pose_from_row(row: dict[str, str], prefix: str) -> tuple[np.ndarray, np.ndarray]:
    translation = np.array([float(row[f"{prefix}_{axis}"]) for axis in "xyz"])
    quaternion = np.array(
        [float(row[f"{prefix}_q{axis}"]) for axis in ("x", "y", "z", "w")]
    )
    return quaternion_to_rotation(quaternion), translation


def default_marker_geometry() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory

        share = Path(get_package_share_directory("realsense_dual_camera"))
        return share / "models/optitrack/marker_centers_in_camera_link.yaml"
    except (ImportError, LookupError):
        return (
            Path(__file__).resolve().parents[1]
            / "models/optitrack/marker_centers_in_camera_link.yaml"
        )


def load_cad_markers(path: Path, camera: str) -> tuple[list[str], np.ndarray, str]:
    with path.open() as stream:
        document = yaml.safe_load(stream)
    camera_data = document["cameras"][camera]
    markers = camera_data["markers"]
    names = list(markers.keys())
    points = np.asarray([markers[name] for name in names], dtype=float)
    if points.shape != (3, 3):
        raise ValueError(f"{camera} requires exactly three 3-D CAD marker centres")
    return names, points, str(camera_data["frame_id"])


def estimate_camera(
    rows: list[dict[str, str]],
    camera: str,
    source_prefix: str,
    rigid_body_name: str,
    marker_geometry: Path,
    maximum_marker_rmse_m: float,
) -> dict[str, object]:
    marker_names, cad_points, frame_id = load_cad_markers(marker_geometry, camera)
    transforms = []
    world_rigid_body_poses = []
    marker_rmses = []
    assignments: Counter[tuple[int, ...]] = Counter()
    rejected = 0

    for row in rows:
        if row.get(f"{source_prefix}_rigid_body_name") != rigid_body_name:
            rejected += 1
            continue
        try:
            markers = json.loads(row[f"{source_prefix}_markers_json"])
            world_r_camera, world_t_camera, marker_rmse, assignment = (
                best_marker_fit(cad_points, markers)
            )
            if marker_rmse > maximum_marker_rmse_m:
                rejected += 1
                continue
            world_r_body, world_t_body = pose_from_row(row, source_prefix)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            rejected += 1
            continue

        body_r_camera = world_r_body.T @ world_r_camera
        body_t_camera = world_r_body.T @ (world_t_camera - world_t_body)
        transforms.append((body_r_camera, body_t_camera))
        world_rigid_body_poses.append((world_r_body, world_t_body))
        marker_rmses.append(marker_rmse)
        assignments[assignment] += 1

    if not transforms:
        raise ValueError(f"{camera}: no valid samples found for rigid body {rigid_body_name}")

    mean_rotation = average_rotations([item[0] for item in transforms])
    mean_translation = np.mean([item[1] for item in transforms], axis=0)
    translation_errors = np.array(
        [np.linalg.norm(item[1] - mean_translation) for item in transforms]
    )
    rotation_errors = np.array(
        [rotation_distance_deg(mean_rotation, item[0]) for item in transforms]
    )

    mean_world_rotation = average_rotations([item[0] for item in world_rigid_body_poses])
    mean_world_translation = np.mean([item[1] for item in world_rigid_body_poses], axis=0)
    stationary_translation = np.array(
        [np.linalg.norm(item[1] - mean_world_translation) for item in world_rigid_body_poses]
    )
    stationary_rotation = np.array(
        [rotation_distance_deg(mean_world_rotation, item[0]) for item in world_rigid_body_poses]
    )

    best_assignment, assignment_count = assignments.most_common(1)[0]
    return {
        "rigid_body_name": rigid_body_name,
        "source_csv_prefix": source_prefix,
        "reference_frame": frame_id,
        "rigid_body_T_reference_frame": {
            "translation_m": [float(value) for value in mean_translation],
            "quaternion_xyzw": [
                float(value) for value in rotation_to_quaternion(mean_rotation)
            ],
        },
        "samples": {
            "accepted": len(transforms),
            "rejected": rejected,
        },
        "marker_correspondence": {
            marker_name: int(marker_index)
            for marker_name, marker_index in zip(marker_names, best_assignment)
        },
        "marker_correspondence_consistent_samples": int(assignment_count),
        "marker_fit_rmse_mm": {
            "mean": float(np.mean(marker_rmses) * 1000.0),
            "max": float(np.max(marker_rmses) * 1000.0),
        },
        "transform_repeatability": {
            "translation_rmse_mm": float(
                np.sqrt(np.mean(translation_errors**2)) * 1000.0
            ),
            "translation_max_mm": float(np.max(translation_errors) * 1000.0),
            "rotation_rmse_deg": float(np.sqrt(np.mean(rotation_errors**2))),
            "rotation_max_deg": float(np.max(rotation_errors)),
        },
        "stationarity": {
            "translation_max_mm": float(np.max(stationary_translation) * 1000.0),
            "rotation_max_deg": float(np.max(stationary_rotation)),
        },
    }


def find_source_prefix(rows: list[dict[str, str]], rigid_body_name: str) -> str:
    matches = []
    for prefix in ("d415", "d435"):
        values = {row.get(f"{prefix}_rigid_body_name") for row in rows}
        if rigid_body_name in values:
            matches.append(prefix)
    if len(matches) != 1:
        raise ValueError(
            f"rigid body {rigid_body_name}: expected exactly one camera CSV prefix, "
            f"found {matches}"
        )
    return matches[0]


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate OptiTrack rigid-body to D415/D435 mechanical-frame "
            "transforms from stationary mocap_sample_logger captures."
        )
    )
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("output_yaml", type=Path)
    parser.add_argument(
        "--marker-geometry", type=Path, default=None,
        help="marker_centers_in_camera_link.yaml (default: installed package copy)",
    )
    parser.add_argument("--d415-rigid-body-name", default="11")
    parser.add_argument("--d435-rigid-body-name", default="10")
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--max-marker-rmse-mm", type=float, default=5.0)
    parser.add_argument("--max-stationary-translation-mm", type=float, default=2.0)
    parser.add_argument("--max-stationary-rotation-deg", type=float, default=1.0)
    parser.add_argument(
        "--require-stationary",
        action="store_true",
        help="require one unchanged pose across the complete CSV",
    )
    parser.add_argument(
        "--allow-motion", action="store_true",
        help="write output even if the stationarity thresholds are exceeded",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    marker_geometry = args.marker_geometry or default_marker_geometry()
    if not args.csv_path.is_file():
        raise SystemExit(f"CSV not found: {args.csv_path}")
    if not marker_geometry.is_file():
        raise SystemExit(f"marker geometry not found: {marker_geometry}")

    with args.csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit("the CSV contains no samples")

    results = {}
    for camera, rigid_body_name in (
        ("d415", args.d415_rigid_body_name),
        ("d435", args.d435_rigid_body_name),
    ):
        try:
            source_prefix = find_source_prefix(rows, str(rigid_body_name))
            result = estimate_camera(
                rows,
                camera,
                source_prefix,
                str(rigid_body_name),
                marker_geometry,
                args.max_marker_rmse_mm / 1000.0,
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if result["samples"]["accepted"] < args.min_samples:
            raise SystemExit(
                f"{camera}: only {result['samples']['accepted']} valid samples; "
                f"at least {args.min_samples} are required"
            )
        stationary = result["stationarity"]
        moved = (
            stationary["translation_max_mm"] > args.max_stationary_translation_mm
            or stationary["rotation_max_deg"] > args.max_stationary_rotation_deg
        )
        if moved and args.require_stationary and not args.allow_motion:
            raise SystemExit(
                f"{camera}: captures are not stationary enough "
                f"({stationary['translation_max_mm']:.3f} mm, "
                f"{stationary['rotation_max_deg']:.3f} deg maximum deviation). "
                "Repeat the capture without moving the camera or pass --allow-motion."
            )
        results[camera] = result

    output = {
        "schema_version": 1,
        "convention": "parent_T_child; translation in metres; quaternion xyzw",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_csv": str(args.csv_path.resolve()),
        "marker_geometry": str(marker_geometry.resolve()),
        "cameras": results,
    }
    # Preserve independent optical calibration when updating the CAD mounting estimate.
    if args.output_yaml.is_file():
        existing = yaml.safe_load(args.output_yaml.read_text()) or {}
        for camera, old in existing.get("cameras", {}).items():
            if old.get("calibration_method") and camera in output["cameras"]:
                old["cad_mounting_estimate"] = output["cameras"][camera]
                output["cameras"][camera] = old
            elif camera not in output["cameras"]:
                output["cameras"][camera] = old
        if "camera_mapping_file" in existing:
            output["camera_mapping_file"] = existing["camera_mapping_file"]
    args.output_yaml.parent.mkdir(parents=True, exist_ok=True)
    with args.output_yaml.open("w") as stream:
        yaml.safe_dump(output, stream, sort_keys=False)

    print(f"Wrote {args.output_yaml.resolve()}")
    for camera, result in results.items():
        repeatability = result["transform_repeatability"]
        print(
            f"{camera}: {result['samples']['accepted']} samples, "
            f"marker RMSE {result['marker_fit_rmse_mm']['mean']:.3f} mm, "
            f"transform repeatability {repeatability['translation_rmse_mm']:.3f} mm / "
            f"{repeatability['rotation_rmse_deg']:.3f} deg"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        sys.exit(1)
