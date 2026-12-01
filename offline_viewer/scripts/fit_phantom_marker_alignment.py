#!/usr/bin/env python3
"""Fit phantom STL alignment from saved OptiTrack rigid-body markers.

This uses the marker centers saved by mocap_sample_logger in
phantom_markers_json and matches them directly to the digital marker centers in
assets/phantom_export/phantom_markers.csv. It does not use marker centroids as a
registration constraint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np


DEFAULT_MAPPING = {1: 2, 2: 1, 3: 4, 4: 3}


def qinv(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = float(np.dot(q, q))
    return np.array([-x / n, -y / n, -z / n, w / n])


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = q[:3]
    w = q[3]
    return v + 2.0 * w * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))


def rpy_from_r(r: np.ndarray) -> np.ndarray:
    pitch = math.asin(max(-1.0, min(1.0, -float(r[2, 0]))))
    cp = math.cos(pitch)
    if abs(cp) > 1e-8:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(-float(r[0, 1]), float(r[1, 1]))
    return np.array([roll, pitch, yaw])


def kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    ca = a.mean(axis=0)
    cb = b.mean(axis=0)
    h = (a - ca).T @ (b - cb)
    u, _s, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = cb - r @ ca
    residual = a @ r.T + t - b
    rms = math.sqrt(float(np.mean(np.sum(residual * residual, axis=1))))
    return r, t, rms


def load_digital_markers(path: Path) -> dict[int, np.ndarray]:
    markers: dict[int, np.ndarray] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            markers[int(row["index"])] = np.array(
                [
                    float(row["x_phantom_meters"]),
                    float(row["y_phantom_meters"]),
                    float(row["z_phantom_meters"]),
                ]
            )
    return markers


def load_mocap_marker_pairs(
    mocap_csv: Path, digital_markers: dict[int, np.ndarray], mapping: dict[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    digital_points: list[np.ndarray] = []
    mocap_points: list[np.ndarray] = []

    with mocap_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            phantom_pos = np.array(
                [float(row["phantom_x"]), float(row["phantom_y"]), float(row["phantom_z"])]
            )
            phantom_q_inv = qinv(
                np.array(
                    [
                        float(row["phantom_qx"]),
                        float(row["phantom_qy"]),
                        float(row["phantom_qz"]),
                        float(row["phantom_qw"]),
                    ]
                )
            )
            mocap_markers = {
                int(marker["marker_index"]): qrot(
                    phantom_q_inv,
                    np.array([float(marker["x"]), float(marker["y"]), float(marker["z"])])
                    - phantom_pos,
                )
                for marker in json.loads(row["phantom_markers_json"])
            }
            for stl_index, mocap_index in mapping.items():
                if stl_index in digital_markers and mocap_index in mocap_markers:
                    digital_points.append(digital_markers[stl_index])
                    mocap_points.append(mocap_markers[mocap_index])

    if len(digital_points) < 3:
        raise RuntimeError("Need at least 3 matched marker observations.")
    return np.vstack(digital_points), np.vstack(mocap_points)


def format_vec(v: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(x):.9f}" for x in v) + "]"


def update_config(config_path: Path, translation: np.ndarray, rpy: np.ndarray) -> None:
    text = config_path.read_text()
    text = re.sub(r"align_marker_centroids_to_mocap:\s*\w+", "align_marker_centroids_to_mocap: false", text)
    text = re.sub(r"translation_m:\s*\[[^\]]+\]", f"translation_m: {format_vec(translation)}", text, count=1)
    text = re.sub(r"rpy_rad:\s*\[[^\]]+\]", f"rpy_rad: {format_vec(rpy)}", text, count=1)
    config_path.write_text(text)


def parse_mapping(mapping_text: str) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for item in mapping_text.split(","):
        left, right = item.split(":")
        mapping[int(left.strip())] = int(right.strip())
    return mapping


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--mocap-csv", required=True, type=Path)
    parser.add_argument(
        "--digital-markers",
        default=root / "assets" / "phantom_export" / "phantom_markers.csv",
        type=Path,
    )
    parser.add_argument(
        "--mapping",
        default="1:2,2:1,3:4,4:3",
        help="STL marker index to mocap ph marker index.",
    )
    parser.add_argument(
        "--write-config",
        default=None,
        type=Path,
        help="Optional phantom_alignment.yaml to update.",
    )
    args = parser.parse_args()

    mapping = parse_mapping(args.mapping)
    digital_markers = load_digital_markers(args.digital_markers)
    digital_points, mocap_points = load_mocap_marker_pairs(
        args.mocap_csv, digital_markers, mapping
    )
    _r, translation, rms = kabsch(digital_points, mocap_points)
    rpy = rpy_from_r(_r)

    print(f"matched observations: {len(digital_points)}")
    print(f"mapping STL->mocap: {mapping}")
    print(f"rms_mm: {rms * 1000.0:.3f}")
    print(f"translation_m: {format_vec(translation)}")
    print(f"rpy_rad: {format_vec(rpy)}")

    if args.write_config:
        update_config(args.write_config, translation, rpy)
        print(f"updated: {args.write_config}")


if __name__ == "__main__":
    main()
