#!/usr/bin/env python3
"""Print STL marker move instructions from saved OptiTrack phantom markers."""

from __future__ import annotations

import argparse
import csv
import json
import math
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


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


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


def load_mocap_marker_means(mocap_csv: Path) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    samples: dict[int, list[np.ndarray]] = {}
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
            for marker in json.loads(row["phantom_markers_json"]):
                index = int(marker["marker_index"])
                world = np.array([float(marker["x"]), float(marker["y"]), float(marker["z"])])
                local = qrot(phantom_q_inv, world - phantom_pos)
                samples.setdefault(index, []).append(local)

    means = {index: np.mean(points, axis=0) for index, points in samples.items()}
    stds = {index: np.std(points, axis=0) for index, points in samples.items()}
    return means, stds


def parse_mapping(mapping_text: str) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for item in mapping_text.split(","):
        left, right = item.split(":")
        mapping[int(left.strip())] = int(right.strip())
    return mapping


def fmt_mm(v: np.ndarray) -> str:
    return f"x={v[0] * 1000.0:+.3f} mm, y={v[1] * 1000.0:+.3f} mm, z={v[2] * 1000.0:+.3f} mm"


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
        help="STL marker index to mocap phantom marker index.",
    )
    args = parser.parse_args()

    mapping = parse_mapping(args.mapping)
    digital = load_digital_markers(args.digital_markers)
    mocap_mean, mocap_std = load_mocap_marker_means(args.mocap_csv)

    a = []
    b = []
    for stl_index, ph_index in mapping.items():
        a.append(digital[stl_index])
        b.append(mocap_mean[ph_index])
    r, t, rms = kabsch(np.vstack(a), np.vstack(b))
    rpy = rpy_from_r(r)

    print("Marker correction instructions")
    print(f"mocap_csv: {args.mocap_csv}")
    print(f"digital_markers: {args.digital_markers}")
    print(f"mapping STL->mocap: {mapping}")
    print(f"fit_rms: {rms * 1000.0:.3f} mm")
    print(
        "fit_transform: "
        f"translation_m=[{t[0]:+.9f}, {t[1]:+.9f}, {t[2]:+.9f}], "
        f"rpy_rad=[{rpy[0]:+.9f}, {rpy[1]:+.9f}, {rpy[2]:+.9f}]"
    )
    print()
    print("Move each STL marker by these amounts in the STL/local coordinate frame:")
    for stl_index, ph_index in mapping.items():
        current = digital[stl_index]
        target = mocap_mean[ph_index]
        predicted = r @ current + t
        error_phantom = target - predicted
        move_local = r.T @ error_phantom
        new_position = current + move_local
        print(f"M{stl_index} matched to ph{ph_index}:")
        print(f"  move: {fmt_mm(move_local)}")
        print(f"  current marker CSV [m]: {current[0]:+.6f}, {current[1]:+.6f}, {current[2]:+.6f}")
        print(
            "  suggested new CSV [m]: "
            f"{new_position[0]:+.6f}, {new_position[1]:+.6f}, {new_position[2]:+.6f}"
        )
        print(
            "  remaining error before moving, in fitted phantom frame: "
            f"{fmt_mm(error_phantom)}, norm={np.linalg.norm(error_phantom) * 1000.0:.3f} mm"
        )
        std = mocap_std[ph_index]
        print(f"  mocap repeatability std: {fmt_mm(std)}")
    print()
    print("After moving the STL markers, export/update the marker coordinates and rerun this script.")


if __name__ == "__main__":
    main()
