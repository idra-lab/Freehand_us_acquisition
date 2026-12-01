#!/usr/bin/env python3
"""Analyze BOTA force data and its relation to the tracked probe trajectory."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.spatial import cKDTree


BOTA_CENTROID_IN_PROBE_M = np.array(
    [-0.0111926, 0.0942375, -0.0157409], dtype=float
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows, name):
    return np.array([float(row[name]) for row in rows], dtype=float)


def quaternion_rotate(q, v):
    q_xyz = q[:3]
    return v + 2.0 * q[3] * np.cross(q_xyz, v) + 2.0 * np.cross(
        q_xyz, np.cross(q_xyz, v)
    )


def rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def read_binary_stl_triangles(path):
    dtype = np.dtype([
        ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)),
        ("attribute", "<u2")
    ])
    with path.open("rb") as stream:
        stream.seek(80)
        count = np.fromfile(stream, dtype="<u4", count=1)
        if len(count) != 1:
            raise ValueError(f"Invalid STL: {path}")
        triangles = np.fromfile(stream, dtype=dtype, count=int(count[0]))
    return triangles["vertices"].astype(float)


def closest_point_triangle(point, triangle):
    # Real-Time Collision Detection, Christer Ericson, section 5.1.5.
    a, b, c = triangle
    ab, ac, ap = b - a, c - a, point - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0 and d2 <= 0: return a
    bp = point - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0 and d4 <= d3: return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + (d1 / (d1 - d3)) * ab
    cp = point - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0 and d5 <= d6: return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    denom = 1.0 / (va + vb + vc)
    return a + ab * (vb * denom) + ac * (vc * denom)


def phantom_surface_metrics(tip_local, triangles, candidate_count=32):
    centroids = triangles.mean(axis=1)
    tree = cKDTree(centroids)
    signed = np.full(len(tip_local), np.nan)
    distance = np.full(len(tip_local), np.nan)
    nearest = np.full_like(tip_local, np.nan)
    for i, point in enumerate(tip_local):
        if not np.all(np.isfinite(point)):
            continue
        _, candidates = tree.query(point, k=min(candidate_count, len(triangles)))
        best_d2 = math.inf
        best_point = None
        best_normal = None
        for index in np.atleast_1d(candidates):
            triangle = triangles[int(index)]
            surface = closest_point_triangle(point, triangle)
            d2 = float(np.dot(point - surface, point - surface))
            if d2 < best_d2:
                normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                norm = np.linalg.norm(normal)
                if norm > 1e-12:
                    best_d2, best_point, best_normal = d2, surface, normal / norm
        if best_point is not None:
            nearest[i] = best_point
            distance[i] = math.sqrt(best_d2)
            # Positive penetration is opposite the STL outward normal.
            signed[i] = -float(np.dot(point - best_point, best_normal))
    return signed, distance, nearest


def percentile_text(x):
    p = np.percentile(x, [5, 50, 95, 99])
    return f"p05={p[0]:.3f}, median={p[1]:.3f}, p95={p[2]:.3f}, p99={p[3]:.3f}"


def main():
    parser = argparse.ArgumentParser(
        description="Plot BOTA forces synchronized with a recorded trajectory."
    )
    parser.add_argument("session", type=Path, help="session_... directory")
    parser.add_argument(
        "--output", type=Path, help="output directory (default: SESSION/analysis/bota)"
    )
    parser.add_argument("--show", action="store_true", help="open plot windows")
    parser.add_argument(
        "--config", type=Path,
        default=Path(__file__).resolve().parents[1] / "config" / "phantom_alignment.yaml",
        help="viewer calibration containing phantom STL pose"
    )
    args = parser.parse_args()

    session = args.session.resolve()
    output = (args.output or session / "analysis" / "bota").resolve()
    output.mkdir(parents=True, exist_ok=True)

    wrench_path = session / "force_sensor" / "wrench.csv"
    frame_force_path = session / "force_sensor" / "force_by_frame.csv"
    mocap_path = session / "mocap" / "rigid_bodies_by_frame.csv"
    for path in (wrench_path, frame_force_path, mocap_path):
        if not path.exists():
            raise SystemExit(f"Missing required file: {path}")

    wrench = read_csv(wrench_path)
    force_frames = read_csv(frame_force_path)
    mocap = read_csv(mocap_path)
    if not wrench or not force_frames:
        raise SystemExit("The force CSV files contain no samples")

    # High-rate sensor data.
    stamp = values(wrench, "msg_stamp_sec") + values(wrench, "msg_stamp_nanosec") * 1e-9
    t = stamp - stamp[0]
    raw = np.column_stack([values(wrench, f"force_{a}_n") for a in "xyz"])
    contact = np.column_stack(
        [values(wrench, f"contact_force_{a}_n") for a in "xyz"]
    )
    probe_contact = np.column_stack(
        [values(wrench, f"probe_contact_force_{a}_n") for a in "xyz"]
    )
    normal = values(wrench, "probe_normal_force_signed_n")
    tangential = values(wrench, "probe_tangential_force_n")
    raw_norm = np.linalg.norm(raw, axis=1)
    contact_norm = np.linalg.norm(contact, axis=1)
    dt = np.diff(stamp)

    # Per-ultrasound-frame data, already restricted by the recorder to frames
    # that were actually saved (freeze intervals therefore do not become data).
    frame_id = values(force_frames, "frame_index").astype(int)
    frame_stamp = values(force_frames, "frame_ros_timestamp_ns") * 1e-9
    tf = frame_stamp - frame_stamp[0]
    frame_probe_force = np.column_stack(
        [values(force_frames, f"probe_contact_force_{a}_mean_n") for a in "xyz"]
    )
    frame_normal = values(force_frames, "probe_normal_force_signed_mean_n")
    frame_tangent = values(force_frames, "probe_tangential_force_mean_n")
    frame_contact_norm = values(force_frames, "contact_force_norm_mean_n")
    frame_samples = values(force_frames, "sample_count")

    # Match the probe rigid-body pose to each saved image frame and transform
    # the BOTA mesh centroid into mocap world. Rx(pi) is the same single upright
    # correction used by offline_viewer; distances are invariant to it.
    probe_by_frame = {
        int(float(row["frame_index"])): row
        for row in mocap
        if row.get("role") == "probe" and row.get("pose_valid") == "1"
    }
    trajectory = np.full((len(frame_id), 3), np.nan)
    for i, index in enumerate(frame_id):
        row = probe_by_frame.get(index)
        if row is None:
            continue
        position = np.array([float(row[a]) for a in ("x", "y", "z")])
        q = np.array([float(row[a]) for a in ("qx", "qy", "qz", "qw")])
        q /= np.linalg.norm(q)
        centroid_world = position + quaternion_rotate(q, BOTA_CENTROID_IN_PROBE_M)
        trajectory[i] = centroid_world * np.array([1.0, -1.0, -1.0])

    valid_traj = np.all(np.isfinite(trajectory), axis=1)
    path_s = np.full(len(frame_id), np.nan)
    if np.any(valid_traj):
        valid_positions = trajectory[valid_traj]
        distance = np.r_[0.0, np.linalg.norm(np.diff(valid_positions, axis=0), axis=1)]
        path_s[valid_traj] = np.cumsum(distance)

    # Determine contact geometrically between the calibrated probe and phantom
    # meshes. Do not trust the recorded `probe_tip` semantic here: different
    # PALHD3 exports can place that point on the opposite end of the assembly.
    config = yaml.safe_load(args.config.read_text())
    phantom_cfg = config["phantom_stl_alignment"]
    def resolve_mesh(value):
        path = Path(value)
        return path if path.is_absolute() else (args.config.resolve().parent / path).resolve()
    stl_path = resolve_mesh(phantom_cfg["stl_path"])
    triangles = read_binary_stl_triangles(stl_path)
    triangles *= float(phantom_cfg["stl_scale"])
    triangles *= np.asarray(phantom_cfg.get("stl_axis_sign", [1, 1, 1]))
    phantom_r = rpy_matrix(np.asarray(phantom_cfg["rpy_rad"], dtype=float))
    triangles = triangles @ phantom_r.T + np.asarray(phantom_cfg["translation_m"])
    fixed_p = np.asarray(phantom_cfg["fixed_world_position_m"], dtype=float)
    fixed_q = np.r_[np.asarray(phantom_cfg["fixed_world_quaternion_xyz"], dtype=float),
                    float(phantom_cfg["fixed_world_quaternion_w"])]
    fixed_q /= np.linalg.norm(fixed_q)
    fixed_q_inv = fixed_q * np.array([-1.0, -1.0, -1.0, 1.0])
    probe_cfg = config["probe_stl_reference"]
    probe_triangles = read_binary_stl_triangles(resolve_mesh(probe_cfg["stl_path"]))
    probe_vertices = probe_triangles.reshape(-1, 3)
    probe_vertices *= float(probe_cfg["stl_scale"])
    probe_vertices = (
        probe_vertices @ rpy_matrix(probe_cfg["rpy_rad"]).T
        + np.asarray(probe_cfg["translation_m"], dtype=float)
    )
    # Dense enough for sub-millimetre contact localization while avoiding a
    # 3.6-million-point query for every frame.
    stride = max(1, len(probe_vertices) // 5000)
    probe_surface_sample = probe_vertices[::stride]
    phantom_vertex_tree = cKDTree(triangles.reshape(-1, 3))
    contact_point_local = np.full((len(frame_id), 3), np.nan)
    for i, index in enumerate(frame_id):
        row = probe_by_frame.get(index)
        if row is not None:
            probe_p = np.array([float(row[a]) for a in ("x", "y", "z")])
            probe_q = np.array([float(row[a]) for a in ("qx", "qy", "qz", "qw")])
            probe_q /= np.linalg.norm(probe_q)
            # Vectorized quaternion rotation of sampled probe-mesh vertices.
            qv = probe_q[:3]
            in_world = probe_surface_sample + 2.0 * probe_q[3] * np.cross(
                qv, probe_surface_sample
            ) + 2.0 * np.cross(qv, np.cross(qv, probe_surface_sample))
            in_world += probe_p
            relative = in_world - fixed_p
            inv_v = fixed_q_inv[:3]
            in_phantom = relative + 2.0 * fixed_q_inv[3] * np.cross(
                inv_v, relative
            ) + 2.0 * np.cross(inv_v, np.cross(inv_v, relative))
            distances, _ = phantom_vertex_tree.query(in_phantom, k=1)
            contact_point_local[i] = in_phantom[int(np.argmin(distances))]
    penetration, surface_distance, nearest_surface = phantom_surface_metrics(
        contact_point_local, triangles
    )
    valid_surface = np.isfinite(penetration)

    # 1: high-rate signal and compensation.
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(t, raw[:, 0], label="Fx raw", lw=0.8)
    axes[0].plot(t, raw[:, 1], label="Fy raw", lw=0.8)
    axes[0].plot(t, raw[:, 2], label="Fz raw", lw=0.8)
    axes[0].set_ylabel("Raw force [N]")
    axes[0].legend(ncol=3)
    axes[1].plot(t, probe_contact[:, 0], label="Fx probe", lw=0.8)
    axes[1].plot(t, probe_contact[:, 1], label="Fy probe", lw=0.8)
    axes[1].plot(t, probe_contact[:, 2], label="Fz probe", lw=0.8)
    axes[1].set_ylabel("Compensated [N]")
    axes[1].legend(ncol=3)
    axes[2].plot(t, normal, label="normal signed", lw=0.9)
    axes[2].plot(t, tangential, label="tangential", lw=0.9)
    axes[2].plot(t, contact_norm, label="contact norm", lw=0.8, alpha=0.7)
    axes[2].set_ylabel("Contact [N]")
    axes[2].set_xlabel("Time [s]")
    axes[2].legend(ncol=3)
    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.suptitle("BOTA raw and gravity-compensated force")
    fig.tight_layout()
    fig.savefig(output / "01_force_timeseries.png", dpi=160)

    # 2: synchronized force versus trajectory/time.
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].plot(tf, frame_normal, "o-", ms=3, label="normal signed")
    axes[0].plot(tf, frame_tangent, "o-", ms=3, label="tangential")
    axes[0].plot(tf, frame_contact_norm, "-", lw=1, label="contact norm")
    axes[0].set_xlabel("Saved-frame time [s]")
    axes[0].set_ylabel("Force [N]")
    axes[0].legend(ncol=3)
    axes[0].grid(True, alpha=0.25)
    if np.any(valid_traj):
        points = axes[1].scatter(
            path_s[valid_traj], frame_normal[valid_traj],
            c=tf[valid_traj], cmap="viridis", s=25
        )
        fig.colorbar(points, ax=axes[1], label="Time [s]")
    axes[1].set_xlabel("BOTA-centroid cumulative trajectory [m]")
    axes[1].set_ylabel("Normal force [N]")
    axes[1].grid(True, alpha=0.25)
    fig.suptitle("Force synchronized to the probe/BOTA trajectory")
    fig.tight_layout()
    fig.savefig(output / "02_force_vs_trajectory.png", dpi=160)

    # 3: contact direction and distributions.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].scatter(normal, tangential, s=4, alpha=0.25)
    axes[0].set_xlabel("Normal signed [N]")
    axes[0].set_ylabel("Tangential [N]")
    axes[0].grid(True, alpha=0.25)
    axes[1].hist(normal, bins=60, alpha=0.75, label="normal")
    axes[1].hist(tangential, bins=60, alpha=0.55, label="tangential")
    axes[1].set_xlabel("Force [N]")
    axes[1].set_ylabel("Samples")
    axes[1].legend()
    axes[2].plot(trajectory[valid_traj, 0], trajectory[valid_traj, 1],
                 color="0.75", lw=1)
    if np.any(valid_traj):
        points = axes[2].scatter(
            trajectory[valid_traj, 0], trajectory[valid_traj, 1],
            c=frame_normal[valid_traj], cmap="coolwarm", s=24
        )
        fig.colorbar(points, ax=axes[2], label="Normal force [N]")
    axes[2].set_xlabel("BOTA centroid X upright [m]")
    axes[2].set_ylabel("BOTA centroid Y upright [m]")
    axes[2].axis("equal")
    axes[2].grid(True, alpha=0.25)
    fig.suptitle("Contact-force distribution and spatial map")
    fig.tight_layout()
    fig.savefig(output / "03_force_distribution_and_map.png", dpi=160)

    # 4: force referenced to the calibrated phantom surface.
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].plot(tf[valid_surface], penetration[valid_surface] * 1000.0,
                 "o-", ms=3, label="signed penetration")
    axes[0].plot(tf[valid_surface], surface_distance[valid_surface] * 1000.0,
                 lw=1, label="absolute surface distance", alpha=0.75)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xlabel("Saved-frame time [s]")
    axes[0].set_ylabel("Phantom surface [mm]")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)
    points = axes[1].scatter(
        penetration[valid_surface] * 1000.0, frame_normal[valid_surface],
        c=tf[valid_surface], cmap="viridis", s=28
    )
    fig.colorbar(points, ax=axes[1], label="Time [s]")
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_xlabel("Signed penetration into phantom [mm]")
    axes[1].set_ylabel("Normal force [N]")
    axes[1].grid(True, alpha=0.25)
    fig.suptitle("Force referenced to the calibrated phantom mesh")
    fig.tight_layout()
    fig.savefig(output / "04_force_vs_phantom_depth.png", dpi=160)

    # 5: determine whether a cable-induced load behaves like a removable bias.
    sample_rate = (len(stamp) - 1) / (stamp[-1] - stamp[0])
    rolling_count = max(3, int(round(0.5 * sample_rate)))
    kernel = np.ones(rolling_count) / rolling_count
    rolling_force = np.column_stack([
        np.convolve(probe_contact[:, axis], kernel, mode="valid")
        for axis in range(3)
    ])
    rolling_tangent = np.convolve(tangential, kernel, mode="valid")
    rolling_tangent_sq = np.convolve(tangential ** 2, kernel, mode="valid")
    rolling_tangent_std = np.sqrt(np.maximum(
        0.0, rolling_tangent_sq - rolling_tangent ** 2
    ))
    rolling_time = t[rolling_count - 1:]
    force_unit = probe_contact / np.maximum(
        np.linalg.norm(probe_contact, axis=1, keepdims=True), 1e-12
    )
    mean_direction = np.mean(force_unit, axis=0)
    mean_direction /= np.linalg.norm(mean_direction)
    direction_angle_deg = np.degrees(np.arccos(np.clip(
        force_unit @ mean_direction, -1.0, 1.0
    )))
    slopes = np.array([
        np.polyfit(t, probe_contact[:, axis], 1)[0] for axis in range(3)
    ])
    tangent_slope = float(np.polyfit(t, tangential, 1)[0])
    whole_seconds = np.arange(0, max(1, int(np.floor(t[-1]))))
    one_second_tangent = np.array([
        np.mean(tangential[(t >= begin) & (t < begin + 1.0)])
        for begin in whole_seconds
    ])

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for axis, label in enumerate(("Fx probe", "Fy probe", "Fz probe")):
        axes[0].plot(rolling_time, rolling_force[:, axis], label=label)
    axes[0].set_ylabel("0.5 s mean [N]")
    axes[0].legend(ncol=3)
    axes[1].plot(rolling_time, rolling_tangent, label="tangential mean")
    axes[1].fill_between(
        rolling_time, rolling_tangent - rolling_tangent_std,
        rolling_tangent + rolling_tangent_std, alpha=0.25, label="±1 std"
    )
    axes[1].set_ylabel("Tangential [N]")
    axes[1].legend()
    axes[2].plot(t, direction_angle_deg, lw=0.8)
    axes[2].set_ylabel("Direction change [deg]")
    axes[2].set_xlabel("Time [s]")
    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.suptitle("Temporal stability of the possible cable-load bias")
    fig.tight_layout()
    fig.savefig(output / "05_bias_stability.png", dpi=160)

    valid_gc = sum(row.get("gravity_compensation_valid") == "1" for row in wrench)
    duration = stamp[-1] - stamp[0]
    rate = (len(stamp) - 1) / duration if duration > 0 else math.nan
    gaps = int(np.count_nonzero(dt > 2.5 / rate)) if rate > 0 else 0
    path_length = float(np.nanmax(path_s)) if np.any(valid_traj) else math.nan
    depth_force_corr = (
        float(np.corrcoef(penetration[valid_surface], frame_normal[valid_surface])[0, 1])
        if np.count_nonzero(valid_surface) > 2 else math.nan
    )
    summary = {
        "session": str(session),
        "raw_samples": len(wrench),
        "saved_force_frames": len(force_frames),
        "duration_s": duration,
        "estimated_sensor_rate_hz": rate,
        "timing_gaps_over_2_5_periods": gaps,
        "gravity_compensation_valid_percent": 100.0 * valid_gc / len(wrench),
        "samples_per_saved_frame_min_median_max": [
            float(np.min(frame_samples)), float(np.median(frame_samples)),
            float(np.max(frame_samples))
        ],
        "raw_force_norm_n": {
            "mean": float(np.mean(raw_norm)), "std": float(np.std(raw_norm)),
            "max": float(np.max(raw_norm))
        },
        "contact_force_norm_n": {
            "mean": float(np.mean(contact_norm)), "std": float(np.std(contact_norm)),
            "max": float(np.max(contact_norm))
        },
        "normal_force_n": {
            "mean": float(np.mean(normal)), "std": float(np.std(normal)),
            "min": float(np.min(normal)), "max": float(np.max(normal)),
            "percentiles_5_50_95_99": np.percentile(normal, [5, 50, 95, 99]).tolist()
        },
        "tangential_force_n": {
            "mean": float(np.mean(tangential)), "std": float(np.std(tangential)),
            "min": float(np.min(tangential)), "max": float(np.max(tangential)),
            "percentiles_5_50_95_99": np.percentile(tangential, [5, 50, 95, 99]).tolist()
        },
        "trajectory_valid_frames": int(np.count_nonzero(valid_traj)),
        "bota_centroid_path_length_m": path_length,
        "bota_centroid_in_probe_m": BOTA_CENTROID_IN_PROBE_M.tolist(),
        "phantom_surface": {
            "valid_frames": int(np.count_nonzero(valid_surface)),
            "signed_penetration_mm_min_median_max": (
                np.nanpercentile(penetration * 1000.0, [0, 50, 100]).tolist()
            ),
            "absolute_distance_mm_median_max": (
                np.nanpercentile(surface_distance * 1000.0, [50, 100]).tolist()
            ),
            "correlation_penetration_vs_normal_force": depth_force_corr,
        },
        "possible_bias_stability": {
            "probe_force_mean_xyz_n": np.mean(probe_contact, axis=0).tolist(),
            "probe_force_std_xyz_n": np.std(probe_contact, axis=0).tolist(),
            "linear_slope_xyz_n_per_s": slopes.tolist(),
            "tangential_slope_n_per_s": tangent_slope,
            "one_second_tangential_mean_range_n": float(np.ptp(one_second_tangent)),
            "force_direction_angle_deg_median_p95_max": (
                np.percentile(direction_angle_deg, [50, 95, 100]).tolist()
            ),
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = [
        f"BOTA force analysis: {session.name}",
        f"samples={len(wrench)}, duration={duration:.3f} s, rate={rate:.2f} Hz, timing gaps={gaps}",
        f"gravity compensation valid={summary['gravity_compensation_valid_percent']:.2f}%",
        f"saved force frames={len(force_frames)}, samples/frame min/median/max="
        f"{np.min(frame_samples):.0f}/{np.median(frame_samples):.0f}/{np.max(frame_samples):.0f}",
        f"raw |F| [N]: mean={np.mean(raw_norm):.3f}, std={np.std(raw_norm):.3f}, max={np.max(raw_norm):.3f}",
        f"contact |F| [N]: mean={np.mean(contact_norm):.3f}, std={np.std(contact_norm):.3f}, max={np.max(contact_norm):.3f}",
        f"normal [N]: mean={np.mean(normal):.3f}, std={np.std(normal):.3f}, min={np.min(normal):.3f}, max={np.max(normal):.3f}; {percentile_text(normal)}",
        f"tangential [N]: mean={np.mean(tangential):.3f}, std={np.std(tangential):.3f}, min={np.min(tangential):.3f}, max={np.max(tangential):.3f}; {percentile_text(tangential)}",
        f"trajectory frames={np.count_nonzero(valid_traj)}/{len(frame_id)}, BOTA-centroid path={path_length:.4f} m",
        f"phantom depth [mm]: min/median/max="
        f"{np.nanmin(penetration)*1000:.3f}/{np.nanmedian(penetration)*1000:.3f}/{np.nanmax(penetration)*1000:.3f}; "
        f"corr(depth, normal force)={depth_force_corr:+.3f}",
        f"possible tangential bias: mean={np.mean(tangential):.3f} N, "
        f"slope={tangent_slope:+.4f} N/s, 1-s mean range={np.ptp(one_second_tangent):.3f} N",
        f"force direction change [deg]: median/p95/max="
        f"{np.percentile(direction_angle_deg, 50):.2f}/"
        f"{np.percentile(direction_angle_deg, 95):.2f}/"
        f"{np.max(direction_angle_deg):.2f}",
    ]
    report_text = "\n".join(report) + "\n"
    (output / "summary.txt").write_text(report_text)
    print(report_text, end="")
    print(f"Plots and summaries written to: {output}")
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
