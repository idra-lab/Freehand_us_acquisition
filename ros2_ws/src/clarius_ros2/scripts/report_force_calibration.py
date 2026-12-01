#!/usr/bin/env python3
"""Report normal and tangential unloaded-force residuals after operator tare."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def receive_times(rows):
    return np.array([
        int(row["ros_receive_sec"]) + int(row["ros_receive_nanosec"]) * 1e-9
        for row in rows
    ])


def probe_motion(session):
    manifest = json.loads((session / "session.json").read_text())
    roles = manifest.get("mocap_rigid_body_names", {})
    probe = str(roles.get("probe", ""))
    excluded = {str(roles.get("robot_base", "")),
                str(roles.get("phantom", ""))}
    mocap = read_csv(session / "mocap" / "rigid_bodies_raw.csv")
    available = sorted({row["rigid_body_name"] for row in mocap})
    if probe not in available:
        candidates = [body for body in available if body not in excluded]
        if not candidates:
            raise RuntimeError(f"probe rigid body not found; available={available}")
        probe = candidates[0]
    mocap = [row for row in mocap if row["rigid_body_name"] == probe]
    if len(mocap) < 2:
        raise RuntimeError("at least two probe mocap samples are required")

    times = receive_times(mocap)
    position = np.array([[float(row[a]) for a in ("x", "y", "z")]
                         for row in mocap])
    quaternion = np.array([[float(row[f"q{a}"]) for a in "xyzw"]
                           for row in mocap])
    quaternion /= np.linalg.norm(quaternion, axis=1)[:, None]
    dt = np.diff(times)
    usable_dt = dt > 0.0
    linear = np.full(len(mocap), np.inf)
    angular = np.full(len(mocap), np.inf)
    linear[1:][usable_dt] = (
        np.linalg.norm(np.diff(position, axis=0)[usable_dt], axis=1) /
        dt[usable_dt]
    )
    dots = np.abs(np.sum(quaternion[:-1] * quaternion[1:], axis=1))
    angles = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
    angular[1:][usable_dt] = np.degrees(angles[usable_dt]) / dt[usable_dt]

    return times, linear, angular, probe


def stationary_at(query_times, motion_times, linear, angular):
    index = np.searchsorted(motion_times, query_times)
    index = np.clip(index, 1, len(motion_times) - 1)
    choose_previous = ((query_times - motion_times[index - 1]) <
                       (motion_times[index] - query_times))
    index -= choose_previous.astype(int)
    return ((linear[index] < 0.02) & (angular[index] < 10.0) &
            (np.abs(query_times - motion_times[index]) < 0.03))


def us_frame_force_rows(wrench, session, motion):
    mapping_path = session / "synchronization" / "frame_time_mapping.csv"
    if not mapping_path.exists():
        raise RuntimeError(f"missing {mapping_path}")
    mapping = read_csv(mapping_path)
    mapping = [row for row in mapping if row.get("dataset_valid", "1") == "1"]
    force_times_ns = np.array([
        int(row["ros_receive_sec"]) * 1_000_000_000 +
        int(row["ros_receive_nanosec"]) for row in wrench
    ], dtype=np.int64)
    normal = np.array([float(row["probe_normal_force_signed_n"])
                       for row in wrench])
    tangent = np.array([float(row["probe_tangential_force_n"])
                        for row in wrench])
    frame_times_ns = np.array([int(row["association_timestamp_ns"])
                               for row in mapping], dtype=np.int64)
    stationary = stationary_at(frame_times_ns * 1e-9, *motion[:3])
    output = []
    half_window_ns = 10_000_000
    for source, frame_time_ns, is_stationary in zip(
            mapping, frame_times_ns, stationary):
        begin = int(np.searchsorted(force_times_ns,
                                    frame_time_ns - half_window_ns, "left"))
        end = int(np.searchsorted(force_times_ns,
                                  frame_time_ns + half_window_ns, "right"))
        if begin == end:
            continue
        fn = normal[begin:end]
        ft = tangent[begin:end]
        output.append({
            "frame_index": int(source["frame_index"]),
            "association_timestamp_ns": int(frame_time_ns),
            "window_start_ns": int(frame_time_ns - half_window_ns),
            "window_end_ns": int(frame_time_ns + half_window_ns),
            "sample_count": int(end - begin),
            "probe_stationary": int(is_stationary),
            "normal_mean_n": float(np.mean(fn)),
            "normal_std_n": float(np.std(fn)),
            "normal_abs_mean_n": float(np.mean(np.abs(fn))),
            "tangential_mean_n": float(np.mean(ft)),
        })
    return output


def metrics(rows, scope):
    normal = np.array([float(row["probe_normal_force_signed_n"])
                       for row in rows])
    tangent = np.array([float(row["probe_tangential_force_n"])
                        for row in rows])
    absolute_normal = np.abs(normal)
    return {
        "scope": scope,
        "sample_count": len(rows),
        "normal_mean_n": float(np.mean(normal)),
        "normal_std_n": float(np.std(normal, ddof=1)),
        "normal_abs_mean_n": float(np.mean(absolute_normal)),
        "normal_abs_p95_n": float(np.percentile(absolute_normal, 95)),
        "normal_abs_max_n": float(np.max(absolute_normal)),
        "tangential_mean_n": float(np.mean(tangent)),
        "tangential_p95_n": float(np.percentile(tangent, 95)),
        "tangential_max_n": float(np.max(tangent)),
    }


def frame_metrics(rows, scope):
    normal = np.array([row["normal_mean_n"] for row in rows])
    tangent = np.array([row["tangential_mean_n"] for row in rows])
    window_std = np.array([row["normal_std_n"] for row in rows])
    counts = np.array([row["sample_count"] for row in rows])
    absolute_normal = np.abs(normal)
    return {
        "scope": scope,
        "sample_count": len(rows),
        "normal_mean_n": float(np.mean(normal)),
        "normal_std_n": float(np.std(normal, ddof=1)),
        "normal_abs_mean_n": float(np.mean(absolute_normal)),
        "normal_abs_p95_n": float(np.percentile(absolute_normal, 95)),
        "normal_abs_max_n": float(np.max(absolute_normal)),
        "tangential_mean_n": float(np.mean(tangent)),
        "tangential_p95_n": float(np.percentile(tangent, 95)),
        "tangential_max_n": float(np.max(tangent)),
        "window_normal_std_mean_n": float(np.mean(window_std)),
        "window_normal_std_p95_n": float(np.percentile(window_std, 95)),
        "window_sample_count_mean": float(np.mean(counts)),
        "window_sample_count_min": int(np.min(counts)),
        "window_sample_count_max": int(np.max(counts)),
    }


def print_report(report, frame_report, probe, output, frame_output):
    print("\nBOTA operator calibration report (physical payload model; no Matrix A)")
    print(f"Probe rigid body: {probe}")
    print("scope       samples   FN mean   FN std  |FN| mean  |FN| P95  |FN| max"
          "   FT mean   FT P95   FT max")
    for row in report:
        print(f"{row['scope']:<11} {row['sample_count']:>7d} "
              f"{row['normal_mean_n']:>9.3f} {row['normal_std_n']:>8.3f} "
              f"{row['normal_abs_mean_n']:>10.3f} "
              f"{row['normal_abs_p95_n']:>9.3f} "
              f"{row['normal_abs_max_n']:>9.3f} "
              f"{row['tangential_mean_n']:>9.3f} "
              f"{row['tangential_p95_n']:>8.3f} "
              f"{row['tangential_max_n']:>8.3f}")
    print("\nPer-US-frame force (valid BOTA samples in t_US +/- 10 ms)")
    print("scope             frames   FN mean   FN std  |FN| mean  |FN| P95"
          "  sigmaN mean  sigmaN P95  BOTA/frame")
    for row in frame_report:
        print(f"{row['scope']:<17} {row['sample_count']:>6d} "
              f"{row['normal_mean_n']:>9.3f} {row['normal_std_n']:>8.3f} "
              f"{row['normal_abs_mean_n']:>10.3f} "
              f"{row['normal_abs_p95_n']:>9.3f} "
              f"{row['window_normal_std_mean_n']:>12.3f} "
              f"{row['window_normal_std_p95_n']:>11.3f} "
              f"{row['window_sample_count_mean']:>10.1f}")
    print("Units: N. Stationary thresholds: 0.02 m/s, 10 deg/s, 30 ms.")
    print(f"Saved summary: {output}")
    print(f"Saved per frame: {frame_output}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    session = args.session.resolve()
    wrench_path = session / "force_sensor" / "wrench.csv"
    tare_path = session / "force_sensor" / "recording_tare.yaml"
    if not wrench_path.exists():
        raise SystemExit(f"missing {wrench_path}")
    if not tare_path.exists():
        raise SystemExit("force report requires recording_tare.yaml")
    valid = [row for row in read_csv(wrench_path)
             if row["gravity_compensation_valid"] == "1"]
    if len(valid) < 2:
        raise SystemExit("force report requires at least two valid force samples")
    motion = probe_motion(session)
    stationary = stationary_at(receive_times(valid), *motion[:3])
    probe = motion[3]
    stationary_rows = [row for row, keep in zip(valid, stationary) if keep]
    if len(stationary_rows) < 2:
        raise SystemExit("force report found fewer than two stationary samples")
    report = [metrics(valid, "all_valid"),
              metrics(stationary_rows, "stationary")]
    per_frame = us_frame_force_rows(valid, session, motion)
    stationary_frames = [row for row in per_frame if row["probe_stationary"]]
    if len(per_frame) < 2 or len(stationary_frames) < 2:
        raise SystemExit("force report found too few synchronized US frames")
    frame_report = [frame_metrics(per_frame, "us_frames_all"),
                    frame_metrics(stationary_frames, "us_frames_still")]
    output = session / "force_sensor" / "force_calibration_report.csv"
    fields = list(report[0]) + [
        "window_normal_std_mean_n", "window_normal_std_p95_n",
        "window_sample_count_mean", "window_sample_count_min",
        "window_sample_count_max",
    ]
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report + frame_report)
    frame_output = session / "force_sensor" / "force_by_us_frame_report.csv"
    with frame_output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_frame[0]))
        writer.writeheader()
        writer.writerows(per_frame)
    print_report(report, frame_report, probe, output, frame_output)


if __name__ == "__main__":
    main()
