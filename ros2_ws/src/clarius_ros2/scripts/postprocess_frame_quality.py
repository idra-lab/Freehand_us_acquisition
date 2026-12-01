#!/usr/bin/env python3
"""Create an auditable clean-frame manifest after a Clarius recording."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def metrics_from_gray(roi):
    signed = roi.astype(np.int16)
    gradient = (np.mean(np.abs(np.diff(signed, axis=0))) +
                np.mean(np.abs(np.diff(signed, axis=1)))) / 2.0
    return (float(np.mean(roi > 5)), float(np.mean(roi > 20)),
            float(np.mean(roi)), float(np.std(roi)), float(gradient))


def read_image_metrics(path, width, height, encoding):
    if encoding == "rgba8":
        data = path.read_bytes()
        if len(data) != width * height * 4:
            raise ValueError("unexpected RGBA payload size")
        rgba = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
        # Cast files are stored with their declared RGBA channel order. Luma
        # also keeps coloured Doppler/elastography pixels informative.
        rgb = rgba[:, :, :3].astype(np.float32)
        image = np.clip(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] +
                        0.0722 * rgb[:, :, 2], 0, 255).astype(np.uint8)
        roi = image[10:max(10, height - 10), width // 8:7 * width // 8]
        return metrics_from_gray(roi)
    if encoding != "mono8":
        raise ValueError("unsupported encoding: " + encoding)
    with path.open("rb") as stream:
        if stream.readline().strip() != b"P5":
            raise ValueError("not a binary PGM")
        dimensions = stream.readline().split()
        stream.readline()
        data = stream.read()
    if len(dimensions) == 2:
        width, height = map(int, dimensions)
    if len(data) != width * height:
        raise ValueError("unexpected PGM payload size")
    image = np.frombuffer(data, dtype=np.uint8).reshape(height, width)
    roi = image[10:max(10, height - 10), width // 8:7 * width // 8]
    return metrics_from_gray(roi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--margin-s", type=float, default=0.5)
    parser.add_argument("--max-speed-m-s", type=float, default=0.10)
    args = parser.parse_args()
    session = Path(args.session)
    metadata_path = session / "clarius/processed/frame_metadata.csv"
    mocap_path = session / "mocap/rigid_bodies_by_frame.csv"
    with metadata_path.open(newline="") as stream:
        metadata = list(csv.DictReader(stream))
        metadata_fields = list(metadata[0]) if metadata else []

    probe = {}
    if mocap_path.exists():
        with mocap_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["role"] == "probe":
                    probe[int(row["frame_index"])] = row

    records = []
    for row in metadata:
        index = int(row["frame_index"])
        path = session / row["path"]
        try:
            nz5, bright20, mean, std, gradient = read_image_metrics(
                path, int(row["width"]), int(row["height"]), row["encoding"])
            black = (bright20 < 0.005 or gradient < 0.5 or
                     (mean < 3.0 and std < 8.0))
            image_error = ""
        except Exception as exc:
            nz5 = bright20 = mean = std = gradient = 0.0
            black = True
            image_error = str(exc)
        records.append({"index": index, "timestamp_ns": int(row["clarius_timestamp_ns"]),
                        "black": black, "nz5": nz5, "bright20": bright20,
                        "mean": mean, "std": std, "gradient": gradient,
                        "image_error": image_error, "metadata": row})

    black_times = [r["timestamp_ns"] for r in records if r["black"]]
    margin_ns = int(args.margin_s * 1e9)
    for record in records:
        record["near_black"] = any(
            abs(record["timestamp_ns"] - timestamp) <= margin_ns
            for timestamp in black_times)

    previous = None
    for record in records:
        pose = probe.get(record["index"])
        pose_valid = bool(pose and pose.get("pose_valid") == "1")
        speed = None
        if pose_valid:
            current = (int(pose["frame_synchronized_timestamp_ns"]),
                       (float(pose["x"]), float(pose["y"]), float(pose["z"])))
            if previous and current[0] > previous[0]:
                dt = (current[0] - previous[0]) / 1e9
                speed = math.dist(current[1], previous[1]) / dt
            previous = current
        reasons = []
        if record["metadata"].get("dataset_valid", "1") != "1":
            reasons.append("calibration_tare")
        if record["black"]:
            reasons.append("non_informative_image")
        elif record["near_black"]:
            reasons.append("within_black_margin")
        if not pose_valid:
            reasons.append("probe_pose_invalid")
        if speed is not None and speed > args.max_speed_m_s:
            reasons.append("probe_speed")
        record["pose_valid"] = pose_valid
        record["speed"] = speed
        record["reasons"] = reasons
        record["accepted"] = not reasons

    quality_dir = session / "quality_control"
    quality_dir.mkdir(exist_ok=True)
    fields = ["frame_index", "accepted", "rejection_reasons", "non_informative",
              "within_black_margin", "probe_pose_valid", "probe_speed_m_s",
              "nonzero_fraction_gt5", "bright_fraction_gt20", "roi_mean",
              "roi_std", "gradient_mean", "image_error"]
    with (quality_dir / "frame_quality.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({"frame_index": r["index"], "accepted": int(r["accepted"]),
                "rejection_reasons": ";".join(r["reasons"]),
                "non_informative": int(r["black"]),
                "within_black_margin": int(r["near_black"]),
                "probe_pose_valid": int(r["pose_valid"]),
                "probe_speed_m_s": "" if r["speed"] is None else r["speed"],
                "nonzero_fraction_gt5": r["nz5"], "bright_fraction_gt20": r["bright20"],
                "roi_mean": r["mean"], "roi_std": r["std"],
                "gradient_mean": r["gradient"], "image_error": r["image_error"]})
    with (quality_dir / "frame_metadata_clean.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_fields)
        writer.writeheader()
        writer.writerows(r["metadata"] for r in records if r["accepted"])

    summary = {"method": "image_content_black_filter_plus_temporal_margin_and_probe_speed",
               "source_frames": len(records),
               "accepted_frames": sum(r["accepted"] for r in records),
               "rejected_frames": sum(not r["accepted"] for r in records),
               "non_informative_frames": sum(r["black"] for r in records),
               "black_margin_seconds": args.margin_s,
               "max_probe_speed_m_s": args.max_speed_m_s,
               "original_frames_preserved": True,
               "quality_manifest": "quality_control/frame_quality.csv",
               "clean_frame_metadata": "quality_control/frame_metadata_clean.csv"}
    with (quality_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    from contact_labels import update_session
    update_session(session)
    print((quality_dir / "summary.json").read_text())


if __name__ == "__main__":
    main()
