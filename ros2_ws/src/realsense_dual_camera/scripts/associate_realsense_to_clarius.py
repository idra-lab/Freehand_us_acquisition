#!/usr/bin/env python3
"""Associate every Clarius frame with the nearest raw RealSense frames."""

import argparse
from bisect import bisect_left
import csv
import json
import statistics
from pathlib import Path
import sys
import time
from tqdm import tqdm
import yaml

from rclpy.serialization import deserialize_message
import rosbag2_py
from rosidl_runtime_py.utilities import get_message


STREAMS = (
    ("d415", "color", "image_raw"),
    ("d415", "depth", "image_rect_raw"),
    ("d435", "color", "image_raw"),
    ("d435", "depth", "image_rect_raw"),
)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--namespace", default="realsense")
    parser.add_argument(
        "--camera", action="append", choices=("d415", "d435"), dest="cameras"
    )
    parser.add_argument("--tolerance-ms", type=float, default=25.0)
    parser.add_argument("--rate-aware", action="store_true", help="Use at least half the measured stream period plus 1 ms; not hardware synchronization")
    parser.add_argument("--output", type=Path, help="Write derived associations outside the source session")
    parser.add_argument("--wait-for-session", type=float, default=0.0)
    return parser.parse_args(argv)


def wait_for_clarius(session, timeout):
    mapping = session / "synchronization" / "frame_time_mapping.csv"
    completed = session / "session.json"
    deadline = time.monotonic() + timeout
    while timeout > 0.0 and (not mapping.is_file() or not completed.is_file()):
        if time.monotonic() >= deadline:
            break
        time.sleep(0.25)
    if not mapping.is_file():
        raise FileNotFoundError(f"Missing Clarius time mapping: {mapping}")
    return mapping


def read_clarius_frames(mapping_path):
    frames = []
    with mapping_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            frames.append(
                {
                    "frame_index": int(row["frame_index"]),
                    "timestamp_ns": int(row["association_timestamp_ns"]),
                    "dataset_valid": int(row["dataset_valid"]),
                    "clock_mapping_valid": int(row["clock_mapping_valid"]),
                }
            )
    return frames


def read_camera_frames(bag_path, namespace, cameras):
    namespace = namespace.strip("/")
    topic_to_key = {
        f"/{namespace}/{camera}/{stream}/{topic}": f"{camera}_{stream}"
        for camera, stream, topic in STREAMS
        if camera in cameras
    }
    frames = {key: [] for key in topic_to_key.values()}
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topic_types = {
        item.name: item.type for item in reader.get_all_topics_and_types()
    }
    message_types = {
        topic: get_message(topic_types[topic])
        for topic in topic_to_key
        if topic in topic_types
    }
    missing = sorted(set(topic_to_key) - set(message_types))
    if missing:
        raise RuntimeError(f"Missing RealSense image topics in bag: {missing}")

    reader.set_filter(rosbag2_py.StorageFilter(topics=list(message_types)))
    counters = {key: 0 for key in frames}
    metadata = yaml.safe_load((Path(bag_path) / 'metadata.yaml').read_text())
    total = sum(item['message_count'] for item in
                metadata['rosbag2_bagfile_information']['topics_with_message_count']
                if item['topic_metadata']['name'] in message_types)
    with tqdm(total=total, desc='Scanning camera frames', unit='frame',
              dynamic_ncols=True, mininterval=1.0) as progress:
        while reader.has_next():
            topic, data, bag_timestamp_ns = reader.read_next()
            if topic not in message_types:
                continue
            message = deserialize_message(data, message_types[topic])
            timestamp_ns = (
                int(message.header.stamp.sec) * 1_000_000_000
                + int(message.header.stamp.nanosec)
            )
            if timestamp_ns <= 0:
                timestamp_ns = int(bag_timestamp_ns)
            key = topic_to_key[topic]
            frames[key].append(
                (
                    timestamp_ns,
                    counters[key],
                    int(bag_timestamp_ns),
                    message.header.frame_id,
                    int(message.width),
                    int(message.height),
                    message.encoding,
                )
            )
            counters[key] += 1
            progress.update(1)
    for values in frames.values():
        values.sort(key=lambda item: item[0])
    return frames


def nearest(values, timestamp_ns):
    if not values:
        return None
    position = bisect_left(values, timestamp_ns, key=lambda item: item[0])
    candidates = []
    if position < len(values):
        candidates.append(values[position])
    if position:
        candidates.append(values[position - 1])
    return min(candidates, key=lambda item: abs(item[0] - timestamp_ns))


def stream_timing(camera_frames, tolerance_ms, rate_aware=False):
    result = {}
    for key, frames in camera_frames.items():
        intervals = [(b[0]-a[0])/1e6 for a,b in zip(frames, frames[1:]) if b[0]>a[0]]
        period = statistics.median(intervals) if intervals else None
        result[key] = dict(frames=len(frames), measured_fps=1000/period if period else None,
            median_period_ms=period, max_gap_ms=max(intervals) if intervals else None,
            tolerance_ms=max(tolerance_ms, period/2+1) if rate_aware and period else tolerance_ms)
    return result


def write_associations(session, us_frames, camera_frames, tolerance_ms, output=None, rate_aware=False):
    output = output or session / "synchronization" / "realsense_by_frame.csv"
    timing = stream_timing(camera_frames, tolerance_ms, rate_aware)
    keys = tuple(camera_frames)
    cameras = tuple(dict.fromkeys(key.split("_", 1)[0] for key in keys))
    columns = [
        "frame_index",
        "frame_synchronized_timestamp_ns",
        "dataset_valid",
        "clarius_clock_mapping_valid",
    ]
    for key in keys:
        columns.extend(
            [
                f"{key}_index",
                f"{key}_timestamp_ns",
                f"{key}_bag_timestamp_ns",
                f"{key}_dt_ms",
                f"{key}_association_valid",
                f"{key}_frame_id",
                f"{key}_width",
                f"{key}_height",
                f"{key}_encoding",
            ]
        )
    for camera in cameras:
        columns.append(f"{camera}_color_to_depth_dt_ms")

    def add_match(row, key, match, us_timestamp_ns):
        if match is None:
            row[f"{key}_association_valid"] = 0
            return
        camera_ns, index, bag_ns, frame_id, width, height, encoding = match
        delta_ms = (camera_ns - us_timestamp_ns) / 1.0e6
        row.update(
            {
                f"{key}_index": index,
                f"{key}_timestamp_ns": camera_ns,
                f"{key}_bag_timestamp_ns": bag_ns,
                f"{key}_dt_ms": f"{delta_ms:.6f}",
                f"{key}_association_valid": int(abs(delta_ms) <= timing[key]["tolerance_ms"]),
                f"{key}_frame_id": frame_id,
                f"{key}_width": width,
                f"{key}_height": height,
                f"{key}_encoding": encoding,
            }
        )

    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for us_frame in us_frames:
            timestamp_ns = us_frame["timestamp_ns"]
            row = {
                "frame_index": us_frame["frame_index"],
                "frame_synchronized_timestamp_ns": timestamp_ns,
                "dataset_valid": us_frame["dataset_valid"],
                "clarius_clock_mapping_valid": us_frame["clock_mapping_valid"],
            }
            for camera in cameras:
                depth_key = f"{camera}_depth"
                color_key = f"{camera}_color"
                depth_match = nearest(camera_frames[depth_key], timestamp_ns)
                add_match(row, depth_key, depth_match, timestamp_ns)
                color_target_ns = depth_match[0] if depth_match else timestamp_ns
                color_match = nearest(camera_frames[color_key], color_target_ns)
                add_match(row, color_key, color_match, timestamp_ns)
                if depth_match and color_match:
                    color_to_depth_ms = (
                        color_match[0] - depth_match[0]
                    ) / 1.0e6
                    row[f"{camera}_color_to_depth_dt_ms"] = (
                        f"{color_to_depth_ms:.6f}"
                    )
                    row[f"{color_key}_association_valid"] = int(
                        row[f"{color_key}_association_valid"] == 1
                        and abs(color_to_depth_ms) <= min(timing[color_key]["tolerance_ms"], timing[depth_key]["tolerance_ms"])
                    )
            writer.writerow(row)
    output.with_suffix('.timing.json').write_text(json.dumps(dict(
        policy='rate_aware' if rate_aware else 'fixed', streams=timing,
        timestamp_policy='Original ROS image header timestamps; no clock offset applied',
        limitation='Nearest-frame association, not simultaneous hardware capture'), indent=2)+'\n')
    return output


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cameras = tuple(args.cameras or ("d415", "d435"))
    session = args.session.resolve()
    mapping = wait_for_clarius(session, args.wait_for_session)
    bag_path = session / "realsense" / "raw_bag"
    if not (bag_path / "metadata.yaml").is_file():
        raise FileNotFoundError(f"Missing completed RealSense bag: {bag_path}")
    us_frames = read_clarius_frames(mapping)
    camera_frames = read_camera_frames(bag_path, args.namespace, cameras)
    output = write_associations(
        session, us_frames, camera_frames, args.tolerance_ms, args.output, args.rate_aware
    )
    print(f"Saved {len(us_frames)} camera/ultrasound associations to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
