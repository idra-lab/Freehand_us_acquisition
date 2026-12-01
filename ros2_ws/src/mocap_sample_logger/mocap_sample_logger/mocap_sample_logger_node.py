#!/usr/bin/env python3
"""OptiTrack rigid-body sample logger.

This node is passive. It subscribes to mocap4r2 /rigid_bodies and saves one
100 distinct complete samples automatically (capture_samples=0 enables ENTER). The CSV is reset
when the node starts.
"""

from __future__ import annotations

import csv
import json
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import rclpy
from mocap4r2_msgs.msg import RigidBodies, RigidBody
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException


CSV_FIELDS = [
    "timestamp",
    "mocap_stamp_sec",
    "mocap_stamp_nanosec",
    "mocap_frame_number",
    "probe_rigid_body_name",
    "probe_x",
    "probe_y",
    "probe_z",
    "probe_qx",
    "probe_qy",
    "probe_qz",
    "probe_qw",
    "probe_marker_count",
    "probe_marker_centroid_x",
    "probe_marker_centroid_y",
    "probe_marker_centroid_z",
    "probe_markers_json",
    "robot_base_rigid_body_name",
    "robot_base_x",
    "robot_base_y",
    "robot_base_z",
    "robot_base_qx",
    "robot_base_qy",
    "robot_base_qz",
    "robot_base_qw",
    "robot_base_marker_count",
    "robot_base_marker_centroid_x",
    "robot_base_marker_centroid_y",
    "robot_base_marker_centroid_z",
    "robot_base_markers_json",
    "phantom_rigid_body_name",
    "phantom_x",
    "phantom_y",
    "phantom_z",
    "phantom_qx",
    "phantom_qy",
    "phantom_qz",
    "phantom_qw",
    "phantom_marker_count",
    "phantom_marker_centroid_x",
    "phantom_marker_centroid_y",
    "phantom_marker_centroid_z",
    "phantom_markers_json",
    "d415_rigid_body_name",
    "d415_x",
    "d415_y",
    "d415_z",
    "d415_qx",
    "d415_qy",
    "d415_qz",
    "d415_qw",
    "d415_marker_count",
    "d415_marker_centroid_x",
    "d415_marker_centroid_y",
    "d415_marker_centroid_z",
    "d415_markers_json",
    "d435_rigid_body_name",
    "d435_x",
    "d435_y",
    "d435_z",
    "d435_qx",
    "d435_qy",
    "d435_qz",
    "d435_qw",
    "d435_marker_count",
    "d435_marker_centroid_x",
    "d435_marker_centroid_y",
    "d435_marker_centroid_z",
    "d435_markers_json",
]


class MocapSampleLogger(Node):
    """Read-only logger for selected OptiTrack rigid bodies."""

    def __init__(self) -> None:
        super().__init__("mocap_sample_logger")

        self.declare_parameter("rigid_bodies_topic", "/rigid_bodies")
        rigid_body_id_descriptor = ParameterDescriptor(dynamic_typing=True)
        self.declare_parameter(
            "probe_rigid_body_name", "2", rigid_body_id_descriptor
        )
        self.declare_parameter(
            "robot_base_rigid_body_name", "", rigid_body_id_descriptor
        )
        self.declare_parameter(
            "phantom_rigid_body_name", "1", rigid_body_id_descriptor
        )
        self.declare_parameter(
            "d415_rigid_body_name", "", rigid_body_id_descriptor
        )
        self.declare_parameter(
            "d435_rigid_body_name", "", rigid_body_id_descriptor
        )
        self.declare_parameter("camera_mapping_path", str(Path(__file__).resolve().parents[4] / "calibration" / "cameras" / "optitrack_camera_mapping.json"))
        self.declare_parameter("csv_path", "optitrack_rigid_body_samples.csv")
        self.declare_parameter("append_csv", False)
        self.declare_parameter("capture_samples", 100) # 0 keeps manual ENTER mode.

        self.rigid_bodies_topic = str(
            self.get_parameter("rigid_bodies_topic").value
        )
        self.probe_rigid_body_name = str(
            self.get_parameter("probe_rigid_body_name").value
        )
        self.robot_base_rigid_body_name = str(
            self.get_parameter("robot_base_rigid_body_name").value
        )
        self.phantom_rigid_body_name = str(
            self.get_parameter("phantom_rigid_body_name").value
        )
        self.d415_rigid_body_name = str(
            self.get_parameter("d415_rigid_body_name").value
        )
        self.d435_rigid_body_name = str(
            self.get_parameter("d435_rigid_body_name").value
        )
        # Persist the explicit model-to-streaming-ID association for the viewer.
        mapping_path = Path(str(self.get_parameter("camera_mapping_path").value)).expanduser()
        updates = {k: getattr(self, k + "_rigid_body_name") for k in ("d435", "d415") if getattr(self, k + "_rigid_body_name")}
        if updates:
            mapping = json.loads(mapping_path.read_text()) if mapping_path.exists() else {"schema_version": 1}
            mapping.update(updates)
            ids = [mapping[k] for k in ("d435", "d415") if mapping.get(k)]
            if len(ids) != len(set(ids)):
                raise ValueError("Camera IDs conflict: specify both d435_rigid_body_name and d415_rigid_body_name when swapping IDs")
            mapping_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = mapping_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(mapping, indent=2) + "\n")
            temporary.replace(mapping_path)
            self.get_logger().info(f"Camera mapping saved: {mapping_path}")
        self.csv_path = Path(str(self.get_parameter("csv_path").value)).expanduser()
        self.append_csv = bool(self.get_parameter("append_csv").value)

        self.capture_samples = int(self.get_parameter("capture_samples").value)
        if self.capture_samples < 0:
            raise ValueError("capture_samples must be >= 0")
        self._saved_samples = 0
        self._last_saved_stamp = None
        self.csv_fields = [field for field in CSV_FIELDS if not any(
            field.startswith(prefix + "_") and not getattr(self, prefix + "_rigid_body_name")
            for prefix in ("robot_base", "d415", "d435")
        )]
        self._latest_rigid_bodies: Optional[RigidBodies] = None
        self._lock = threading.Lock()

        self.create_subscription(
            RigidBodies,
            self.rigid_bodies_topic,
            self._on_rigid_bodies,
            10,
        )

        self._initialize_csv()

        self.get_logger().info(
            "Keep phantom and probe still with all markers visible. Automatic capture_samples=100; use 0 for manual ENTER mode."
        )
        self.get_logger().info(f"rigid_bodies_topic: {self.rigid_bodies_topic}")
        self.get_logger().info(f"probe_rigid_body_name: {self.probe_rigid_body_name}")
        self.get_logger().info(
            f"robot_base_rigid_body_name: {self.robot_base_rigid_body_name}"
        )
        self.get_logger().info(
            f"phantom_rigid_body_name: {self.phantom_rigid_body_name}"
        )
        self.get_logger().info(f"d415_rigid_body_name: {self.d415_rigid_body_name}")
        self.get_logger().info(f"d435_rigid_body_name: {self.d435_rigid_body_name}")
        self.get_logger().info(f"csv_path: {self.csv_path}")
        self.get_logger().info(
            "csv mode: append existing file"
            if self.append_csv
            else "csv mode: overwrite file and start from zero"
        )

    def _on_rigid_bodies(self, msg: RigidBodies) -> None:
        with self._lock:
            self._latest_rigid_bodies = msg
        if self.capture_samples and self._saved_samples < self.capture_samples:
            if self.save_current_sample() and self._saved_samples >= self.capture_samples:
                self.get_logger().info("Capture complete; you can run the multi-frame fitting command.")
                rclpy.shutdown()

    def save_current_sample(self) -> bool:
        with self._lock:
            msg = self._latest_rigid_bodies

        if msg is None:
            self.get_logger().warning(
                f"No {self.rigid_bodies_topic} message received yet. Sample not saved."
            )
            return False

        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self._last_saved_stamp:
            return False
        probe_rb = self._find_rigid_body(msg, self.probe_rigid_body_name)
        robot_base_rb = self._find_rigid_body(msg, self.robot_base_rigid_body_name)
        phantom_rb = self._find_rigid_body(msg, self.phantom_rigid_body_name)
        d415_rb = self._find_rigid_body(msg, self.d415_rigid_body_name)
        d435_rb = self._find_rigid_body(msg, self.d435_rigid_body_name)

        missing = []
        if probe_rb is None:
            missing.append(self.probe_rigid_body_name)
        if self.robot_base_rigid_body_name and robot_base_rb is None:
            missing.append(self.robot_base_rigid_body_name)
        if phantom_rb is None:
            missing.append(self.phantom_rigid_body_name)
        if self.d415_rigid_body_name and d415_rb is None:
            missing.append(self.d415_rigid_body_name)
        if self.d435_rigid_body_name and d435_rb is None:
            missing.append(self.d435_rigid_body_name)
        if missing:
            available = [rb.rigid_body_name for rb in msg.rigidbodies]
            self.get_logger().warning(
                f"Missing rigid body name(s) {missing}. Available rigid bodies: {available}. "
                "Sample not saved."
            )
            return False

        if self.capture_samples and (len(probe_rb.markers) != 6 or len(phantom_rb.markers) != 4):
            return False  # Only complete probe + phantom observations count toward automatic capture.
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "mocap_stamp_sec": int(msg.header.stamp.sec),
            "mocap_stamp_nanosec": int(msg.header.stamp.nanosec),
            "mocap_frame_number": int(msg.frame_number),
            **self._rigid_body_fields("probe", probe_rb),
            **self._rigid_body_fields("robot_base", robot_base_rb),
            **self._rigid_body_fields("phantom", phantom_rb),
            **self._rigid_body_fields("d415", d415_rb),
            **self._rigid_body_fields("d435", d435_rb),
        }

        try:
            sample_number = self._append_row(row)
        except RuntimeError as exc:
            self.get_logger().error(str(exc))
            return False

        self._last_saved_stamp = stamp
        self._saved_samples += 1
        self.get_logger().info(
            f"Saved OptiTrack sample #{sample_number} to {self.csv_path.resolve()}"
        )
        return True

    @staticmethod
    def _find_rigid_body(msg: RigidBodies, rigid_body_name: str) -> Optional[RigidBody]:
        if not rigid_body_name:
            return None
        for rigid_body in msg.rigidbodies:
            if rigid_body.rigid_body_name == rigid_body_name:
                return rigid_body
        return None

    @staticmethod
    def _marker_centroid(rigid_body: RigidBody) -> tuple[int, float, float, float]:
        marker_count = len(rigid_body.markers)
        if marker_count == 0:
            return 0, float("nan"), float("nan"), float("nan")

        x = sum(marker.translation.x for marker in rigid_body.markers) / marker_count
        y = sum(marker.translation.y for marker in rigid_body.markers) / marker_count
        z = sum(marker.translation.z for marker in rigid_body.markers) / marker_count
        return marker_count, float(x), float(y), float(z)

    @staticmethod
    def _markers_json(rigid_body: RigidBody) -> str:
        markers = [
            {
                "id_type": int(marker.id_type),
                "marker_index": int(marker.marker_index),
                "marker_name": str(marker.marker_name),
                "x": float(marker.translation.x),
                "y": float(marker.translation.y),
                "z": float(marker.translation.z),
            }
            for marker in rigid_body.markers
        ]
        return json.dumps(markers, separators=(",", ":"))

    @classmethod
    def _rigid_body_fields(cls, prefix: str, rigid_body: RigidBody) -> dict[str, object]:
        if rigid_body is None:
            return {}
        pose = rigid_body.pose
        marker_count, centroid_x, centroid_y, centroid_z = cls._marker_centroid(
            rigid_body
        )
        return {
            f"{prefix}_rigid_body_name": rigid_body.rigid_body_name,
            f"{prefix}_x": float(pose.position.x),
            f"{prefix}_y": float(pose.position.y),
            f"{prefix}_z": float(pose.position.z),
            f"{prefix}_qx": float(pose.orientation.x),
            f"{prefix}_qy": float(pose.orientation.y),
            f"{prefix}_qz": float(pose.orientation.z),
            f"{prefix}_qw": float(pose.orientation.w),
            f"{prefix}_marker_count": int(marker_count),
            f"{prefix}_marker_centroid_x": centroid_x,
            f"{prefix}_marker_centroid_y": centroid_y,
            f"{prefix}_marker_centroid_z": centroid_z,
            f"{prefix}_markers_json": cls._markers_json(rigid_body),
        }

    def _append_row(self, row: dict[str, object]) -> int:
        with self.csv_path.open("a", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.csv_fields)
            writer.writerow(row)

        return self._sample_count()

    def _initialize_csv(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if self.append_csv and self.csv_path.exists():
            self._validate_existing_csv_header()
            return

        with self.csv_path.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.csv_fields)
            writer.writeheader()

    def _sample_count(self) -> int:
        if not self.csv_path.exists():
            return 0
        with self.csv_path.open("r", newline="") as csv_file:
            return max(sum(1 for _ in csv_file) - 1, 0)

    def _validate_existing_csv_header(self) -> None:
        with self.csv_path.open("r", newline="") as csv_file:
            reader = csv.reader(csv_file)
            header = next(reader, [])
        if header != self.csv_fields:
            raise RuntimeError(
                f"Existing CSV header in {self.csv_path} does not match the current "
                "enabled rigid-body schema. Use a new "
                "csv_path or migrate the old file before appending more samples."
            )


def terminal_input_loop(node: MocapSampleLogger) -> None:
    print("Press ENTER to save an OptiTrack sample. Type q then ENTER to quit.")

    while rclpy.ok():
        try:
            user_input = input()
        except EOFError:
            node.get_logger().info("Terminal input closed; shutting down.")
            rclpy.shutdown()
            return
        except KeyboardInterrupt:
            node.get_logger().info("Keyboard interrupt; shutting down.")
            rclpy.shutdown()
            return

        if user_input.strip().lower() == "q":
            node.get_logger().info("Quit requested; shutting down.")
            rclpy.shutdown()
            return

        node.save_current_sample()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node = MocapSampleLogger()

    input_thread = threading.Thread(
        target=terminal_input_loop, args=(node,), daemon=True
    )
    if node.capture_samples == 0:
        input_thread.start()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard interrupt; shutting down.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if input_thread.is_alive():
            input_thread.join(timeout=0.2)


if __name__ == "__main__":
    main(sys.argv)
