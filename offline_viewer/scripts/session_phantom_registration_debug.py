#!/usr/bin/env python3
"""Offline RViz debug view for phantom STL/mocap registration from a session."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray


def parse_vec3(value: str) -> list[float]:
    value = value.strip().strip("[]")
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def resolve_path(base_file: Path, value: str) -> Path:
    p = Path(value.strip().strip('"').strip("'"))
    return p if p.is_absolute() else (base_file.parent / p).resolve()


def load_alignment_config(path: Path) -> dict:
    cfg = {
        "stl_path": (path.parent / "../assets/phantom_export/phantom_with_markers.stl").resolve(),
        "stl_scale": 0.001,
        "translation_m": [0.0, 0.0, 0.0],
        "rpy_rad": [0.0, 0.0, 0.0],
    }
    section = ""
    with path.open() as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.endswith(":") and ":" not in line[:-1]:
                section = line[:-1].strip()
                continue
            if section != "phantom_stl_alignment" or ":" not in line:
                continue
            key, value = [part.strip() for part in line.split(":", 1)]
            if key == "stl_path":
                cfg["stl_path"] = resolve_path(path, value)
            elif key == "stl_scale":
                cfg["stl_scale"] = float(value)
            elif key == "translation_m":
                cfg["translation_m"] = parse_vec3(value)
            elif key == "rpy_rad":
                cfg["rpy_rad"] = parse_vec3(value)
    return cfg


def load_digital_markers(path: Path) -> list[tuple[int, list[float]]]:
    out = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            out.append(
                (
                    int(row["index"]),
                    [
                        float(row["x_phantom_meters"]),
                        float(row["y_phantom_meters"]),
                        float(row["z_phantom_meters"]),
                    ],
                )
            )
    return out


def quat_norm(q: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in q))
    if n <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [v / n for v in q]


def quat_mul(a: list[float], b: list[float]) -> list[float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return quat_norm(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_rotate(q: list[float], v: list[float]) -> list[float]:
    x, y, z, w = quat_norm(q)
    uv = [y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]]
    uuv = [y * uv[2] - z * uv[1], z * uv[0] - x * uv[2], x * uv[1] - y * uv[0]]
    return [v[i] + 2.0 * w * uv[i] + 2.0 * uuv[i] for i in range(3)]


def rpy_to_quat(rpy: list[float]) -> list[float]:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return quat_norm(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ]
    )


def transform_point(t: list[float], q: list[float], p: list[float]) -> list[float]:
    r = quat_rotate(q, p)
    return [t[i] + r[i] for i in range(3)]


def mean(rows: list[dict[str, str]], key: str) -> float:
    return sum(float(r[key]) for r in rows) / len(rows)


def load_phantom_pose(session: Path, body_name: str, max_samples: int) -> dict:
    raw = session / "mocap" / "rigid_bodies_raw.csv"
    rows = []
    with raw.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["rigid_body_name"] == body_name and int(row["marker_count"] or "0") > 0:
                rows.append(row)
                if len(rows) >= max_samples:
                    break
    if not rows:
        raise RuntimeError(f"No phantom rigid body '{body_name}' rows found in {raw}")
    return {
        "sample_count": len(rows),
        "marker_count": round(mean(rows, "marker_count")),
        "p": [mean(rows, "x"), mean(rows, "y"), mean(rows, "z")],
        "q": quat_norm([mean(rows, "qx"), mean(rows, "qy"), mean(rows, "qz"), mean(rows, "qw")]),
        "centroid": [
            mean(rows, "marker_centroid_x"),
            mean(rows, "marker_centroid_y"),
            mean(rows, "marker_centroid_z"),
        ],
    }


def point(v: list[float]) -> Point:
    p = Point()
    p.x, p.y, p.z = float(v[0]), float(v[1]), float(v[2])
    return p


def set_pose(marker: Marker, p: list[float], q: list[float] | None = None) -> None:
    marker.pose.position.x = float(p[0])
    marker.pose.position.y = float(p[1])
    marker.pose.position.z = float(p[2])
    q = q or [0.0, 0.0, 0.0, 1.0]
    marker.pose.orientation.x = float(q[0])
    marker.pose.orientation.y = float(q[1])
    marker.pose.orientation.z = float(q[2])
    marker.pose.orientation.w = float(q[3])


def color(marker: Marker, rgba: tuple[float, float, float, float]) -> None:
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = rgba


class OfflinePhantomRegistrationDebug(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("session_phantom_registration_debug")
        self.args = args
        root = Path(__file__).resolve().parents[1]
        self.config = load_alignment_config(args.config)
        self.digital_markers = load_digital_markers(args.digital_markers)
        self.pose = load_phantom_pose(args.session, args.phantom_rigid_body_name, args.max_samples)
        self.alignment_q = rpy_to_quat(self.config["rpy_rad"])
        self.alignment_t = self.config["translation_m"]
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(MarkerArray, args.output_topic, qos)
        self.timer = self.create_timer(1.0, self.publish_debug)
        self.get_logger().info(f"Loaded {self.pose['sample_count']} phantom samples from {args.session}")
        self.get_logger().info(
            f"Session stores marker_count={self.pose['marker_count']} and centroid only, not individual marker positions."
        )
        self.get_logger().info(f"Publishing offline debug markers on {args.output_topic}")
        self.get_logger().info(f"Using STL {self.config['stl_path']}")
        self.publish_debug()

    def publish_debug(self) -> None:
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        marker_id = 0

        def new_marker(marker_type: int, name: str) -> Marker:
            nonlocal marker_id
            m = Marker()
            m.header.frame_id = self.args.frame_id
            m.header.stamp = stamp
            m.ns = f"session_phantom_registration_debug/{name}"
            m.id = marker_id
            marker_id += 1
            m.type = marker_type
            m.action = Marker.ADD
            m.lifetime.sec = 0
            return m

        p_rb = self.pose["p"]
        q_rb = self.pose["q"]
        self.add_axes(arr, new_marker, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 0.18, "mocap_world")
        self.add_axes(arr, new_marker, p_rb, q_rb, 0.10, "phantom_rigid_body")

        mesh = new_marker(Marker.MESH_RESOURCE, "digital_stl")
        mesh.mesh_resource = "file://" + str(self.config["stl_path"])
        mesh.mesh_use_embedded_materials = False
        mesh.scale.x = mesh.scale.y = mesh.scale.z = float(self.config["stl_scale"])
        set_pose(mesh, transform_point(p_rb, q_rb, self.alignment_t), quat_mul(q_rb, self.alignment_q))
        color(mesh, (0.42, 0.52, 0.62, 0.55))
        arr.markers.append(mesh)

        for index, p_stl_m in self.digital_markers:
            p_local = transform_point(self.alignment_t, self.alignment_q, p_stl_m)
            p_global = transform_point(p_rb, q_rb, p_local)
            m = new_marker(Marker.SPHERE, f"digital_marker_{index}")
            set_pose(m, p_global)
            m.scale.x = m.scale.y = m.scale.z = self.args.digital_marker_radius
            color(m, (1.0, 0.15, 0.15, 0.95))
            arr.markers.append(m)
            text = new_marker(Marker.TEXT_VIEW_FACING, f"digital_marker_label_{index}")
            set_pose(text, [p_global[0], p_global[1], p_global[2] + 0.018])
            text.scale.z = 0.018
            text.text = f"D{index}"
            color(text, (1.0, 0.2, 0.2, 1.0))
            arr.markers.append(text)

        centroid = new_marker(Marker.SPHERE, "recorded_mocap_marker_centroid")
        set_pose(centroid, self.pose["centroid"])
        centroid.scale.x = centroid.scale.y = centroid.scale.z = self.args.centroid_radius
        color(centroid, (0.05, 0.85, 1.0, 1.0))
        arr.markers.append(centroid)

        text = new_marker(Marker.TEXT_VIEW_FACING, "recorded_mocap_centroid_label")
        set_pose(text, [self.pose["centroid"][0], self.pose["centroid"][1], self.pose["centroid"][2] + 0.026])
        text.scale.z = 0.018
        text.text = f"recorded mocap marker centroid ({self.pose['marker_count']} markers)"
        color(text, (0.05, 0.85, 1.0, 1.0))
        arr.markers.append(text)

        self.publisher.publish(arr)

    @staticmethod
    def add_axes(arr: MarkerArray, new_marker, p: list[float], q: list[float], length: float, name: str) -> None:
        axes = [
            ([length, 0.0, 0.0], (1.0, 0.05, 0.05, 1.0)),
            ([0.0, length, 0.0], (0.05, 0.85, 0.15, 1.0)),
            ([0.0, 0.0, length], (0.1, 0.35, 1.0, 1.0)),
        ]
        for end_local, rgba in axes:
            m = new_marker(Marker.LINE_LIST, name)
            m.scale.x = 0.006
            color(m, rgba)
            m.points.append(point(p))
            m.points.append(point(transform_point(p, q, end_local)))
            arr.markers.append(m)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--phantom-rigid-body-name", default="2")
    parser.add_argument("--output-topic", default="/offline_viewer/session_phantom_registration_debug")
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--config", default=root / "config" / "phantom_alignment.yaml", type=Path)
    parser.add_argument(
        "--digital-markers",
        default=root / "assets" / "phantom_export" / "phantom_markers.csv",
        type=Path,
    )
    parser.add_argument("--max-samples", default=200, type=int)
    parser.add_argument("--centroid-radius", default=0.018, type=float)
    parser.add_argument("--digital-marker-radius", default=0.011, type=float)
    args = parser.parse_args()

    rclpy.init()
    node = OfflinePhantomRegistrationDebug(args)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
