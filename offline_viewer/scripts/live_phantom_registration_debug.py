#!/usr/bin/env python3
"""Live RViz debug view for phantom STL/mocap registration."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point
from mocap4r2_msgs.msg import RigidBodies
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


def strip_comment(line: str) -> str:
    return line.split("#", 1)[0].strip()


def parse_vec3(value: str) -> list[float]:
    value = value.strip().strip("[]")
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def resolve_path(base_file: Path, value: str) -> Path:
    value = value.strip().strip('"').strip("'")
    p = Path(value)
    if p.is_absolute():
        return p
    return (base_file.parent / p).resolve()


def load_alignment_config(path: Path) -> dict:
    cfg = {
        "stl_path": (path.parent / "../assets/phantom_export/phantom_with_markers.stl").resolve(),
        "stl_scale": 0.001,
        "translation_m": [0.0, 0.0, 0.0],
        "rpy_rad": [0.0, 0.0, 0.0],
    }
    section = None
    with path.open() as f:
        for raw in f:
            line = strip_comment(raw)
            if not line:
                continue
            if line.endswith(":") and ":" not in line[:-1]:
                section = line[:-1].strip()
                continue
            if ":" not in line or section != "phantom_stl_alignment":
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
    ux, uy, uz = x, y, z
    uv = [uy * v[2] - uz * v[1], uz * v[0] - ux * v[2], ux * v[1] - uy * v[0]]
    uuv = [
        uy * uv[2] - uz * uv[1],
        uz * uv[0] - ux * uv[2],
        ux * uv[1] - uy * uv[0],
    ]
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


def point(v: list[float]) -> Point:
    p = Point()
    p.x, p.y, p.z = float(v[0]), float(v[1]), float(v[2])
    return p


class PhantomRegistrationDebug(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("phantom_registration_debug")
        self.args = args
        self.config = load_alignment_config(args.config)
        self.digital_markers = load_digital_markers(args.digital_markers)
        self.alignment_q = rpy_to_quat(self.config["rpy_rad"])
        self.alignment_t = self.config["translation_m"]
        self.publisher = self.create_publisher(MarkerArray, args.output_topic, 10)
        self.subscription = self.create_subscription(
            RigidBodies, args.rigid_bodies_topic, self.on_rigid_bodies, 10
        )
        self.get_logger().info(f"Subscribing to {args.rigid_bodies_topic}")
        self.get_logger().info(f"Publishing debug markers on {args.output_topic}")
        self.get_logger().info(f"Using STL {self.config['stl_path']}")

    def on_rigid_bodies(self, msg: RigidBodies) -> None:
        phantom = None
        for rb in msg.rigidbodies:
            if rb.rigid_body_name == self.args.phantom_rigid_body_name:
                phantom = rb
                break
        if phantom is None:
            return

        frame_id = msg.header.frame_id or self.args.frame_id
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        ns = "phantom_registration_debug"
        marker_id = 0

        def new_marker(marker_type: int, name: str) -> Marker:
            nonlocal marker_id
            m = Marker()
            m.header.frame_id = frame_id
            m.header.stamp = stamp
            m.ns = f"{ns}/{name}"
            m.id = marker_id
            marker_id += 1
            m.type = marker_type
            m.action = Marker.ADD
            m.lifetime.sec = 0
            m.lifetime.nanosec = 300_000_000
            return m

        # Mocap/global frame axes at origin. These are not camera poses; they are
        # the OptiTrack world frame currently used by the mocap stream.
        self.add_axes(arr, new_marker, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 0.18, "mocap_world")

        p_rb = [
            phantom.pose.position.x,
            phantom.pose.position.y,
            phantom.pose.position.z,
        ]
        q_rb = quat_norm(
            [
                phantom.pose.orientation.x,
                phantom.pose.orientation.y,
                phantom.pose.orientation.z,
                phantom.pose.orientation.w,
            ]
        )
        self.add_axes(arr, new_marker, p_rb, q_rb, 0.10, "phantom_rigid_body")

        # STL mesh transformed by phantom pose and configured STL->rigid-body transform.
        mesh = new_marker(Marker.MESH_RESOURCE, "digital_stl")
        mesh.mesh_resource = "file://" + str(self.config["stl_path"])
        mesh.mesh_use_embedded_materials = False
        mesh.scale.x = mesh.scale.y = mesh.scale.z = float(self.config["stl_scale"])
        q_mesh = quat_mul(q_rb, self.alignment_q)
        p_mesh = transform_point(p_rb, q_rb, self.alignment_t)
        set_pose(mesh, p_mesh, q_mesh)
        color(mesh, (0.42, 0.52, 0.62, 0.55))
        arr.markers.append(mesh)

        # Digital markers transformed by configured STL->rigid-body and current phantom pose.
        for index, p_stl_m in self.digital_markers:
            p_local = transform_point(self.alignment_t, self.alignment_q, p_stl_m)
            p_global = transform_point(p_rb, q_rb, p_local)
            m = new_marker(Marker.SPHERE, f"digital_marker_{index}")
            set_pose(m, p_global)
            m.scale.x = m.scale.y = m.scale.z = self.args.digital_marker_radius
            color(m, (1.0, 0.18, 0.18, 0.95))
            arr.markers.append(m)

            text = new_marker(Marker.TEXT_VIEW_FACING, f"digital_marker_label_{index}")
            set_pose(text, [p_global[0], p_global[1], p_global[2] + 0.018])
            text.scale.z = 0.018
            text.text = f"D{index}"
            color(text, (1.0, 0.25, 0.25, 1.0))
            arr.markers.append(text)

        # Live mocap markers from the phantom rigid body.
        for i, marker in enumerate(phantom.markers):
            p = [marker.translation.x, marker.translation.y, marker.translation.z]
            m = new_marker(Marker.SPHERE, f"mocap_marker_{i}")
            set_pose(m, p)
            m.scale.x = m.scale.y = m.scale.z = self.args.mocap_marker_radius
            color(m, (0.05, 0.85, 1.0, 0.95))
            arr.markers.append(m)

            label = marker.marker_name or str(marker.marker_index if marker.marker_index >= 0 else i)
            text = new_marker(Marker.TEXT_VIEW_FACING, f"mocap_marker_label_{i}")
            set_pose(text, [p[0], p[1], p[2] + 0.018])
            text.scale.z = 0.018
            text.text = f"M{label}"
            color(text, (0.1, 0.9, 1.0, 1.0))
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
    parser.add_argument("--rigid-bodies-topic", default="/rigid_bodies")
    parser.add_argument("--output-topic", default="/offline_viewer/phantom_registration_debug")
    parser.add_argument("--phantom-rigid-body-name", default="2")
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--config", default=root / "config" / "phantom_alignment.yaml", type=Path)
    parser.add_argument(
        "--digital-markers",
        default=root / "assets" / "phantom_export" / "phantom_markers.csv",
        type=Path,
    )
    parser.add_argument("--mocap-marker-radius", default=0.014, type=float)
    parser.add_argument("--digital-marker-radius", default=0.011, type=float)
    args = parser.parse_args()

    rclpy.init()
    node = PhantomRegistrationDebug(args)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
