#!/usr/bin/env python3
"""Save CameraInfo and depth-to-colour factory extrinsics from both cameras."""

import argparse
from pathlib import Path
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from realsense2_camera_msgs.msg import Extrinsics
from realsense2_camera_msgs.srv import DeviceInfo
from sensor_msgs.msg import CameraInfo
import yaml


SUPPORTED_CAMERAS = ("d415", "d435")


class CalibrationSnapshot(Node):
    def __init__(self, namespace, cameras):
        super().__init__("realsense_factory_calibration_snapshot")
        self.data = {
            "schema_version": 1,
            "camera_namespace": namespace.strip("/"),
            "cameras": {},
        }
        self.cameras = tuple(cameras)
        # Do not use Node._subscriptions here: it is an internal rclpy list.
        self._kept_subscriptions = []
        self._device_clients = {}
        self._device_futures = {}

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        latched_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        root = "/" + namespace.strip("/")
        for camera in self.cameras:
            self.data["cameras"][camera] = {}
            base = f"{root}/{camera}"
            self._device_clients[camera] = self.create_client(
                DeviceInfo, f"{base}/device_info"
            )
            for stream in ("color", "depth"):
                topic = f"{base}/{stream}/camera_info"
                self._kept_subscriptions.append(
                    self.create_subscription(
                        CameraInfo,
                        topic,
                        lambda msg, c=camera, s=stream: self._camera_info(c, s, msg),
                        sensor_qos,
                    )
                )
            self._kept_subscriptions.append(
                self.create_subscription(
                    Extrinsics,
                    f"{base}/extrinsics/depth_to_color",
                    lambda msg, c=camera: self._extrinsics(c, msg),
                    latched_qos,
                )
            )

    def poll_device_info(self):
        for camera, client in self._device_clients.items():
            target = self.data["cameras"][camera]
            if "device" in target:
                continue
            future = self._device_futures.get(camera)
            if future is None:
                if client.service_is_ready():
                    self._device_futures[camera] = client.call_async(
                        DeviceInfo.Request()
                    )
                continue
            if not future.done():
                continue
            response = future.result()
            target["device"] = {
                "name": response.device_name,
                "serial_number": response.serial_number,
                "firmware_version": response.firmware_version,
                "usb_type_descriptor": response.usb_type_descriptor,
                "firmware_update_id": response.firmware_update_id,
                "sensors": response.sensors,
                "physical_port": response.physical_port,
            }

    def _camera_info(self, camera, stream, msg):
        target = self.data["cameras"][camera]
        if stream in target:
            return
        target[stream] = {
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
            "distortion_model": msg.distortion_model,
            "D": [float(value) for value in msg.d],
            "K": [float(value) for value in msg.k],
            "R": [float(value) for value in msg.r],
            "P": [float(value) for value in msg.p],
        }

    def _extrinsics(self, camera, msg):
        target = self.data["cameras"][camera]
        if "depth_to_color" in target:
            return
        target["depth_to_color"] = {
            "rotation_column_major": [float(value) for value in msg.rotation],
            "translation_m": [float(value) for value in msg.translation],
        }

    def complete(self):
        required = {"device", "color", "depth", "depth_to_color"}
        return all(
            required.issubset(self.data["cameras"][camera])
            for camera in self.cameras
        )


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output YAML file")
    parser.add_argument("--namespace", default="realsense")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument(
        "--camera",
        action="append",
        choices=SUPPORTED_CAMERAS,
        dest="cameras",
        help="Camera to snapshot; repeat for both. Defaults to both cameras.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rclpy.init()
    cameras = args.cameras or list(SUPPORTED_CAMERAS)
    node = CalibrationSnapshot(args.namespace, cameras)
    deadline = time.monotonic() + args.timeout
    try:
        while rclpy.ok() and not node.complete() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            node.poll_device_info()
        if not node.complete():
            missing = {
                camera: sorted(
                    {"device", "color", "depth", "depth_to_color"}
                    - set(node.data["cameras"][camera])
                )
                for camera in cameras
            }
            node.get_logger().error(f"Timed out; missing topics: {missing}")
            return 1
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            yaml.safe_dump(node.data, sort_keys=False), encoding="utf-8"
        )
        node.get_logger().info(f"Saved calibration to {args.output}")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
