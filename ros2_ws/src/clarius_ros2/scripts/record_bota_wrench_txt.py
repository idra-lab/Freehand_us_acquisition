#!/usr/bin/env python3

import argparse
from pathlib import Path

import rclpy
from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node


class WrenchRecorder(Node):
    def __init__(self, args):
        super().__init__("record_bota_wrench_txt")
        self.args = args
        self.samples = []
        self.subscription = self.create_subscription(
            WrenchStamped, args.topic, self.wrench_callback, 50
        )

    def wrench_callback(self, msg):
        self.samples.append(msg)


def parse_args():
    parser = argparse.ArgumentParser(description="Record WrenchStamped samples to text.")
    parser.add_argument(
        "--topic",
        default="/bus0/ft_sensor0/ft_sensor_readings/wrench",
        help="WrenchStamped topic to record.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("~/bota_wrench.txt").expanduser(),
        help="Output text/CSV file.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Recording duration in seconds.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = WrenchRecorder(args)
    start = node.get_clock().now()

    node.get_logger().info(
        f"Recording {args.topic} for {args.duration:.1f} s to {args.output}"
    )
    while rclpy.ok() and (node.get_clock().now() - start).nanoseconds < args.duration * 1e9:
        rclpy.spin_once(node, timeout_sec=0.05)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        out.write("stamp_sec,stamp_nanosec,frame_id,fx,fy,fz,tx,ty,tz\n")
        for msg in node.samples:
            out.write(
                f"{msg.header.stamp.sec},{msg.header.stamp.nanosec},"
                f"{msg.header.frame_id},"
                f"{msg.wrench.force.x:.10g},{msg.wrench.force.y:.10g},"
                f"{msg.wrench.force.z:.10g},"
                f"{msg.wrench.torque.x:.10g},{msg.wrench.torque.y:.10g},"
                f"{msg.wrench.torque.z:.10g}\n"
            )

    node.get_logger().info(f"Wrote {len(node.samples)} samples to {args.output}")
    rclpy.shutdown()


if __name__ == "__main__":
    main()
