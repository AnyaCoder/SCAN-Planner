#!/usr/bin/env python3
"""Replay the public hdl_501 LiDAR data for the ROS 2 lio_sc_pgo node."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool


DEFAULT_MANIFEST = Path(
    "/home/anyacoder/datasets/hdl_graph_slam/replay/manifest.json"
)


def stamp_from_nanoseconds(value):
    return Time(
        sec=int(value // 1_000_000_000),
        nanosec=int(value % 1_000_000_000),
    )


def load_points(path, expected_count):
    values = np.fromfile(path, dtype="<f4")
    if values.size != expected_count * 3:
        raise ValueError(
            "%s contains %d float32 values; expected %d (3 per point)"
            % (path, values.size, expected_count * 3)
        )
    points = values.reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError("%s contains non-finite coordinates" % path)
    return np.ascontiguousarray(points, dtype="<f4")


def make_cloud(points, stamp):
    message = PointCloud2()
    message.header.stamp = stamp
    message.header.frame_id = "body"
    message.height = 1
    message.width = int(points.shape[0])
    message.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    message.is_bigendian = False
    message.point_step = 12
    message.row_step = message.point_step * message.width
    message.is_dense = True
    message.data = points.tobytes(order="C")
    return message


def make_odometry(pose, stamp):
    x, y, z, qx, qy, qz, qw = (float(value) for value in pose)
    quaternion_norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(quaternion_norm) or quaternion_norm < 1e-9:
        raise ValueError("manifest pose contains an invalid quaternion")

    message = Odometry()
    message.header.stamp = stamp
    message.header.frame_id = "camera_init"
    message.child_frame_id = "body"
    message.pose.pose.position.x = x
    message.pose.pose.position.y = y
    message.pose.pose.position.z = z
    message.pose.pose.orientation.x = qx / quaternion_norm
    message.pose.pose.orientation.y = qy / quaternion_norm
    message.pose.pose.orientation.z = qz / quaternion_norm
    message.pose.pose.orientation.w = qw / quaternion_norm
    return message


class HdlReplayNode(Node):
    def __init__(self):
        super().__init__("hdl_sc_pgo_replay")
        odom_qos = QoSProfile(
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        cloud_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        health_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.odom_pub = self.create_publisher(Odometry, "/Odometry", odom_qos)
        self.cloud_pub = self.create_publisher(
            PointCloud2, "/cloud_registered_body", cloud_qos
        )
        self.health_pub = self.create_publisher(
            Bool, "/fastlio/valid", health_qos
        )


def wait_for_subscribers(node, timeout_sec, minimum=1):
    deadline = time.monotonic() + timeout_sec
    while rclpy.ok() and time.monotonic() < deadline:
        if (
            node.odom_pub.get_subscription_count() >= minimum
            and node.cloud_pub.get_subscription_count() >= minimum
        ):
            return True
        rclpy.spin_once(node, timeout_sec=0.1)
    return (
        node.odom_pub.get_subscription_count() >= minimum
        and node.cloud_pub.get_subscription_count() >= minimum
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Publish the public hdl_501 real point clouds and KISS-ICP poses "
            "to the /Odometry and /cloud_registered_body topics."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to the replay manifest.json.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Directory containing the frame .bin files (default: manifest/../frames).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="First manifest frame index to publish.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum frames to publish; 0 publishes through the end.",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=1.0,
        help=(
            "Playback speed multiplier based on original timestamps; "
            "0 publishes without waiting."
        ),
    )
    parser.add_argument(
        "--wait-subscribers",
        type=float,
        default=10.0,
        help="Seconds to wait for lio_sc_pgo subscribers before publishing.",
    )
    parser.add_argument(
        "--startup-delay",
        type=float,
        default=0.5,
        help="Additional delay after subscribers connect.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.start < 0:
        raise SystemExit("--start must be non-negative")
    if args.limit < 0:
        raise SystemExit("--limit must be non-negative")
    if args.rate < 0.0:
        raise SystemExit("--rate must be non-negative")
    if args.wait_subscribers < 0.0 or args.startup_delay < 0.0:
        raise SystemExit("waits and delays must be non-negative")

    manifest_path = args.manifest.resolve()
    frames_dir = (
        args.frames_dir.resolve()
        if args.frames_dir is not None
        else manifest_path.parent / "frames"
    )
    entries = json.loads(manifest_path.read_text())

    try:
        start_position = next(
            index
            for index, entry in enumerate(entries)
            if int(entry["index"]) == args.start
        )
    except StopIteration as error:
        raise SystemExit(
            "manifest has no frame with index %d" % args.start
        ) from error

    selected = entries[start_position:]
    if args.limit > 0:
        selected = selected[: args.limit]
    if not selected:
        raise SystemExit("no frames selected for replay")

    for entry in selected:
        frame_path = frames_dir / entry["file"]
        if not frame_path.is_file():
            raise SystemExit("frame file not found: %s" % frame_path)

    rclpy.init()
    node = HdlReplayNode()
    try:
        node.health_pub.publish(Bool(data=True))
        connected = wait_for_subscribers(
            node, args.wait_subscribers, minimum=1
        )
        if not connected:
            node.get_logger().warning(
                "did not observe both subscribers; continuing anyway"
            )
        if args.startup_delay > 0.0:
            time.sleep(args.startup_delay)

        first_stamp = int(selected[0]["stamp_ns"])
        wall_start = time.monotonic()
        for position, entry in enumerate(selected, start=1):
            stamp_ns = int(entry["stamp_ns"])
            if args.rate > 0.0:
                target_time = (
                    wall_start
                    + (stamp_ns - first_stamp) * 1e-9 / args.rate
                )
                delay = target_time - time.monotonic()
                if delay > 0.0:
                    time.sleep(delay)

            points = load_points(
                frames_dir / entry["file"], int(entry["points"])
            )
            stamp = stamp_from_nanoseconds(stamp_ns)
            node.odom_pub.publish(make_odometry(entry["pose"], stamp))
            node.cloud_pub.publish(make_cloud(points, stamp))

            if position == 1 or position % 50 == 0 or position == len(selected):
                node.get_logger().info(
                    "published %d/%d frames (manifest index %d)"
                    % (position, len(selected), int(entry["index"]))
                )

        node.health_pub.publish(Bool(data=False))
        rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
