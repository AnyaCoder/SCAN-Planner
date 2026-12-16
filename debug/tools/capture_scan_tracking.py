#!/usr/bin/env python3
"""Capture SCAN-Planner reference trajectories and actual robot feedback."""

import argparse
import json
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scan_planner_msgs.msg import Bspline
from std_msgs.msg import Bool, Float32, String
from visualization_msgs.msg import Marker


def ros_time_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class TrackingCapture(Node):
    def __init__(self, output_path):
        super().__init__("scan_tracking_capture")
        self._output = open(output_path, "w", buffering=1)
        self._counts = {}
        self._started = time.monotonic()

        odom_qos = QoSProfile(
            depth=20,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        status_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        marker_qos = QoSProfile(
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.create_subscription(Bspline, "/planning/bspline", self._on_bspline, 10)
        self.create_subscription(Odometry, "/LIO/odom_vehicle", self._on_odom, odom_qos)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 20)
        self.create_subscription(
            PoseStamped, "/move_base_simple/goal", self._on_goal, 10
        )
        self.create_subscription(
            PoseStamped, "/planning/mission_goal", self._on_mission_goal, 10
        )
        self.create_subscription(
            String, "/planning/navigation_status", self._on_status, status_qos
        )
        self.create_subscription(
            Float32, "/planning/recovery_backup", self._on_recovery, 10
        )
        self.create_subscription(
            Bool, "/planning/recovery_done", self._on_recovery_done, 10
        )
        self.create_subscription(
            Bool, "/planning/go2_execution_frozen", self._on_frozen, 10
        )
        self.create_subscription(Marker, "/optimal_list", self._on_optimal_marker, marker_qos)

        self.create_timer(1.0, self._report)
        self.get_logger().info("tracking capture ready")

    def _write(self, record_type, **fields):
        now_mono = time.monotonic()
        now_ros = self.get_clock().now().nanoseconds * 1e-9
        record = {
            "mono": now_mono - self._started,
            "ros": now_ros,
            "type": record_type,
        }
        record.update(fields)
        self._output.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._counts[record_type] = self._counts.get(record_type, 0) + 1

    def _on_bspline(self, msg):
        self._write(
            "bspline",
            traj_id=int(msg.traj_id),
            order=int(msg.order),
            start_time={
                "sec": int(msg.start_time.sec),
                "nanosec": int(msg.start_time.nanosec),
            },
            knots=[float(value) for value in msg.knots],
            pos_pts=[
                [float(point.x), float(point.y), float(point.z)]
                for point in msg.pos_pts
            ],
        )

    def _on_odom(self, msg):
        pose = msg.pose.pose
        twist = msg.twist.twist
        self._write(
            "odom",
            stamp=ros_time_seconds(msg.header.stamp),
            frame_id=msg.header.frame_id,
            child_frame_id=msg.child_frame_id,
            pos=[float(pose.position.x), float(pose.position.y), float(pose.position.z)],
            quat=[
                float(pose.orientation.x),
                float(pose.orientation.y),
                float(pose.orientation.z),
                float(pose.orientation.w),
            ],
            lin=[
                float(twist.linear.x),
                float(twist.linear.y),
                float(twist.linear.z),
            ],
            ang=[
                float(twist.angular.x),
                float(twist.angular.y),
                float(twist.angular.z),
            ],
        )

    def _on_cmd_vel(self, msg):
        self._write(
            "cmd_vel",
            lin=[float(msg.linear.x), float(msg.linear.y), float(msg.linear.z)],
            ang=[float(msg.angular.x), float(msg.angular.y), float(msg.angular.z)],
        )

    def _on_goal(self, msg):
        self._write(
            "goal",
            stamp=ros_time_seconds(msg.header.stamp),
            frame_id=msg.header.frame_id,
            pos=[
                float(msg.pose.position.x),
                float(msg.pose.position.y),
                float(msg.pose.position.z),
            ],
        )

    def _on_mission_goal(self, msg):
        self._write(
            "mission_goal",
            stamp=ros_time_seconds(msg.header.stamp),
            frame_id=msg.header.frame_id,
            pos=[
                float(msg.pose.position.x),
                float(msg.pose.position.y),
                float(msg.pose.position.z),
            ],
        )

    def _on_status(self, msg):
        self._write("status", text=msg.data)

    def _on_recovery(self, msg):
        self._write("recovery_backup", distance=float(msg.data))

    def _on_recovery_done(self, msg):
        self._write("recovery_done", done=bool(msg.data))

    def _on_frozen(self, msg):
        self._write("execution_frozen", frozen=bool(msg.data))

    def _on_optimal_marker(self, msg):
        if msg.type != Marker.LINE_STRIP:
            return
        self._write(
            "optimal_line",
            marker_id=int(msg.id),
            points=[
                [float(point.x), float(point.y), float(point.z)]
                for point in msg.points
            ],
            colors=[
                [float(color.r), float(color.g), float(color.b), float(color.a)]
                for color in msg.colors
            ],
        )

    def _report(self):
        fields = " ".join("%s=%d" % item for item in sorted(self._counts.items()))
        self.get_logger().info("captured %s" % (fields or "nothing yet"))

    def close(self):
        self._output.flush()
        self._output.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rclpy.init()
    node = TrackingCapture(args.output)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
