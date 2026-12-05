"""Exercise the full cloud -> map -> centerline pipeline on an isolated ROS graph."""

import json
import math
import os
import random
import time
import unittest

import launch
import launch_ros.actions
import launch_testing.actions
import pytest
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String


@pytest.mark.launch_test
def generate_test_description():
    config = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config", "planner.yaml"))
    planner = launch_ros.actions.Node(
        package="scan_planner", executable="scan_planner_node", name="scan_planner_node",
        parameters=[config], output="screen",
        remappings=[("cloud", "/centerline_test/cloud"),
                    ("body_pose", "/centerline_test/odom"),
                    ("sensor_pose", "/centerline_test/odom"),
                    ("planning/local_free_space", "/centerline_test/grid"),
                    ("planning/local_centerline", "/centerline_test/path"),
                    ("planning/centerline_status", "/centerline_test/status")])
    return launch.LaunchDescription([planner, launch_testing.actions.ReadyToTest()])


class TestLocalCenterline(unittest.TestCase):
    def test_cloud_pipeline_and_stale_invalidation(self):
        rclpy.init()
        node = rclpy.create_node("local_centerline_test")
        grids, paths, statuses = [], [], []
        subscriptions = [
            node.create_subscription(OccupancyGrid, "/centerline_test/grid", grids.append, 1),
            node.create_subscription(Path, "/centerline_test/path", paths.append, 1),
            node.create_subscription(String, "/centerline_test/status",
                                     lambda m: statuses.append(json.loads(m.data)), 10)]
        odom_pub = node.create_publisher(Odometry, "/centerline_test/odom", 10)
        cloud_pub = node.create_publisher(PointCloud2, "/centerline_test/cloud", 10)
        odom = Odometry()
        odom.header.frame_id = "world"
        odom.pose.pose.position.x = 0.025
        odom.pose.pose.position.y = 0.025
        odom.pose.pose.position.z = 1.025
        odom.pose.pose.orientation.w = 1.0
        points = []
        for layer in range(-2, 3):
            for i in range(1440):
                angle = 2.0 * math.pi * (i + 0.2 * layer) / 1440
                c, s = math.cos(angle), math.sin(angle)
                length = min(4.5 / max(abs(c), 1e-8), 0.75 / max(abs(s), 1e-8))
                points.append((0.025 + c * length, 0.025 + s * length, 1.025 + layer * 0.05))
        # Successive dual-LiDAR scans have interleaved beam orders. Exercise
        # accumulation of observed free space instead of replaying one fixed
        # voxel traversal and leaving the same undersampled cells unknown.
        rng = random.Random(42)
        clouds = []
        for _ in range(8):
            rng.shuffle(points)
            clouds.append(point_cloud2.create_cloud_xyz32(Header(frame_id="world"), points))
        cloud_index = 0

        def wait(predicate, cloud_enabled=True, timeout=12):
            nonlocal cloud_index
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                odom.header.stamp = node.get_clock().now().to_msg()
                odom_pub.publish(odom)
                if cloud_enabled:
                    cloud = clouds[cloud_index % len(clouds)]
                    cloud_index += 1
                    cloud.header.stamp = odom.header.stamp
                    cloud_pub.publish(cloud)
                rclpy.spin_once(node, timeout_sec=0.05)
                if predicate():
                    return
            self.assertTrue(predicate(), "Timed out: status=%s, grid=%s, path=%s" % (
                statuses[-1] if statuses else None,
                {value: list(grids[-1].data).count(value) for value in (-1, 0, 100)} if grids else None,
                len(paths[-1].poses) if paths else None))

        try:
            wait(lambda: statuses and statuses[-1]["ready"] and paths and len(paths[-1].poses) > 10)
            self.assertEqual(grids[-1].info.width, 200)
            self.assertEqual(grids[-1].info.height, 200)
            self.assertAlmostEqual(grids[-1].info.resolution, 0.05)
            self.assertEqual(paths[-1].header.frame_id, "world")
            self.assertGreater(paths[-1].poses[-1].pose.position.x, 1.0)
            self.assertTrue(any(value == 0 for value in grids[-1].data))
            self.assertTrue(any(value == -1 for value in grids[-1].data))
            wait(lambda: statuses[-1]["reason"] == "stale_or_missing_sensors" and
                 paths and not paths[-1].poses and all(value == -1 for value in grids[-1].data),
                 cloud_enabled=False)
            wait(lambda: statuses[-1]["ready"] and paths[-1].poses)
        finally:
            node.destroy_node()
            rclpy.shutdown()
