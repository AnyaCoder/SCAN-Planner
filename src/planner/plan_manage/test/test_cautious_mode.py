"""Verify live mode switching and controller limits on an isolated ROS graph."""

import os
import time
import unittest

import launch
import launch_ros.actions
import launch_testing.actions
import pytest
import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.srv import GetParameters
from rclpy.qos import QoSProfile, DurabilityPolicy
from scan_planner_msgs.msg import Bspline
from std_msgs.msg import Bool, String


@pytest.mark.launch_test
def generate_test_description():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    planner = launch_ros.actions.Node(
        package="scan_planner", executable="scan_planner_node", name="scan_planner_node",
        parameters=[os.path.join(root, "config/planner.yaml")], output="screen")
    controller = launch_ros.actions.Node(
        package="scan_planner", executable="closed_loop_controller", name="closed_loop_controller",
        parameters=[os.path.join(root, "config/controllers.yaml")], output="screen",
        remappings=[("cmd_vel", "/cautious_test/cmd_vel"),
                    ("body_pose", "/cautious_test/odom"),
                    ("planning/bspline", "/cautious_test/bspline")])
    return launch.LaunchDescription([planner, controller, launch_testing.actions.ReadyToTest()])


class TestCautiousMode(unittest.TestCase):
    def test_toggle_and_speed_cap(self):
        rclpy.init()
        node = rclpy.create_node("cautious_mode_test")
        mode = []
        commands = []
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        subscriptions = [
            node.create_subscription(Bool, "/planning/cautious_mode", lambda m: mode.append(m.data), qos),
            node.create_subscription(Twist, "/cautious_test/cmd_vel", lambda m: commands.append(m), 100)]
        command_pub = node.create_publisher(String, "/planning/navigation_command", 10)
        odom_pub = node.create_publisher(Odometry, "/cautious_test/odom", 10)
        spline_pub = node.create_publisher(Bspline, "/cautious_test/bspline", 10)

        def wait(predicate, seconds=15):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
                if predicate():
                    return
            assert predicate(), "ROS response timed out"

        def parameters(name, keys):
            client = node.create_client(GetParameters, name + "/get_parameters")
            assert client.wait_for_service(timeout_sec=10)
            future = client.call_async(GetParameters.Request(names=keys))
            wait(future.done)
            values = future.result().values
            node.destroy_client(client)
            return values

        def check_limits(velocity, acceleration):
            values = parameters("/scan_planner_node", ["manager.max_vel", "manager.max_acc",
                                                       "optimization.max_vel", "optimization.max_acc"])
            assert [v.double_value for v in values] == [velocity, acceleration, velocity, acceleration]

        try:
            wait(lambda: mode and command_pub.get_subscription_count() > 0)
            assert mode[-1] is True
            check_limits(0.4, 0.3)
            for enabled in (False, True):
                count = len(mode)
                command_pub.publish(String(data="cautious on" if enabled else "cautious off"))
                wait(lambda: len(mode) > count and mode[-1] == enabled)
                check_limits(0.4 if enabled else 0.75, 0.3 if enabled else 0.5)
                wait(lambda: parameters("/closed_loop_controller", ["cautious_mode"])[0].bool_value == enabled)

            wait(lambda: odom_pub.get_subscription_count() and spline_pub.get_subscription_count())
            odom = Odometry()
            odom.pose.pose.orientation.w = 1.0
            odom_pub.publish(odom)
            spline = Bspline(order=3, traj_id=1)
            spline.start_time = node.get_clock().now().to_msg()
            spline.pos_pts = [Point(x=i * 0.2) for i in range(10)]
            spline.knots = [(i - 3) * 0.25 for i in range(14)]
            spline_pub.publish(spline)
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                odom_pub.publish(odom)
                rclpy.spin_once(node, timeout_sec=0.02)
            assert len(commands) > 50
            speeds = [(m.linear.x ** 2 + m.linear.y ** 2) ** 0.5 for m in commands]
            assert max(speeds) <= 0.40001
            assert max(speeds) > 0.35
        finally:
            node.destroy_node()
            rclpy.shutdown()
