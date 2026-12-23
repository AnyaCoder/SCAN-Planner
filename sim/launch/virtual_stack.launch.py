"""Run the virtual SCAN-Planner stack with the original planner and controller."""

from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    sim_root = Path(__file__).resolve().parents[1]
    scan_share = Path(get_package_share_directory("scan_planner"))
    planner_yaml = str(scan_share / "config" / "planner.yaml")
    controllers_yaml = str(scan_share / "config" / "controllers.yaml")
    runtime_overrides = str(sim_root / "config" / "virtual_runtime.yaml")
    robot_description = (sim_root / "go2_description" / "robot.urdf").read_text(
        encoding="utf-8"
    )

    return LaunchDescription(
        [
            Node(
                package="sim_bridge",
                executable="virtual_scan_sensor",
                name="virtual_scan_sensor",
                output="screen",
                parameters=[
                    {
                        "gpu_socket": str(sim_root / "run" / "gpu_cloud.sock"),
                        "input_pose_topic": "/quad_0/body_pose",
                        "cloud_topic": "/LIO/clouds_lidar",
                        "vehicle_odom_topic": "/LIO/odom_vehicle",
                        "sensor_odom_topic": "/LIO/odom_imu",
                        "world_frame": "world",
                        "base_frame": "base",
                        "sensor_frame": "body",
                        "primary_min_range_m": 0.5,
                        "secondary_min_range_m": 0.05,
                        "max_range_m": 10.0,
                        "planner_max_range_m": 10.0,
                        "cloud_max_z_m": 1.0,
                        "scan_rate_hz": 5.0,
                        "odom_rate_hz": 50.0,
                    }
                ],
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="go2_robot_state_publisher",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": False,
                        "robot_description": robot_description,
                    }
                ],
            ),
            Node(
                package="scan_planner",
                executable="scan_planner_node",
                name="scan_planner_node",
                output="screen",
                parameters=[planner_yaml, runtime_overrides],
                remappings=[
                    ("body_pose", "/LIO/odom_vehicle"),
                    ("sensor_pose", "/LIO/odom_imu"),
                    ("cloud", "/LIO/clouds_lidar"),
                    ("move_base_simple/goal", "/move_base_simple/goal"),
                    ("initial_path", "/initial_path"),
                ],
            ),
            Node(
                package="scan_planner",
                executable="closed_loop_controller",
                name="closed_loop_controller",
                output="screen",
                parameters=[controllers_yaml, runtime_overrides],
                remappings=[
                    ("body_pose", "/LIO/odom_vehicle"),
                    ("cmd_vel", "/cmd_vel"),
                ],
            ),
            Node(
                package="scan_planner",
                executable="go2_kinematic_sim",
                name="go2_kinematic_sim",
                output="screen",
                parameters=[controllers_yaml, runtime_overrides],
                remappings=[
                    ("body_pose", "/quad_0/body_pose"),
                    ("cmd_vel", "/cmd_vel"),
                ],
            ),
            Node(
                package="scan_planner",
                executable="go2_gait_publisher",
                name="go2_gait_publisher",
                output="screen",
                parameters=[controllers_yaml, runtime_overrides],
                remappings=[("body_pose", "/quad_0/body_pose")],
            ),
            ExecuteProcess(
                cmd=[
                    sys.executable,
                    str(sim_root.parent / "tools" / "scan_wifi_bridge.py"),
                    "--server",
                    "--bind",
                    "0.0.0.0",
                    "--port",
                    "9000",
                ],
                output="screen",
            ),
        ]
    )
