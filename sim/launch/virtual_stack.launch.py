"""Run the virtual SCAN-Planner stack with the original planner and controller."""

import os
from pathlib import Path
import sys

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from episode import load_episode_manifest  # noqa: E402


def _write_episode_parameters(episode) -> str:
    # Foxy mangles these floats when passed directly; one stable file avoids
    # accumulating random parameter files across launches.
    path = "/tmp/sim_episode_parameters.yaml"
    document = {
        "go2_kinematic_sim": {
            "ros__parameters": {
                "init_x": episode.start_position[0],
                "init_y": episode.start_position[1],
                "init_z": episode.start_position[2],
                "init_yaw": episode.start_yaw,
            },
        },
    }
    with open(path, "w", encoding="utf-8") as output:
        yaml.safe_dump(document, output, sort_keys=True)
    return path


def _launch_setup(context):
    scan_share = Path(get_package_share_directory("scan_planner"))
    planner_yaml = str(scan_share / "config" / "planner.yaml")
    controllers_yaml = str(scan_share / "config" / "controllers.yaml")
    runtime_overrides = str(SIM_ROOT / "config" / "virtual_runtime.yaml")
    robot_description = (
        SIM_ROOT / "go2_description" / "robot.urdf"
    ).read_text(encoding="utf-8")
    episode_path = LaunchConfiguration("episode").perform(context).strip()
    wifi_bridge = LaunchConfiguration("wifi_bridge").perform(context).strip()
    if wifi_bridge not in ("0", "1"):
        raise ValueError("wifi_bridge must be 0 or 1")
    bridge_port = LaunchConfiguration("bridge_port").perform(context).strip()
    if not bridge_port.isdigit() or not 0 < int(bridge_port) < 65536:
        raise ValueError("bridge_port must be between 1 and 65535")
    initial_parameters = []
    if episode_path:
        episode = load_episode_manifest(episode_path)
        initial_parameters.append(_write_episode_parameters(episode))

    nodes = [
        Node(
            package="sim_bridge",
            executable="virtual_scan_sensor",
            name="virtual_scan_sensor",
            output="screen",
            parameters=[
                {
                    "gpu_socket": str(SIM_ROOT / "run" / "gpu_cloud.sock"),
                    "input_pose_topic": "/quad_0/body_pose",
                    "cloud_topic": "/LIO/clouds_lidar",
                    "vehicle_odom_topic": "/LIO/odom_vehicle",
                    "sensor_odom_topic": "/LIO/odom_imu",
                    "pose_state_path": str(
                        SIM_ROOT / "run" / "agent_pose.bin"),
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
            parameters=[
                controllers_yaml,
                runtime_overrides,
                *initial_parameters,
            ],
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
    ]
    if wifi_bridge == "1":
        nodes.append(ExecuteProcess(
            cmd=[
                sys.executable,
                str(SIM_ROOT.parent / "tools" / "scan_wifi_bridge.py"),
                "--server",
                "--bind",
                "0.0.0.0",
                "--port",
                bridge_port,
            ],
            output="screen",
        ))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "episode",
            default_value=os.getenv("SCAN_SIM_EPISODE", ""),
            description="Shared normalized MP3D episode manifest",
        ),
        DeclareLaunchArgument(
            "wifi_bridge",
            default_value=os.getenv("SCAN_SIM_WIFI_BRIDGE", "1"),
            description="Start the workstation bridge server (0 or 1)",
        ),
        DeclareLaunchArgument(
            "bridge_port",
            default_value=os.getenv("SCAN_SIM_BRIDGE_PORT", "9000"),
            description="TCP bridge port for the virtual stack",
        ),
        OpaqueFunction(function=_launch_setup),
    ])
