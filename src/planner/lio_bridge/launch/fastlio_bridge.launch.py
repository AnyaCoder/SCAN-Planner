import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bridge_config = os.path.join(
        get_package_share_directory("lio_bridge"), "config", "fastlio_bridge.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("output_frame_id", default_value="world"),
        DeclareLaunchArgument("output_child_frame_id", default_value="base"),
        DeclareLaunchArgument("odom_topic", default_value="/Odometry"),
        DeclareLaunchArgument("input_health_topic", default_value=""),
        DeclareLaunchArgument(
            "input_pose_reset_topic", default_value="/LIO/pgo/pose_reset_epoch"),
        DeclareLaunchArgument("output_health_topic", default_value="/LIO/health"),
        DeclareLaunchArgument(
            "output_pose_reset_topic", default_value="/LIO/pose_reset_epoch"),
        DeclareLaunchArgument("health_timeout_sec", default_value="0.6"),
        DeclareLaunchArgument("max_pose_magnitude_m", default_value="1000.0"),
        DeclareLaunchArgument("max_step_distance_m", default_value="3.0"),
        DeclareLaunchArgument("max_step_speed_mps", default_value="4.0"),
        DeclareLaunchArgument("velocity_window_sec", default_value="1.0"),
        DeclareLaunchArgument("velocity_deadband", default_value="0.12"),
        DeclareLaunchArgument("max_velocity", default_value="2.0"),
        DeclareLaunchArgument("max_timestamp_gap_sec", default_value="0.25"),
        DeclareLaunchArgument("secondary_cloud_enabled", default_value="true"),
        DeclareLaunchArgument("secondary_cloud_topic", default_value="/utlidar/cloud_base"),
        DeclareLaunchArgument("secondary_cloud_max_age", default_value="0.20"),
        DeclareLaunchArgument("secondary_transform_x", default_value="0.068127"),
        DeclareLaunchArgument("secondary_transform_y", default_value="-0.025234"),
        DeclareLaunchArgument("secondary_transform_z", default_value="-0.076623"),
        DeclareLaunchArgument("secondary_transform_roll_deg", default_value="0.70759"),
        DeclareLaunchArgument("secondary_transform_pitch_deg", default_value="-13.25043"),
        DeclareLaunchArgument("secondary_transform_yaw_deg", default_value="-2.02099"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(
            package="lio_bridge",
            executable="lio_bridge_node",
            name="lio_bridge",
            output="screen",
            parameters=[
                bridge_config,
                {
                    "odom_topic": LaunchConfiguration("odom_topic"),
                    "cloud_topic": "/cloud_registered_body",
                    "input_health_topic": LaunchConfiguration("input_health_topic"),
                    "input_pose_reset_topic": LaunchConfiguration(
                        "input_pose_reset_topic"),
                    "output_health_topic": LaunchConfiguration("output_health_topic"),
                    "output_pose_reset_topic": LaunchConfiguration(
                        "output_pose_reset_topic"),
                    "health_timeout_sec": LaunchConfiguration("health_timeout_sec"),
                    "max_pose_magnitude_m": LaunchConfiguration(
                        "max_pose_magnitude_m"),
                    "max_step_distance_m": LaunchConfiguration("max_step_distance_m"),
                    "max_step_speed_mps": LaunchConfiguration("max_step_speed_mps"),
                    "secondary_cloud_enabled": LaunchConfiguration(
                        "secondary_cloud_enabled"),
                    "secondary_cloud_topic": LaunchConfiguration(
                        "secondary_cloud_topic"),
                    "secondary_cloud_max_age": LaunchConfiguration(
                        "secondary_cloud_max_age"),
                    "secondary_transform_x": LaunchConfiguration(
                        "secondary_transform_x"),
                    "secondary_transform_y": LaunchConfiguration(
                        "secondary_transform_y"),
                    "secondary_transform_z": LaunchConfiguration(
                        "secondary_transform_z"),
                    "secondary_transform_roll_deg": LaunchConfiguration(
                        "secondary_transform_roll_deg"),
                    "secondary_transform_pitch_deg": LaunchConfiguration(
                        "secondary_transform_pitch_deg"),
                    "secondary_transform_yaw_deg": LaunchConfiguration(
                        "secondary_transform_yaw_deg"),
                    "output_vehicle_topic": "/LIO/odom_vehicle",
                    "output_imu_topic": "/LIO/odom_imu",
                    "output_cloud_topic": "/LIO/clouds_lidar",
                    "output_frame_id": LaunchConfiguration("output_frame_id"),
                    "output_child_frame_id": LaunchConfiguration("output_child_frame_id"),
                    "velocity_window_sec": LaunchConfiguration("velocity_window_sec"),
                    "velocity_deadband": LaunchConfiguration("velocity_deadband"),
                    "max_velocity": LaunchConfiguration("max_velocity"),
                    "max_timestamp_gap_sec": LaunchConfiguration("max_timestamp_gap_sec"),
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                },
            ],
        ),
    ])
