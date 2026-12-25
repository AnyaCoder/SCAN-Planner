"""Start RViz2 with the SCAN-Planner display configuration."""

import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _start_rviz(context):
    share = get_package_share_directory("scan_planner")
    selection = LaunchConfiguration("rviz_config").perform(context)
    configs = {
        "default": os.path.join(share, "rviz", "default.rviz"),
        "sim": os.path.join(share, "rviz", "default.rviz"),
        "real": os.path.join(share, "rviz", "default_real.rviz"),
        "go2": os.path.join(share, "rviz", "default_real.rviz"),
    }
    config = configs.get(selection, selection)
    if not os.path.isfile(config):
        raise RuntimeError(f"RViz config not found: {config}")
    planner_config = os.path.join(share, "config", "planner.yaml")
    with open(planner_config, encoding="utf-8") as stream:
        planner_parameters = yaml.safe_load(stream)[
            "scan_planner_node"
        ]["ros__parameters"]
    body_height = planner_parameters["grid_map.body_height"]
    resolution = planner_parameters["grid_map.resolution"]
    remappings = []
    actions = []
    if os.environ.get("SCAN_PROFOCUS") == "1":
        remappings = [
            ("/go2/front_camera/vlm_point_overlay", "/profocus/camera_overlay"),
        ]
        if selection in ("real", "go2"):
            host = os.environ.get("GO2_WIFI_HOST", "192.168.76.1")
            camera = os.environ.get("SCAN_CAMERA_TOPIC", "/go2/front_camera/image_raw")
            profocus_root = os.path.join(share, "ProFocus")
            python_path = os.pathsep.join(filter(None, [profocus_root, os.environ.get("PYTHONPATH")]))
            actions.append(ExecuteProcess(
                cmd=[os.environ.get("SCAN_PYTHON", "/usr/bin/python3"), "-m", "profocus.depth_preview",
                     "--camera-topic", camera + "/compressed",
                     "--depth-url", f"http://{host}:8768/depth"],
                additional_env={"PYTHONPATH": python_path},
                output="screen",
            ))
    return actions + [
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", config],
            remappings=remappings,
            parameters=[{
                "use_sim_time": LaunchConfiguration("use_sim_time"),
                "grid_map.body_height": body_height,
                "grid_map.resolution": resolution,
            }],
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument(
                "rviz_config",
                default_value="default",
                description="default, sim, real, go2, or an absolute .rviz path",
            ),
            OpaqueFunction(function=_start_rviz),
        ]
    )
