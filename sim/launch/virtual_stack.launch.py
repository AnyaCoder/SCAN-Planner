"""Run the virtual SCAN-Planner stack with the original planner and controller."""

import fcntl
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
    path = str(SIM_ROOT / "run" / "sim_episode_parameters.yaml")
    document = {
        "go2_kinematic_sim": {
            "ros__parameters": {
                "init_x": episode.start_position[0],
                "init_y": episode.start_position[1],
                "init_z": episode.start_position[2],
                "init_yaw": episode.start_yaw,
                "collision_scene": str(episode.scene_cache),
                "collision_transform": list(episode.world_from_scene),
            },
        },
        "scan_planner_node": {
            "ros__parameters": {
                "fsm.virtual_terrain_scene": str(episode.scene_cache),
                "fsm.virtual_terrain_transform": list(
                    episode.world_from_scene
                ),
            },
        },
    }
    with open(path, "w", encoding="utf-8") as output:
        yaml.safe_dump(document, output, sort_keys=True)
    return path


def _launch_setup(context):
    # The pose file and LiDAR socket are shared across ROS domains.
    # Hold the lock for the lifetime of the launch service.
    run_dir = SIM_ROOT / "run"
    run_dir.mkdir(exist_ok=True)
    lock = (run_dir / "virtual_stack.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError("Virtual SCAN stack is already running") from exc
    # A launch started before this guard also owns the shared pose writer.
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            executable = entry.read_bytes().split(b"\0", 1)[0]
        except OSError:
            continue
        if executable.endswith(b"/virtual_scan_sensor"):
            lock.close()
            raise RuntimeError("Virtual SCAN sensor is already running")
    context._scan_virtual_stack_lock = lock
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
    with open(planner_yaml, encoding="utf-8") as stream:
        grid = yaml.safe_load(stream)["scan_planner_node"]["ros__parameters"]
    with open(runtime_overrides, encoding="utf-8") as stream:
        grid.update(yaml.safe_load(stream)["scan_planner_node"]["ros__parameters"])
    initial_parameters = [{
        "collision_radius": grid["grid_map.double_cylinder_radius"],
        "collision_offset": grid["grid_map.double_cylinder_offset"],
        "collision_shift": grid.get("grid_map.double_cylinder_shift", 0.0),
        "collision_height": grid["grid_map.body_height"],
        "collision_down": grid["grid_map.obstacles_inflation_z_down"],
        "collision_up": grid["grid_map.obstacles_inflation_z_up"],
        "collision_step_height": (
            grid["grid_map.max_step_height"]
            + grid["grid_map.terrain_step_tolerance"]
        ),
    }]
    scan_initial_parameters = []
    if episode_path:
        episode = load_episode_manifest(episode_path)
        episode_parameters = _write_episode_parameters(episode)
        initial_parameters.append(episode_parameters)
        scan_initial_parameters.append(episode_parameters)
    else:
        root = Path(os.getenv("SCAN_SIM_DATA_ROOT", "/data/AnyaCoder/Astra-runtime"))
        initial_parameters.append({
            "collision_scene": str(root / "astra/sim/scenes/go2_room.obj"),
        })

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
            parameters=[
                planner_yaml,
                runtime_overrides,
                *scan_initial_parameters,
            ],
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
            parameters=[
                controllers_yaml,
                runtime_overrides,
                {"stand_height": grid["grid_map.body_height"]},
            ],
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
