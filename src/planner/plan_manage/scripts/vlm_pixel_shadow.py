#!/usr/bin/env python3
"""Ask a VLM for one floor pixel and visualize its metric ground projection."""

import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from vlm_common import (
    QueryCancelled,
    QueryCancellation,
    StreamValueParser,
    load_dotenv,
    query_json,
)
from vlm_ground_projection import (
    estimate_lidar_ray_depth,
    ground_intersection as intersect_ground,
    ground_plane,
    lidar_target_for_ray as refine_lidar_target,
)


LOCAL_WS = Path(__file__).resolve().parents[4]
FORWARD_GUIDANCE_IMAGE_SIZE = (1280, 720)
FORWARD_GUIDANCE_VANISHING_POINT = np.asarray(
    [652.4202327565235, 329.50279241753094], dtype=np.float64
)
FORWARD_GUIDANCE_LEFT_LOWER = np.asarray(
    [502.1722972972973, 718.0], dtype=np.float64
)
FORWARD_GUIDANCE_RIGHT_LOWER = np.asarray(
    [802.6681682157498, 718.0], dtype=np.float64
)
FORWARD_GUIDANCE_CENTER_LOWER = np.asarray(
    [652.4202327565235, 718.0], dtype=np.float64
)
CAMERA_ROUTER_SYSTEM_PROMPT = """The image is the dog's front fisheye camera.

If the next walkable floor point is clear, choose the farthest clearly visible
safe point near the centre of the passage, about 0.6 to 4 m away. Do not creep
to a near point when a farther safe floor point is clear. Do not choose
furniture, walls, people, or the horizon. When possible, keep the point more
than 30 cm away from walls, doors, and furniture; if uncertain, choose the
middle of the free floor.

If the dog is very close to a wall, glass, door, furniture, or the horizon and
no floor is visible, return topdown. Do not put a point on a wall or reflection.

Use image coordinates: x=0 is left, x=1 is right, y=0 is top, and y=1 is bottom.
Return one line only:
point: x y
or
topdown"""
CAMERA_USER_PROMPT = "Choose the next walkable floor point for the dog."

MISSION_HISTORY_PROMPT = """You navigate the Go2 for one long-horizon task.

Task: {instruction}

Assistant history contains actual completed robot stops in chronological order:
(x, y, z, theta_deg) | reason
- x/y/z: Go2 world-frame position in meters when the robot was fully stopped.
- theta_deg: robot heading relative to the task start, normalized to
  [-180, 180]; 0 is the initial heading, positive is left/CCW, negative is
  right/CW.
- A repeated x/y with a different theta is an in-place turn.
- Connecting the entries is the ground-truth traveled route.
- reason is one short sentence explaining why the action was taken.
- History contains only actual stops, never planned or rejected targets.
"""

MISSION_CAMERA_SYSTEM_PROMPT = """{history}

Input images are separate and ordered:
1. Current Go2 front camera.
2. Current local top-down map, with the robot facing up.

Choose point coordinates only from the camera. Prefer a farther visible
walkable point in the center of an unvisited passage. Avoid following the
recorded route back unless no alternative is visible. You do not decide
collision safety.

If the requested target is clearly visible in the camera, output target: 1.
If the camera and top-down view suggest a fork or dead end, request a full
in-place inspection with inspect: 360.
If no floor is visible, output topdown.
Otherwise output point: x y.
Always add one short reason: line.
"""

MISSION_INSPECTION_SYSTEM_PROMPT = """{history}

Images 1-8 are front-camera frames captured in order during one counter-
clockwise 360-degree turn. The last image is a fused top-down map with the
robot at its center facing up. Gray is floor, green/cyan is obstacle, and
blue is the recorded route.

Decide whether this is a junction or dead end. A normal corridor is neither.
For a junction, choose one connected gray branch other than the direction
the robot arrived from, shown by the blue route into its position.
Follow the branch past the split and mark a point on its centerline.
Use the last image's grid: x=0 is left, x=1 right, y=0 top, y=1 bottom.
Avoid failed branches in the junction summary. Their bearings use up=0,
counterclockwise positive. If only the route back remains, report a dead end.

Output exactly these values:
junction: 0 or 1
dead_end: 0 or 1
point: x y (only when junction is 1)
reason: one short sentence
"""

TOPDOWN_LOCALIZATION_SYSTEM_PROMPT = """The robot is at the center of this
top-down map and faces up. Gray returns show floor, green/cyan shows obstacles,
black is unobserved, and blue shows the previous route. A magenta cross,
when present, marks the passage selected on the previous observation.
Prefer the same passage if the current map still shows that it connects.
Find a connected passage. Follow it into the opening and mark a point on its
centerline, away from the robot and the walls. Use the normalized image grid:
x=0 at left, x=1 at right, y=0 at top, y=1 at bottom.
Return point: x y and one short reason: line.
If no passage is visible, return blocked: 1 and one short reason: line."""

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
VISIBLE_DECISION_RE = re.compile(
    r"^\s*(?:"
    r"(?:(?:point|map_point)\s*[:=]\s*"
    + _NUMBER
    + r"\s+"
    + _NUMBER
    + r")"
    r"|(?:(?:turn|turn_deg)\s*[:=]\s*"
    + _NUMBER
    + r"(?:\s*(?:deg|degrees?))?)"
    r"|(?:inspect(?:_360|_junction)?\s*[:=]\s*(?:360|full|circle))"
    r"|(?:(?:target|target_found)\s*[:=]\s*[01])"
    r"|(?:junction\s*[:=]\s*[01])"
    r"|(?:dead_end\s*[:=]\s*[01])"
    r"|(?:blocked\s*[:=]\s*1)"
    r"|(?:branch\s*[:=]\s*"
    + _NUMBER
    + r"(?:\s*(?:deg|degrees?))?)"
    r"|(?:(?:view|context)\s*[:=]\s*)?(?:topdown|map)"
    r")\s*[.!]?\s*$",
    re.IGNORECASE,
)


class DecisionStreamFilter:
    """Expose only a complete normalized point line from model content."""

    def __init__(self):
        self.pending = ""

    def feed(self, text, final=False):
        self.pending += text
        lines = self.pending.splitlines(keepends=True)
        if not final and lines and not lines[-1].endswith(("\n", "\r")):
            self.pending = lines.pop()
        else:
            self.pending = ""
        visible = [
            line for line in lines if VISIBLE_DECISION_RE.match(line)
        ]
        if final and self.pending:
            if VISIBLE_DECISION_RE.match(self.pending):
                visible.append(self.pending)
            self.pending = ""
        return "".join(visible)


def image_message_to_bgr(message):
    if message.encoding not in ("bgr8", "rgb8"):
        raise ValueError("unsupported image encoding %s" % message.encoding)
    row = np.frombuffer(message.data, dtype=np.uint8).reshape(
        message.height, message.step
    )
    image = row[:, : message.width * 3].reshape(
        message.height, message.width, 3
    )
    if message.encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image.copy()


def bgr_to_image_message(image, header):
    message = Image()
    message.header = header
    message.height = int(image.shape[0])
    message.width = int(image.shape[1])
    message.encoding = "bgr8"
    message.is_bigendian = 0
    message.step = message.width * 3
    message.data = np.ascontiguousarray(image).tobytes()
    return message


def forward_guidance_paths(camera_info, image_size, balance=0.3):
    """Project the calibrated three-line guide back into raw fisheye pixels."""
    width, height = (int(value) for value in image_size)
    camera_matrix = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(camera_info.d, dtype=np.float64).reshape(-1, 1)
    rectified_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        camera_matrix,
        distortion,
        (width, height),
        np.eye(3, dtype=np.float64),
        balance=balance,
    )

    base_width, base_height = FORWARD_GUIDANCE_IMAGE_SIZE
    scale = np.asarray(
        [width / base_width, height / base_height], dtype=np.float64
    )
    center_x = float(rectified_matrix[0, 2])
    vanishing = np.asarray(
        [center_x, FORWARD_GUIDANCE_VANISHING_POINT[1] * scale[1]],
        dtype=np.float64,
    )
    half_width = (
        FORWARD_GUIDANCE_RIGHT_LOWER[0]
        - FORWARD_GUIDANCE_VANISHING_POINT[0]
    ) * scale[0]
    lower_points = (
        np.asarray(
            [
                center_x - half_width,
                FORWARD_GUIDANCE_LEFT_LOWER[1] * scale[1],
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [
                center_x + half_width,
                FORWARD_GUIDANCE_RIGHT_LOWER[1] * scale[1],
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [
                center_x,
                FORWARD_GUIDANCE_CENTER_LOWER[1] * scale[1],
            ],
            dtype=np.float64,
        ),
    )
    sample_fraction = np.linspace(0.0, 1.0, 96)[:, np.newaxis]
    paths = []
    for lower in lower_points:
        rectified = vanishing + sample_fraction * (lower - vanishing)
        rays = np.column_stack(
            (
                (rectified[:, 0] - rectified_matrix[0, 2])
                / rectified_matrix[0, 0],
                (rectified[:, 1] - rectified_matrix[1, 2])
                / rectified_matrix[1, 1],
                np.ones(len(rectified)),
            )
        ).reshape(-1, 1, 3)
        raw, _ = cv2.fisheye.projectPoints(
            rays,
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            camera_matrix,
            distortion,
        )
        paths.append(raw.reshape(-1, 2))
    return paths


def draw_forward_guidance(image, camera_info):
    """Draw only the two floor boundaries and centerline."""
    if camera_info is None:
        return image
    try:
        paths = forward_guidance_paths(
            camera_info, (image.shape[1], image.shape[0])
        )
    except (AttributeError, TypeError, ValueError, cv2.error):
        return image
    annotated = image.copy()
    for path, color in zip(
        paths, ((0, 0, 255), (0, 0, 255), (0, 255, 255))
    ):
        points = np.rint(path).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            annotated, [points], False, color, 2, cv2.LINE_AA
        )
    return annotated


def quaternion_matrix(quaternion):
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    scale = 2.0 / norm
    xx, yy, zz = x * x * scale, y * y * scale, z * z * scale
    xy, xz, yz = x * y * scale, x * z * scale, y * z * scale
    wx, wy, wz = w * x * scale, w * y * scale, w * z * scale
    return np.array(
        [
            [1.0 - yy - zz, xy - wz, xz + wy],
            [xy + wz, 1.0 - xx - zz, yz - wx],
            [xz - wy, yz + wx, 1.0 - xx - yy],
        ],
        dtype=np.float64,
    )


def annotate_query_image(image):
    """Draw a normalized coordinate grid for visual point selection."""
    annotated = image.copy()
    height, width = annotated.shape[:2]
    for index in range(1, 10):
        x = int(width * index / 10.0)
        y = int(height * index / 10.0)
        cv2.line(annotated, (x, 0), (x, height), (205, 205, 205), 1)
        cv2.line(annotated, (0, y), (width, y), (205, 205, 205), 1)
    for index in range(10):
        x = int((width - 1) * index / 10.0)
        y = int((height - 1) * index / 10.0)
        cv2.putText(
            annotated,
            "%.1f" % (index / 10.0),
            (max(2, min(width - 42, x + 4)), 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 230, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "%.1f" % (index / 10.0),
            (4, min(height - 4, y + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 230, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def angle_difference(target, current):
    return math.atan2(math.sin(target - current), math.cos(target - current))


def world_xyz_to_topdown_pixel(world_xyz, image_size, metadata):
    """Project one world point into the current on-demand map crop."""
    if world_xyz is None or len(world_xyz) < 2:
        return None
    map_range = float(metadata.get("range_m", 0.0))
    if map_range <= 0.0:
        return None
    if metadata.get("map_orientation", "current_heading") == "world_fixed":
        origin = metadata.get("map_origin_world_xyz_m")
        if origin is None:
            return None
        x_norm = 0.5 + (
            float(world_xyz[0]) - float(origin[0])
        ) / (2.0 * map_range)
        y_norm = 0.5 - (
            float(world_xyz[1]) - float(origin[1])
        ) / (2.0 * map_range)
    else:
        pose = metadata.get("robot_pose") or {}
        if not all(key in pose for key in ("x", "y", "yaw_rad")):
            return None
        delta_x = float(world_xyz[0]) - float(pose["x"])
        delta_y = float(world_xyz[1]) - float(pose["y"])
        cosine = math.cos(float(pose["yaw_rad"]))
        sine = math.sin(float(pose["yaw_rad"]))
        base_x = cosine * delta_x + sine * delta_y
        base_y = -sine * delta_x + cosine * delta_y
        origin = metadata.get("map_origin_base_xy_m", [0.0, 0.0])
        local_x = base_x - float(origin[0])
        local_y = base_y - float(origin[1])
        x_norm = 0.5 + local_x / (2.0 * map_range)
        y_norm = 0.5 - local_y / (2.0 * map_range)
    if not (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
        return None
    width, height = int(image_size[0]), int(image_size[1])
    return (
        int(round(x_norm * (width - 1))),
        int(round(y_norm * (height - 1))),
    )


def overlay_decision_history(image, metadata, world_points):
    """Draw selected VLM world points and their decision-order trajectory."""
    annotated = image.copy()
    pixels = []
    for world_point in world_points:
        pixel = world_xyz_to_topdown_pixel(
            world_point, (image.shape[1], image.shape[0]), metadata
        )
        if pixel is not None:
            pixels.append(pixel)
    if len(pixels) >= 2:
        cv2.polylines(
            annotated,
            [np.asarray(pixels, dtype=np.int32)],
            False,
            (220, 188, 82),
            2,
            cv2.LINE_AA,
        )
    for pixel in pixels:
        cv2.circle(
            annotated,
            pixel,
            4,
            (0, 145, 255),
            -1,
            cv2.LINE_AA,
        )
    return annotated


def heading_up_topdown(image, metadata):
    """Rotate the metric map around the robot and preserve its full extent."""
    height, width = image.shape[:2]
    pose = metadata["robot_pose"]
    origin = metadata["map_origin_world_xyz_m"]
    meters_per_pixel = 2.0 * metadata["range_m"] / (width - 1)
    source_center = (
        (width - 1) / 2.0 + (pose["x"] - origin[0]) / meters_per_pixel,
        (height - 1) / 2.0 - (pose["y"] - origin[1]) / meters_per_pixel,
    )
    rotation = cv2.getRotationMatrix2D(
        source_center, 90.0 - math.degrees(pose["yaw_rad"]), 1.0
    )
    corners = np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
    offsets = (corners - source_center) @ rotation[:, :2].T
    radius = math.ceil(np.max(np.abs(offsets)))
    size = max(width, height)
    scale = (size - 1) / (2.0 * radius)
    rotation *= scale
    rotation[:, 2] += (size - 1) / 2.0 - np.asarray(source_center) * scale
    aligned = cv2.warpAffine(image, rotation, (size, size), flags=cv2.INTER_NEAREST)
    return aligned, radius * meters_per_pixel


def passage_heading(decision, metadata, view_range):
    """Read a heading-up image point as a world point and a signed turn."""
    x = float(decision["map_x"])
    y = float(decision["map_y"])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) or (x == 0.5 and y == 0.5):
        raise RuntimeError("VLM passage point has no valid bearing")
    left = (0.5 - x) * 2.0 * view_range
    forward = (0.5 - y) * 2.0 * view_range
    pose = metadata["robot_pose"]
    yaw = pose["yaw_rad"]
    world_xy = [
        pose["x"] + forward * math.cos(yaw) - left * math.sin(yaw),
        pose["y"] + forward * math.sin(yaw) + left * math.cos(yaw),
    ]
    return math.degrees(math.atan2(left, forward)), world_xy


def normalize_turn_delta_deg(action, value):
    angle = float(value)
    if action == "turn_left":
        angle = abs(angle) if angle != 0.0 else 45.0
        return max(20.0, min(90.0, angle))
    if action == "turn_right":
        angle = -abs(angle) if angle != 0.0 else -45.0
        return min(-20.0, max(-90.0, angle))
    if action == "turn_around":
        return -180.0 if angle < 0.0 else 180.0
    return 0.0


def action_from_bearing(bearing_deg):
    """Derive compatibility metadata from the selected point direction."""
    absolute = abs(float(bearing_deg))
    if absolute <= 45.0:
        return "forward"
    if absolute >= 135.0:
        return "turn_around"
    return "turn_left" if bearing_deg > 0.0 else "turn_right"


def normalize_angle_delta(value):
    angle = float(value)
    if not math.isfinite(angle):
        raise RuntimeError("angle delta is not finite")
    normalized = (angle + 180.0) % 360.0 - 180.0
    if normalized == -180.0 and angle > 0.0:
        return 180.0
    return normalized


def result_has_control(result):
    if result is None:
        return False
    if result.get("target_xyz"):
        return True
    if result.get("control_mode") in ("inspect_360", "target_candidate"):
        return True
    if (
        result.get("control_mode") == "junction_branch"
        and result.get("turn_delta_deg") is not None
    ):
        return True
    return (
        result.get("control_mode") == "sport_turn"
        and result.get("turn_delta_deg") is not None
    )


def target_bearing_deg(metadata, origin, target):
    """Target bearing relative to robot heading; positive is left."""
    yaw = float((metadata.get("robot_pose") or {}).get("yaw_rad", 0.0))
    world_bearing = math.atan2(
        float(target[1]) - float(origin[1]),
        float(target[0]) - float(origin[0]),
    )
    return math.degrees(angle_difference(world_bearing, yaw))


class VlmPixelShadow(Node):
    def __init__(self, args):
        super().__init__("vlm_pixel_shadow")
        self.args = args
        self.lock = threading.Lock()
        self.latest_image = None
        self.latest_image_header = None
        self.latest_camera_info = None
        self.latest_cloud = None
        self.cloud_history = deque(maxlen=args.cloud_history_frames)
        self.cloud_snapshot_cache_key = None
        self.cloud_snapshot_cache = None
        self.busy = False
        self.turn_in_progress = False
        self.last_passage_xy = None
        self.turn_cancel = threading.Event()
        self.turn_check_ready = threading.Event()
        self.turn_check_lock = threading.Lock()
        self.turn_check_id = ""
        self.turn_check_response = None
        self.last_query_at = 0.0
        self.locked_result = None
        self.goal_published = False
        self.query_generation = 0
        self.active_cancel_event = None
        self.chat_history = []
        self.decision_history_world = []
        self.mission_context = {}
        self.mission_query_requested = False
        self.mission_request_mode = "navigation"
        self.force_inspect_next = False
        self.inspection_collecting = False
        self.inspection_frames = []
        self.inspection_clouds = deque(maxlen=300)
        self.inspection_yaw = None
        self.inspection_travel_deg = 0.0
        self.latest_odom_pose = None
        self.next_request_reason = "initial navigation request"
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        camera_info_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        status_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            Image, args.image_topic, self.image_callback, image_qos
        )
        self.create_subscription(
            CameraInfo,
            args.camera_info_topic,
            self.camera_info_callback,
            camera_info_qos,
        )
        self.create_subscription(
            PointCloud2,
            args.ground_cloud_topic,
            self.cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Odometry, "/LIO/odom_vehicle", self.odom_callback, qos_profile_sensor_data
        )
        self.create_subscription(
            String,
            args.mission_context_topic,
            self.mission_context_callback,
            status_qos,
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, args.marker_topic, marker_qos
        )
        self.image_pub = self.create_publisher(
            Image, args.image_output_topic, image_qos
        )
        self.status_pub = self.create_publisher(
            String, args.status_topic, status_qos
        )
        self.navigation_command_pub = self.create_publisher(
            String, "/planning/navigation_command", 10
        )
        self.turn_check_sub = self.create_subscription(
            String, "/planning/turn_check_result", self.turn_check_callback, status_qos
        )
        stream_qos = QoSProfile(
            depth=500,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.stream_pub = self.create_publisher(
            String, args.stream_topic, stream_qos
        )
        topdown_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.topdown_pub = self.create_publisher(
            Image, args.topdown_topic, topdown_qos
        )
        self.last_topdown_mtime_ns = None
        self.goal_pub = None
        self.mission_goal_pub = None
        self.approval_sub = None
        if args.drive:
            self.goal_pub = self.create_publisher(
                PoseStamped, args.goal_topic, 10
            )
            self.mission_goal_pub = self.create_publisher(
                PoseStamped, "/planning/mission_goal", 10
            )
            self.approval_sub = self.create_subscription(
                String,
                args.approval_topic,
                self.approval_callback,
                10,
            )
        self.create_timer(0.5, self.maybe_query)
        self.create_timer(0.5, self.publish_topdown_if_updated)
        self.get_logger().info(
            "VLM pixel shadow ready; one-shot drive=%s"
            % args.drive
        )

    def image_callback(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning("image rejected: %s" % exc)
            return
        with self.lock:
            self.latest_image = image
            self.latest_image_header = message.header
            locked_result = self.locked_result
            camera_info = self.latest_camera_info
            if (
                self.inspection_collecting
                and len(self.inspection_frames) < 8
                and self.inspection_travel_deg >= 45.0 * len(self.inspection_frames)
            ):
                self.inspection_frames.append(image.copy())
        if (
            locked_result is not None
            and camera_info is not None
            and locked_result.get("target_xyz")
        ):
            try:
                locked_result = self.reproject_locked_result(
                    locked_result, message.header, camera_info
                )
            except (
                TransformException,
                ValueError,
                cv2.error,
            ):
                locked_result = dict(locked_result)
                locked_result["projection_stale"] = True
                locked_result["camera_pixel"] = None
                locked_result["visible"] = False
            self.publish_result(
                locked_result, image, message.header, republish=True
            )
        elif (
            locked_result is not None
            and locked_result.get("control_mode") == "sport_turn"
        ):
            self.publish_result(
                locked_result, image, message.header, republish=True
            )
        else:
            self.image_pub.publish(
                bgr_to_image_message(
                    draw_forward_guidance(image, camera_info), message.header
                )
            )

    def camera_info_callback(self, message):
        with self.lock:
            self.latest_camera_info = message

    def mission_context_callback(self, message):
        try:
            context = json.loads(message.data)
        except (TypeError, json.JSONDecodeError):
            return
        if not isinstance(context, dict):
            return
        with self.lock:
            previous_id = self.mission_context.get("mission_id")
            self.mission_context = context
            if context.get("mission_id") != previous_id:
                self.last_passage_xy = None
                self.inspection_frames = []
                self.inspection_clouds.clear()
                self.inspection_collecting = False
                self.force_inspect_next = False
                self.mission_request_mode = "navigation"
            if context.get("instruction") and context.get("phase") in (
                "TARGET_FOUND",
                "EXPLORATION_EXHAUSTED",
                "ABORTED",
                "IDLE",
                "STOPPING",
            ):
                self.mission_query_requested = False
                self.inspection_frames.clear()
                self.inspection_clouds.clear()
                self.locked_result = None
                self.query_generation += 1
                if self.active_cancel_event is not None:
                    self.active_cancel_event.cancel()
            elif context.get("request"):
                request = context["request"]
                self.mission_request_mode = (
                    "inspection_decision" if request == "decide" else "navigation"
                )
                self.force_inspect_next = request == "inspect"
                self.last_query_at = 0.0
                self.locked_result = None
                self.goal_published = False
                self.query_generation += 1
                if self.active_cancel_event is not None:
                    self.active_cancel_event.cancel()
                self.mission_query_requested = True

    def odom_callback(self, message):
        pose = message.pose.pose
        rotation = quaternion_matrix(pose.orientation)
        yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
        position = np.array([pose.position.x, pose.position.y, pose.position.z])
        with self.lock:
            self.latest_odom_pose = (position, rotation, yaw)
            if self.inspection_collecting:
                if self.inspection_yaw is not None:
                    self.inspection_travel_deg += normalize_angle_delta(
                        yaw - self.inspection_yaw
                    )
                self.inspection_yaw = yaw

    def cloud_callback(self, message):
        received = time.monotonic()
        with self.lock:
            self.latest_cloud = message
            frame = (message, message.header, received)
            self.cloud_history.append(frame)
            if self.inspection_collecting:
                self.inspection_clouds.append(frame)

    def lidar_cloud_snapshot(self, query_time, inspection_history=None):
        """Freeze a local dual-LiDAR history for one camera decision."""
        stamp_key = int(query_time.nanoseconds)
        with self.lock:
            if (
                inspection_history is None
                and self.cloud_snapshot_cache_key == stamp_key
                and self.cloud_snapshot_cache is not None
            ):
                return self.cloud_snapshot_cache
            history = (
                list(self.cloud_history)
                if inspection_history is None
                else inspection_history
            )

        if not history:
            raise RuntimeError("no LiDAR cloud history is available")
        robot_transform, distance_tf_latest = self.lookup_transform(
            self.args.distance_frame, query_time
        )
        robot_origin = np.asarray(
            [
                robot_transform.transform.translation.x,
                robot_transform.transform.translation.y,
                robot_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        now = time.monotonic()
        local_radius = self.args.max_target_distance + 5.0
        chunks = []
        frame_count = 0
        latest_cloud_points = 0
        latest_cloud_age = None
        oldest_received = None
        newest_received = None
        for message, header, received in history:
            if (inspection_history is None
                    and now - received > self.args.cloud_history_seconds):
                continue
            try:
                points = np.asarray(
                    list(
                        point_cloud2.read_points(
                            message,
                            field_names=("x", "y", "z"),
                            skip_nans=True,
                        )
                    ),
                    dtype=np.float64,
                )
            except Exception:
                continue
            if points.ndim != 2 or points.shape[0] == 0:
                continue
            if header.frame_id == self.args.frame_id:
                points_world = points
            else:
                try:
                    transform = self.tf_buffer.lookup_transform(
                        self.args.frame_id,
                        header.frame_id,
                        Time.from_msg(header.stamp),
                        timeout=Duration(seconds=0.1),
                    )
                except (TransformException, ValueError):
                    continue
                rotation = quaternion_matrix(transform.transform.rotation)
                translation = np.asarray(
                    [
                        transform.transform.translation.x,
                        transform.transform.translation.y,
                        transform.transform.translation.z,
                    ],
                    dtype=np.float64,
                )
                points_world = points @ rotation.T + translation
            local = (
                np.hypot(
                    points_world[:, 0] - robot_origin[0],
                    points_world[:, 1] - robot_origin[1],
                )
                <= local_radius
            )
            points_world = points_world[local]
            if points_world.size == 0:
                continue
            chunks.append(points_world)
            frame_count += 1
            latest_cloud_points = int(points.shape[0])
            try:
                age = max(
                    0.0,
                    query_time.nanoseconds * 1e-9
                    - Time.from_msg(header.stamp).nanoseconds * 1e-9,
                )
                latest_cloud_age = round(age, 3)
            except Exception:
                latest_cloud_age = None
            oldest_received = (
                received
                if oldest_received is None
                else min(oldest_received, received)
            )
            newest_received = (
                received
                if newest_received is None
                else max(newest_received, received)
            )
        if not chunks:
            raise RuntimeError("local LiDAR cloud history is empty")
        points_world = np.concatenate(chunks, axis=0)
        snapshot = {
            "points_world": points_world,
            "robot_origin": robot_origin,
            "history_frames": frame_count,
            "cloud_points": int(len(points_world)),
            "latest_cloud_points": latest_cloud_points,
            "cloud_age_s": latest_cloud_age,
            "history_span_s": round(
                max(0.0, newest_received - oldest_received), 3
            ),
            "cloud_history_exact_tf": True,
            "distance_tf_latest": distance_tf_latest,
        }
        if inspection_history is None:
            with self.lock:
                self.cloud_snapshot_cache_key = stamp_key
                self.cloud_snapshot_cache = snapshot
        return snapshot

    def decision_history_snapshot(self):
        with self.lock:
            mission = dict(self.mission_context)
            stops = mission.get("stops") or []
            if stops:
                points = []
                for record in stops:
                    pose = record.get("pose") or []
                    if len(pose) >= 3:
                        points.append(
                            [float(pose[0]), float(pose[1]), float(pose[2])]
                        )
                return points
            return [list(point) for point in self.decision_history_world]

    def chat_history_snapshot(self):
        with self.lock:
            mission = dict(self.mission_context)
            stops = mission.get("stops") or []
            if mission.get("instruction") and stops:
                history = []
                for record in stops:
                    pose = record.get("pose") or []
                    if len(pose) < 4:
                        continue
                    content = "(%.2f, %.2f, %.2f, %.1f) | %s" % (
                        float(pose[0]),
                        float(pose[1]),
                        float(pose[2]),
                        float(pose[3]),
                        str(record.get("reason", "完成导航动作。")),
                    )
                    history.extend(
                        [
                            {
                                "role": "user",
                                "content": "记录完成的停靠点。",
                            },
                            {"role": "assistant", "content": content},
                        ]
                    )
                return history
            return [dict(message) for message in self.chat_history]

    def mission_context_snapshot(self):
        with self.lock:
            return dict(self.mission_context)

    def mission_history_prompt(self):
        context = self.mission_context_snapshot()
        instruction = str(context.get("instruction", "")).strip()
        if not instruction:
            return ""
        return MISSION_HISTORY_PROMPT.format(instruction=instruction)

    def mission_camera_prompt(self):
        history = self.mission_history_prompt()
        if not history:
            return ""
        context = self.mission_context_snapshot()
        lines = [
            "Choose the next navigation action for this task.",
            "Use camera pixels only; the top-down image is context.",
            "Do not choose a point already on the recorded route.",
        ]
        junction = context.get("current_junction") or {}
        summary = str(junction.get("summary", "")).strip()
        if summary:
            lines.append("Current junction: %s" % summary)
        with self.lock:
            has_passage = self.last_passage_xy is not None
        if has_passage:
            lines.append(
                "The magenta cross on the top-down map is the passage just selected. "
                "If it is visible from the camera now, choose a floor point leading into it."
            )
        if context.get("rejected_turn") is not None:
            lines.append(
                "A turn was blocked. Prefer a nearby clearly visible floor point "
                "(roughly 0.6-2 meters). If no such point is visible, output topdown."
            )
        return "\n".join(lines)

    def current_navigation_metadata(self):
        path = Path(self.args.navigation_metadata_path)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def record_approved_decision(
        self, result, request_reason, navigation_metadata
    ):
        if self.mission_context_snapshot().get("instruction"):
            result["mission_history"] = "managed by Mission Manager"
            return
        if not result.get("walkable"):
            return
        snapshot = navigation_metadata.get("snapshot") or {}
        decision_time = (
            snapshot.get("captured_at")
            or datetime.now().astimezone().isoformat(timespec="seconds")
        )
        turn_deg = result.get("turn_delta_deg")
        is_turn = result.get("control_mode") == "sport_turn"
        if is_turn:
            assistant_data = {
                "time": decision_time,
                "turn_delta_deg": round(float(turn_deg), 2),
            }
        else:
            if not result.get("target_xyz"):
                return
            world_point = [
                round(float(value), 4) for value in result["target_xyz"]
            ]
            assistant_data = {
                "time": decision_time,
                "world_xyz": world_point,
            }
        assistant_content = json.dumps(
            assistant_data,
            separators=(",", ":"),
        )
        user_content = (
            "%s Navigation request: %s."
            % (
                (
                    "The camera was blocked. Choose an in-place turn."
                    if is_turn
                    else "Choose the next walkable point."
                ),
                request_reason,
            )
        )
        with self.lock:
            self.chat_history.extend(
                [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ]
            )
            # Only approved decisions enter action memory, and only the newest
            # entries are sent back to the model.
            self.chat_history = self.chat_history[-16:]
            if not is_turn:
                self.decision_history_world.append(world_point)
                self.decision_history_world = (
                    self.decision_history_world[-200:]
                )
            self.next_request_reason = "next navigation decision"
        if is_turn:
            result["turn_decision"] = assistant_data
        else:
            result["world_decision"] = assistant_data
        result["chat_history_messages"] = len(self.chat_history)

    def publish_topdown_if_updated(self):
        path = Path(self.args.topdown_image_path)
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            return
        if mtime_ns == self.last_topdown_mtime_ns:
            return
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            return
        with self.lock:
            recent_result = (
                dict(self.locked_result)
                if self.locked_result is not None
                else None
            )
        image = self.publish_topdown_result(
            recent_result, image=image, publish=False
        )
        self.publish_topdown_image(image)
        self.last_topdown_mtime_ns = mtime_ns

    def publish_topdown_image(self, image):
        message = Image()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        message.height = int(image.shape[0])
        message.width = int(image.shape[1])
        message.encoding = "bgr8"
        message.is_bigendian = 0
        message.step = message.width * 3
        message.data = np.ascontiguousarray(image).tobytes()
        self.topdown_pub.publish(message)

    def publish_topdown_result(self, result, image=None, publish=True, metadata=None):
        if image is None:
            image = cv2.imread(
                str(self.args.topdown_image_path), cv2.IMREAD_COLOR
            )
        if image is None:
            return None
        if metadata is None:
            metadata = self.current_navigation_metadata()
        image = overlay_decision_history(image, metadata, self.decision_history_snapshot())
        passage = (result or {}).get("passage_xy")
        if passage is not None:
            pixel = world_xyz_to_topdown_pixel(passage, image.shape[1::-1], metadata)
            if pixel is not None:
                cv2.drawMarker(image, pixel, (0, 165, 255), cv2.MARKER_CROSS, 22, 2)
        if (
            (result or {}).get("walkable")
            and (result or {}).get("control_mode") in ("sport_turn", "junction_branch")
        ):
            robot_pose = metadata.get("robot_pose") or {}
            center = None
            if "x" in robot_pose and "y" in robot_pose:
                center = world_xyz_to_topdown_pixel(
                    [robot_pose["x"], robot_pose["y"]],
                    (image.shape[1], image.shape[0]),
                    metadata,
                )
            if center is None:
                center = (image.shape[1] // 2, image.shape[0] // 2)
            if metadata.get("map_orientation") == "world_fixed":
                start_angle = -float(robot_pose.get("yaw_rad", 0.0))
            else:
                start_angle = -math.pi / 2.0
            turn_rad = math.radians(
                float((result or {}).get("turn_delta_deg", 0.0))
            )
            radius = max(12, int(round(image.shape[1] * 0.09)))
            arc = []
            for index in range(33):
                angle = (
                    start_angle
                    - turn_rad * index / 32.0
                )
                arc.append(
                    [
                        int(round(center[0] + radius * math.cos(angle))),
                        int(round(center[1] + radius * math.sin(angle))),
                    ]
                )
            cv2.polylines(
                image,
                [np.asarray(arc, dtype=np.int32)],
                False,
                (0, 165, 255),
                4,
                cv2.LINE_AA,
            )
            cv2.circle(
                image,
                tuple(arc[-1]),
                7,
                (0, 165, 255),
                -1,
                cv2.LINE_AA,
            )
        pixel = (result or {}).get("map_pixel")
        if (result or {}).get("walkable") and pixel:
            u, v = int(pixel[0]), int(pixel[1])
            cv2.circle(image, (u, v), 20, (0, 80, 255), 4, cv2.LINE_AA)
            cv2.line(image, (u - 30, v), (u - 12, v), (0, 80, 255), 3)
            cv2.line(image, (u + 12, v), (u + 30, v), (0, 80, 255), 3)
            cv2.line(image, (u, v - 30), (u, v - 12), (0, 80, 255), 3)
            cv2.line(image, (u, v + 12), (u, v + 30), (0, 80, 255), 3)
        if publish:
            self.publish_topdown_image(image)
        return image

    def publish_stream_event(self, event):
        self.stream_pub.publish(
            String(data=json.dumps(event, ensure_ascii=False))
        )

    def maybe_query(self):
        with self.lock:
            if self.args.lock_target and self.locked_result is not None:
                return
            mission = dict(self.mission_context)
            if (
                mission.get("instruction")
                and not self.mission_query_requested
            ):
                return
        now = time.monotonic()
        if now - self.last_query_at < self.args.interval:
            return
        with self.lock:
            if (
                self.turn_in_progress
                or self.busy
                or self.latest_image is None
                or self.latest_camera_info is None
                or self.latest_cloud is None
            ):
                return
            query_generation = self.query_generation
            request_reason = self.next_request_reason
            request_mode = self.mission_request_mode
            cancel_event = QueryCancellation()
            self.active_cancel_event = cancel_event
            self.busy = True
            self.last_query_at = now
            self.mission_query_requested = False
        threading.Thread(
            target=self.query_worker,
            args=(
                query_generation,
                request_reason,
                request_mode,
                cancel_event,
            ),
            name="vlm-pixel-query",
            daemon=True,
        ).start()

    def query_worker(
        self,
        query_generation,
        request_reason,
        request_mode,
        cancel_event,
    ):
        try:
            if request_mode == "inspection_decision":
                topdown, navigation_metadata, header = self.inspection_map()
                result = self.query_inspection(topdown, navigation_metadata, cancel_event)
                with self.lock:
                    if cancel_event.is_set() or query_generation != self.query_generation:
                        return
                    image = self.latest_image.copy()
                    if result_has_control(result) and self.args.lock_target:
                        result["locked"] = True
                        result["approval_required"] = bool(self.goal_pub)
                        result["candidate_id"] = str(time.time_ns())
                        self.locked_result = result
                self.publish_result(
                    result, image, header, topdown=topdown, metadata=navigation_metadata,
                )
                return

            # Every VLM request is an on-demand observation. The five-second
            # point-cloud window is already in Go2 memory, so this renders a
            # snapshot without starting another scan.
            self.get_logger().info(
                "Capturing a fresh navigation snapshot for query generation %d"
                % query_generation
            )
            (
                navigation_camera_path,
                navigation_topdown_path,
                navigation_metadata,
            ) = self.prepare_navigation_context()
            navigation_prompt_path = Path(
                self.args.navigation_prompt_path
            )
            if cancel_event.is_set():
                raise QueryCancelled("VLM generation cancelled during snapshot")
            planner_context = {
                "forward_travel_m": navigation_metadata.get(
                    "forward_travel_m"
                ),
                "left_travel_m": navigation_metadata.get("left_travel_m"),
                "right_travel_m": navigation_metadata.get("right_travel_m"),
                "open_sectors": navigation_metadata.get("open_sectors"),
            }
            self.get_logger().info(
                "SCAN context retained for safety only; VLM decides whether "
                "the top-down view is needed"
            )
            self.get_logger().info(
                "Navigation snapshot sequence %s refreshed"
                % navigation_metadata.get("snapshot_sequence")
            )
            with self.lock:
                if cancel_event.is_set() or query_generation != self.query_generation:
                    return
                if self.latest_image is None or self.latest_camera_info is None:
                    raise RuntimeError("camera frame unavailable after snapshot")
                image = self.latest_image.copy()
                header = self.latest_image_header
                camera_info = self.latest_camera_info
                force_inspection = self.force_inspect_next
                self.force_inspect_next = False
            if force_inspection:
                result = self.inspection_candidate_result(
                    {
                        "inspect": 360,
                        "reason": "任務流程要求重新環視當前路口。",
                    },
                    0.0,
                    navigation_metadata=navigation_metadata,
                )
                result["approval_required"] = bool(self.goal_pub)
                with self.lock:
                    if self.args.lock_target:
                        result["locked"] = True
                        result["candidate_id"] = str(time.time_ns())
                        self.locked_result = result
                self.publish_result(result, image, header)
                return
            result = self.query(
                image,
                header,
                camera_info,
                navigation_camera_path,
                navigation_topdown_path,
                navigation_prompt_path,
                navigation_metadata,
                query_generation,
                cancel_event,
            )
            query_images = list(result.pop("query_images", []))
            point_selection_images = list(
                result.pop("point_selection_images", query_images)
            )
            query_requests = list(result.pop("query_requests", []))
            system_prompt_name = result.pop(
                "query_system_prompt_name", "unknown"
            )
            navigation_mode = result.get("navigation_mode", "camera")
            result["navigation_context"] = {
                "images": query_images,
                "point_selection_images": point_selection_images,
                "requests": query_requests,
                "prompt": str(navigation_prompt_path),
                "system_prompt": str(
                    self.args.navigation_system_prompt_path
                ),
                "system_prompt_name": system_prompt_name,
                "navigation_mode": navigation_mode,
                "planner_context": planner_context,
                "snapshot_sequence": navigation_metadata.get(
                    "snapshot_sequence"
                ),
                "captured_at": (
                    navigation_metadata.get("snapshot") or {}
                ).get("captured_at"),
                "robot_pose": navigation_metadata.get("robot_pose"),
                "range_m": navigation_metadata.get("range_m"),
            }
            with self.lock:
                superseded = query_generation != self.query_generation
                has_control = result_has_control(result)
                if not superseded and (
                    self.args.lock_target
                    and result.get("ok")
                    and result.get("walkable")
                    and has_control
                ):
                    result["locked"] = True
                    result["candidate_id"] = str(time.time_ns())
                    self.locked_result = result
            if superseded:
                self.get_logger().info(
                    "Discarded superseded VLM result after a reselect request"
                )
                return
            if result.get("locked"):
                if result.get("pixel"):
                    self.get_logger().info(
                        "VLM %s target locked at (%d,%d); "
                        "use the RViz reselect button to choose another"
                        % (
                            navigation_mode,
                            result["pixel"][0],
                            result["pixel"][1],
                        )
                    )
                if self.goal_pub is not None:
                    result["approval_required"] = True
                    self.get_logger().info(
                        "Waiting for RViz approval before sending the SCAN goal"
                    )
            self.publish_result(result, image, header)
        except QueryCancelled:
            self.get_logger().info(
                "VLM generation interrupted by reselect"
            )
        except Exception as exc:
            if cancel_event.is_set():
                return
            result = {
                "ok": False,
                "error": str(exc),
                "goal_publishing": False,
                "unix_time": time.time(),
            }
            self.status_pub.publish(
                String(data=json.dumps(result, ensure_ascii=False))
            )
            self.get_logger().warning("VLM pixel query failed: %s" % exc)
            self.publish_stream_event(
                {"type": "error", "text": str(exc)}
            )
        finally:
            with self.lock:
                self.busy = self.turn_in_progress
                if self.active_cancel_event is cancel_event:
                    self.active_cancel_event = None

    def publish_goal(self, result):
        target = result["target_xyz"]
        goal = PoseStamped()
        goal.header.frame_id = self.args.frame_id
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = float(target[0])
        goal.pose.position.y = float(target[1])
        goal.pose.position.z = 0.0
        goal.pose.orientation.w = 1.0
        stamp = goal.header.stamp
        result["goal_id"] = "%d:%d" % (stamp.sec, stamp.nanosec)
        self.goal_published = True
        with self.lock:
            self.last_passage_xy = None
        result["goal_publishing"] = True
        mission = bool(self.mission_context_snapshot().get("instruction"))
        result["goal_topic"] = "/planning/mission_goal" if mission else self.args.goal_topic
        self.status_pub.publish(String(data=json.dumps(result, ensure_ascii=False)))
        (self.mission_goal_pub if mission else self.goal_pub).publish(goal)
        self.get_logger().info(
            "Published one-shot VLM goal to %s: [%.3f, %.3f, 0.000]"
            % (
                result["goal_topic"],
                goal.pose.position.x,
                goal.pose.position.y,
            )
        )

    def turn_check_callback(self, message):
        try:
            result = json.loads(message.data)
        except json.JSONDecodeError:
            return
        with self.lock:
            if isinstance(result, dict) and result.get("request_id") == self.turn_check_id:
                self.turn_check_response = result
                self.turn_check_ready.set()

    def check_turn(self, turn_deg, cancel_event):
        with self.turn_check_lock:
            return self._request_turn_check(turn_deg, cancel_event)

    def _request_turn_check(self, turn_deg, cancel_event):
        with self.lock:
            self.turn_check_id = str(time.time_ns())
            self.turn_check_ready.clear()
            self.turn_check_response = None
        self.navigation_command_pub.publish(
            String(data=f"check_turn {self.turn_check_id} {turn_deg}")
        )
        deadline = time.monotonic() + 2.5
        while not self.turn_check_ready.wait(0.1):
            if cancel_event.is_set() or time.monotonic() >= deadline:
                return None, "转向已取消或未收到 SCAN 扫掠检查回执。"
        if cancel_event.is_set():
            return None, "转向已取消。"
        return self.turn_check_response["ok"], self.turn_check_response["reason"]

    def run_sport_turn(self, turn_deg, yaw_rate):
        clear, detail = self.check_turn(turn_deg, self.turn_cancel)
        if not clear:
            return False, detail, True
        direction = "left" if turn_deg > 0.0 else "right"
        command = [
            str(self.args.turn_script),
            "--direction",
            direction,
            "--angle-deg",
            "%.2f" % abs(turn_deg),
            "--yaw-rate",
            "%.3f" % yaw_rate,
            "--rate-hz",
            "%.1f" % self.args.turn_command_rate,
            "--watch-stdin",
        ]
        try:
            with tempfile.TemporaryFile() as output, subprocess.Popen(
                command, cwd=str(LOCAL_WS), stdin=subprocess.PIPE,
                stdout=output, stderr=subprocess.STDOUT,
            ) as turn:
                deadline = time.monotonic() + self.args.turn_timeout
                while turn.poll() is None:
                    if self.turn_cancel.is_set() or time.monotonic() >= deadline:
                        turn.stdin.close()
                        try:
                            turn.wait(timeout=3.5)
                        except subprocess.TimeoutExpired:
                            turn.kill()
                        return False, "转向已取消或超时。", False
                    try:
                        turn.stdin.write(b".")
                        turn.stdin.flush()
                    except BrokenPipeError:
                        break
                    self.turn_cancel.wait(0.25)
                return_code = turn.wait(timeout=3.5)
                output.seek(max(0, output.tell() - 1200))
                detail = output.read().decode(errors="replace").strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, str(exc), False
        if return_code:
            return False, "turn script exited with %d: %s" % (return_code, detail), False
        return True, detail, False

    def execute_sport_turn(self, result):
        turn_deg = float(result["turn_delta_deg"])
        direction = "left" if turn_deg > 0.0 else "right"
        self.get_logger().info(
            "Executing approved in-place turn: %s %.2f deg"
            % (direction, abs(turn_deg))
        )
        success, detail, rejected = False, "", False
        try:
            success, detail, rejected = self.run_sport_turn(turn_deg, self.args.turn_yaw_rate)
        finally:
            with self.lock:
                if success:
                    self.last_passage_xy = result.get("passage_xy")
                self.locked_result = None
                self.goal_published = False
                self.last_query_at = 0.0
                self.last_topdown_mtime_ns = None
                self.query_generation += 1
                self.next_request_reason = (
                    "fresh camera decision after approved in-place turn"
                )
                self.turn_in_progress = False
                self.busy = False
            markers = MarkerArray()
            clear = Marker()
            clear.action = Marker.DELETEALL
            clear.header.frame_id = self.args.frame_id
            clear.header.stamp = self.get_clock().now().to_msg()
            markers.markers.append(clear)
            self.marker_pub.publish(markers)
            event = {
                "type": "turn_done" if success else "turn_failed",
                "turn_delta_deg": round(turn_deg, 2),
                "direction": direction,
                "detail": detail,
            }
            self.publish_stream_event(event)
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": success,
                            "turn_executing": False,
                            "turn_completed": success,
                            "mission_event": (
                                "turn_rejected" if rejected else
                                ("turn_completed" if success else "turn_failed")
                            ),
                            "control_mode": result.get("control_mode"),
                            "turn_delta_deg": round(turn_deg, 2),
                            "reason": result.get(
                                "reason",
                                "原地转向完成。",
                            ),
                            "detail": detail,
                        },
                        ensure_ascii=False,
                    )
                )
            )
        if success:
            self.get_logger().info(
                "In-place turn completed; requesting a fresh camera decision"
            )
        else:
            self.get_logger().warning(
                "In-place turn failed; requesting a fresh camera decision: %s"
                % detail
            )

    def execute_inspection(self, result):
        reason = str(
            result.get("reason")
            or "操作员批准360度环视。"
        ).strip()
        with self.lock:
            self.inspection_frames = []
            self.inspection_clouds.clear()
            self.inspection_collecting = True
            self.inspection_yaw = (
                self.latest_odom_pose[2] if self.latest_odom_pose is not None else None
            )
            self.inspection_travel_deg = 0.0
        self.get_logger().info(
            "Executing approved 360-degree inspection at %.2f rad/s"
            % self.args.inspect_yaw_rate
        )
        success, detail, rejected = False, "", False
        try:
            success, detail, rejected = self.run_sport_turn(360.0, self.args.inspect_yaw_rate)
        finally:
            with self.lock:
                self.inspection_collecting = False
                frame_count = len(self.inspection_frames)
                travel_deg = self.inspection_travel_deg
                has_clouds = bool(self.inspection_clouds)
                self.locked_result = None
                self.goal_published = False
                self.last_query_at = 0.0
                self.last_topdown_mtime_ns = None
                self.query_generation += 1
                self.turn_in_progress = False
                self.busy = False
                self.mission_query_requested = False
            if success and (frame_count != 8 or travel_deg < 345.0 or not has_clouds):
                success = False
                detail = "环视数据不完整（转角 %.1f 度，相机 %d 帧）" % (
                    travel_deg, frame_count
                )
            markers = MarkerArray()
            clear = Marker()
            clear.action = Marker.DELETEALL
            clear.header.frame_id = self.args.frame_id
            clear.header.stamp = self.get_clock().now().to_msg()
            markers.markers.append(clear)
            self.marker_pub.publish(markers)
            self.publish_stream_event(
                {
                    "type": (
                        "inspection_done"
                        if success
                        else "inspection_failed"
                    ),
                    "frame_count": frame_count,
                    "detail": detail,
                }
            )
            if success:
                self.publish_mission_event(
                    "inspect_completed",
                    reason,
                    control_mode="inspect_360",
                    inspect_completed=True,
                    camera_frame_count=frame_count,
                )
            elif rejected:
                self.publish_mission_event(
                    "turn_rejected", detail, ok=False,
                    control_mode="inspect_360", turn_delta_deg=360.0,
                )
            else:
                self.publish_mission_event(
                    "inspect_failed",
                    "360度环视失败：%s" % detail,
                    ok=False,
                    control_mode="inspect_360",
                )

    def publish_mission_event(self, event, reason, **values):
        payload = {
            "ok": bool(values.pop("ok", True)),
            "mission_event": str(event),
            "reason": str(reason or "").strip(),
            "unix_time": time.time(),
        }
        payload.update(values)
        self.status_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False))
        )

    def prepare_fresh_query(
        self,
        mode,
        reason,
        force_inspect=False,
    ):
        with self.lock:
            if self.turn_in_progress:
                self.get_logger().warning(
                    "Navigation request ignored while a turn is executing"
                )
                return None
            had_target = self.locked_result is not None
            cancel_event = self.active_cancel_event
            self.locked_result = None
            self.goal_published = False
            self.last_query_at = 0.0
            self.last_topdown_mtime_ns = None
            self.query_generation += 1
            self.next_request_reason = reason
            self.mission_request_mode = mode
            self.mission_query_requested = True
            self.force_inspect_next = bool(force_inspect)
            if cancel_event is not None:
                cancel_event.cancel()
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        self.marker_pub.publish(markers)
        return had_target

    def approval_callback(self, message):
        command = message.data.strip()
        candidate_id = None
        if command.startswith("{"):
            try:
                approval = json.loads(command)
            except json.JSONDecodeError:
                return
            if not isinstance(approval, dict) or not isinstance(approval.get("command"), str):
                return
            command = approval.get("command", "")
            candidate_id = approval.get("candidate_id")
        command = command.lower()
        if command == "clear_memory":
            with self.lock:
                self.last_passage_xy = None
                self.chat_history.clear()
                self.decision_history_world.clear()
                self.next_request_reason = "operator cleared VLM memory"
                self.last_topdown_mtime_ns = None
            image = cv2.imread(
                str(self.args.topdown_image_path), cv2.IMREAD_COLOR
            )
            if image is not None:
                self.publish_topdown_image(image)
            self.publish_stream_event({"type": "memory_cleared"})
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "memory_cleared": True,
                            "history_messages": 0,
                            "decision_points": 0,
                        }
                    )
                )
            )
            self.get_logger().info(
                "RViz cleared VLM chat memory and decision-map history"
            )
            return

        if command in ("reselect", "inspect"):
            mission_phase = self.mission_context_snapshot().get("phase")
            if mission_phase in {
                "STOPPING", "ABORTED", "TARGET_FOUND", "EXPLORATION_EXHAUSTED",
                "MOVING", "BACKTRACK_APPROVAL", "BACKTRACKING", "RECOVERING",
            }:
                return
            retry_inspection = (
                command == "reselect"
                and mission_phase == "JUNCTION_DECISION"
            )
            had_target = self.prepare_fresh_query(
                "inspection_decision" if retry_inspection else "navigation",
                (
                    "mission requested a fresh camera decision"
                    if command == "reselect"
                    else "mission requested a 360-degree inspection check"
                ),
                force_inspect=command == "inspect",
            )
            if had_target is None:
                return
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "approval_required": False,
                            "reselecting": True,
                            "had_target": had_target,
                            "mission_event": (
                                "inspection_check_requested"
                                if command == "inspect"
                                else ""
                            ),
                        }
                    )
                )
            )
            self.get_logger().info(
                "Fresh camera+top-down snapshot requested for %s"
                % command
            )
            return

        if command == "hold":
            with self.lock:
                self.turn_cancel.set()
                cancel_event = self.active_cancel_event
                self.mission_query_requested = False
                self.locked_result = None
                self.goal_published = False
                if cancel_event is not None:
                    cancel_event.cancel()
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "approval_required": False,
                            "held": True,
                        }
                    )
                )
            )
            return

        if command != "approve":
            self.get_logger().warning(
                "Ignoring unknown VLM approval command: %s" % command
            )
            return

        with self.lock:
            if self.locked_result is None:
                self.get_logger().warning(
                    "Approval ignored: no VLM target is locked"
                )
                return
            if self.mission_context.get("instruction") and (
                candidate_id is None
                or candidate_id != self.locked_result.get("candidate_id")
            ):
                return
            if self.goal_published:
                self.get_logger().warning(
                    "Approval ignored: this VLM target was already sent"
                )
                return
            # An early streaming coordinate can be approved while the model is
            # still generating its trailing text. Invalidate that request so
            # its final result cannot overwrite the approved action.
            cancel_event = self.active_cancel_event
            if cancel_event is not None:
                self.query_generation += 1
                cancel_event.cancel()
            self.locked_result = dict(self.locked_result)
            self.locked_result["approval_required"] = False
            self.locked_result["approved"] = True
            approved_result = dict(self.locked_result)
            control_mode = approved_result.get("control_mode")
            is_sport_turn = control_mode == "sport_turn"
            is_inspection = control_mode == "inspect_360"
            is_branch_turn = control_mode == "junction_branch"
            is_target = control_mode == "target_candidate"
            if is_sport_turn or is_inspection or is_branch_turn:
                self.turn_cancel.clear()
                self.goal_published = True
                self.turn_in_progress = True
                self.busy = True

        if is_target:
            reason = str(
                approved_result.get("reason")
                or "操作员确认已看到任务目标。"
            ).strip()
            self.publish_mission_event(
                "target_approved",
                reason,
                control_mode="target_candidate",
                approved=True,
            )
            with self.lock:
                self.locked_result = None
                self.goal_published = False
            return

        if is_inspection:
            self.publish_mission_event(
                "inspect_executing",
                approved_result.get("reason")
                or "操作员批准360度环视。",
                control_mode="inspect_360",
            )
            threading.Thread(
                target=self.execute_inspection,
                args=(approved_result,),
                name="vlm-inspection-turn",
                daemon=True,
            ).start()
            return

        if is_branch_turn and abs(approved_result["turn_delta_deg"]) < 0.5:
            with self.lock:
                self.locked_result = None
                self.goal_published = self.turn_in_progress = self.busy = False
            self.publish_mission_event("branch_approved", approved_result.get("reason"))
            return

        if is_sport_turn or is_branch_turn:
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "ok": True,
                            "approval_required": False,
                            "turn_executing": True,
                            "mission_event": "turn_executing",
                            "control_mode": control_mode,
                            "turn_delta_deg": approved_result["turn_delta_deg"],
                            "reason": approved_result.get("reason", ""),
                        }
                    )
                )
            )
            self.record_approved_decision(
                approved_result,
                "operator approved",
                {
                    "snapshot": {
                        "captured_at": (
                            approved_result.get("navigation_context") or {}
                        ).get("captured_at")
                    }
                },
            )
            threading.Thread(
                target=self.execute_sport_turn,
                args=(approved_result,),
                name="vlm-sport-turn",
                daemon=True,
            ).start()
            return
        self.record_approved_decision(
            approved_result,
            "operator approved",
            {
                "snapshot": {
                    "captured_at": (
                        approved_result.get("navigation_context") or {}
                    ).get("captured_at")
                }
            },
        )
        approved_result["mission_event"] = "goal_publishing"
        self.publish_goal(approved_result)

    def prepare_navigation_context(self):
        camera_path = Path(self.args.navigation_camera_image)
        topdown_path = Path(self.args.navigation_topdown_image)
        metadata_path = Path(self.args.navigation_metadata_path)
        script = Path(self.args.navigation_snapshot_script)
        if not script.is_file():
            raise RuntimeError(
                "camera+top-down snapshot script is missing: %s" % script
            )
        completed = subprocess.run(
            [str(script)],
            cwd=str(LOCAL_WS),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=self.args.navigation_snapshot_timeout,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                "camera+top-down snapshot failed: %s" % detail[-600:]
            )

        if not (
            camera_path.is_file()
            and topdown_path.is_file()
            and metadata_path.is_file()
        ):
            raise RuntimeError(
                "camera+top-down snapshot did not produce images and metadata"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return (
            camera_path,
            topdown_path,
            metadata,
        )

    def camera_decision_to_result(
        self,
        decision,
        image,
        header,
        camera_info,
        elapsed_ms,
        preliminary=False,
        navigation_metadata=None,
    ):
        """Reuse the original camera-ray and LiDAR-ground back-projection."""
        metadata = navigation_metadata or {}
        if int(decision.get("inspect", 0) or 0) == 360:
            return self.inspection_candidate_result(
                decision,
                elapsed_ms,
                preliminary=preliminary,
                navigation_metadata=metadata,
            )
        if int(decision.get("target_found", 0) or 0) == 1:
            return self.target_candidate_result(
                decision,
                elapsed_ms,
                preliminary=preliminary,
                navigation_metadata=metadata,
            )
        if decision.get("map_x") is None or decision.get("map_y") is None:
            raise RuntimeError("VLM camera decision has no image point")
        x_norm = float(decision["map_x"])
        y_norm = float(decision["map_y"])
        if x_norm > 1.0 or y_norm > 1.0:
            x_norm /= max(1, image.shape[1] - 1)
            y_norm /= max(1, image.shape[0] - 1)
        if not (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
            raise RuntimeError("VLM camera point is outside the image")
        u = min(
            image.shape[1] - 1,
            max(0, int(round(x_norm * (image.shape[1] - 1)))),
        )
        v = min(
            image.shape[0] - 1,
            max(0, int(round(y_norm * (image.shape[0] - 1)))),
        )

        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(camera_info.d, dtype=np.float64).reshape(-1, 1)
        normalized = cv2.fisheye.undistortPoints(
            np.asarray([[[float(u), float(v)]]], dtype=np.float64),
            camera_matrix,
            distortion,
        ).reshape(2)
        ray_camera = np.asarray(
            [normalized[0], normalized[1], 1.0], dtype=np.float64
        )
        ray_camera /= np.linalg.norm(ray_camera)

        camera_frame = header.frame_id or camera_info.header.frame_id
        query_time = Time.from_msg(header.stamp)
        cloud_snapshot = self.lidar_cloud_snapshot(query_time)
        transform, tf_latest = self.lookup_transform(
            camera_frame, query_time
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        camera_origin = np.asarray(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        ray_world = rotation @ ray_camera
        ray_world /= np.linalg.norm(ray_world)

        ground_normal, ground_offset, ground_debug = self.ground_plane(
            cloud_snapshot
        )
        ground_intersection = intersect_ground(
            camera_origin, ray_world, ground_normal, ground_offset, self.args.min_camera_target_range
        )
        target, target_debug = self.lidar_target_for_ray(
            camera_origin,
            ray_world,
            ground_normal,
            ground_offset,
            ground_intersection,
            camera_frame,
            query_time,
            camera_info,
            np.asarray([u, v], dtype=np.float64),
            cloud_snapshot,
        )

        distance_transform, distance_tf_latest = self.lookup_transform(
            self.args.distance_frame, query_time
        )
        robot_origin = np.asarray(
            [
                distance_transform.transform.translation.x,
                distance_transform.transform.translation.y,
                distance_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        target_distance = math.hypot(
            float(target[0] - robot_origin[0]),
            float(target[1] - robot_origin[1]),
        )
        if target_distance > self.args.max_target_distance:
            raise RuntimeError(
                "selected camera target is too far from dog center: "
                "%.3f m > %.3f m"
                % (target_distance, self.args.max_target_distance)
            )
        bearing_deg = target_bearing_deg(metadata, robot_origin, target)
        action = action_from_bearing(bearing_deg)
        camera_projection = self.reproject_locked_result(
            {"target_xyz": [float(value) for value in target]},
            header,
            camera_info,
        )
        map_pixel = None
        map_pixel_normalized = None
        panel_box = metadata.get("map_panel_box")
        if isinstance(panel_box, (list, tuple)) and len(panel_box) == 4:
            map_size = (
                int(panel_box[2]) - int(panel_box[0]),
                int(panel_box[3]) - int(panel_box[1]),
            )
            map_pixel = world_xyz_to_topdown_pixel(
                target, map_size, metadata
            )
            if map_pixel is not None:
                map_pixel_normalized = [
                    round(map_pixel[0] / max(1, map_size[0] - 1), 5),
                    round(map_pixel[1] / max(1, map_size[1] - 1), 5),
                ]
        result = {
            "ok": True,
            "walkable": True,
            "goal_publishing": False,
            "pixel": [u, v],
            "pixel_source": "camera_ground",
            "pixel_normalized": [round(x_norm, 5), round(y_norm, 5)],
            "camera_pixel": [u, v],
            "camera_visible": bool(camera_projection.get("visible")),
            "map_pixel": map_pixel,
            "map_pixel_normalized": map_pixel_normalized,
            "target_xyz": [round(float(value), 4) for value in target],
            "camera_origin": [
                round(float(value), 4) for value in camera_origin
            ],
            "robot_origin": [
                round(float(value), 4) for value in robot_origin
            ],
            "range_origin": self.args.distance_frame,
            "ray_camera": [round(float(value), 6) for value in ray_camera],
            "ray_world": [round(float(value), 6) for value in ray_world],
            "ground_intersection_xyz": [
                round(float(value), 4) for value in ground_intersection
            ],
            "target_distance_m": round(target_distance, 3),
            "target_source": target_debug["source"],
            "lidar_target": target_debug,
            "ground_plane": ground_debug,
            "target_bearing_deg": round(bearing_deg, 2),
            "recommended_action": action,
            "heading_delta_deg": round(
                normalize_turn_delta_deg(action, bearing_deg), 2
            ),
            "suggested_forward_distance_m": round(target_distance, 3),
            "control_mode": "scan_goal",
            "scene": "vlm_camera_ground",
            "locked": False,
            "confidence": 1.0,
            "reason": str(
                decision.get("reason")
                or "VLM selected a ground point in the front camera."
            ).strip(),
            "tf_latest": tf_latest,
            "distance_tf_latest": distance_tf_latest,
            "elapsed_ms": round(elapsed_ms, 1),
        }
        if preliminary:
            result["preliminary"] = True
        return result

    def target_candidate_result(
        self,
        decision,
        elapsed_ms,
        preliminary=False,
        navigation_metadata=None,
    ):
        del navigation_metadata
        reason = str(
            decision.get("reason")
            or "VLM認為任務目標已出現在前方畫面。"
        ).strip()
        result = {
            "ok": True,
            "walkable": True,
            "goal_publishing": False,
            "pixel": None,
            "pixel_source": "target_candidate",
            "camera_pixel": None,
            "camera_visible": True,
            "map_pixel": None,
            "target_xyz": None,
            "target_distance_m": None,
            "target_source": "vlm_target_check",
            "recommended_action": "stop",
            "heading_delta_deg": 0.0,
            "control_mode": "target_candidate",
            "scene": "requested_target_visible",
            "locked": False,
            "confidence": 1.0,
            "reason": reason,
            "mission_event": "target_candidate",
            "elapsed_ms": round(elapsed_ms, 1),
        }
        if preliminary:
            result["preliminary"] = True
        return result

    def topdown_decision_to_turn_result(
        self,
        decision,
        view_range,
        elapsed_ms,
        preliminary=False,
        navigation_metadata=None,
    ):
        """Build an in-place turn toward the chosen passage."""
        metadata = navigation_metadata
        if decision.get("blocked"):
            return {
                "ok": True, "walkable": False, "mission_event": "motion_blocked",
                "reason": decision.get("reason") or "俯视图中未找到连续通道。",
            }
        if decision.get("map_x") is None or decision.get("map_y") is None:
            raise RuntimeError("VLM top-down decision has no passage point")
        turn_deg, passage_xy = passage_heading(decision, metadata, view_range)
        if abs(turn_deg) < 0.5:
            return {
                "ok": True, "walkable": False, "mission_event": "motion_blocked",
                "reason": "通道已在正前方，等待相机重新选点。",
            }
        robot_pose = metadata.get("robot_pose") or {}
        if not all(
            key in robot_pose
            for key in ("x", "y", "z", "yaw_rad")
        ):
            raise RuntimeError("top-down map has no robot pose")
        robot_origin = np.asarray(
            [
                float(robot_pose["x"]),
                float(robot_pose["y"]),
                float(robot_pose["z"]),
            ],
            dtype=np.float64,
        )
        action = (
            "turn_left"
            if turn_deg > 0.0
            else "turn_right"
        )
        result = {
            "ok": True,
            "walkable": True,
            "goal_publishing": False,
            "pixel": None,
            "pixel_source": "topdown_turn",
            "camera_pixel": None,
            "camera_visible": False,
            "map_pixel": None,
            "target_xyz": None,
            "camera_origin": None,
            "robot_origin": [
                round(float(value), 4) for value in robot_origin
            ],
            "robot_yaw_deg": round(
                math.degrees(float(robot_pose["yaw_rad"])),
                2,
            ),
            "range_origin": self.args.distance_frame,
            "target_distance_m": 0.0,
            "target_source": "vlm_topdown_turn",
            "recommended_action": action,
            "heading_delta_deg": round(turn_deg, 2),
            "turn_delta_deg": round(turn_deg, 2),
            "passage_xy": passage_xy,
            "turn_direction": (
                "left" if turn_deg > 0.0 else "right"
            ),
            "suggested_forward_distance_m": 0.0,
            "control_mode": "sport_turn",
            "scene": "vlm_topdown_in_place_turn",
            "locked": False,
            "confidence": 1.0,
            "reason": str(
                decision.get("reason") or "对准俯视图上选中的通道。"
            ).strip(),
            "tf_latest": True,
            "distance_tf_latest": True,
            "elapsed_ms": round(elapsed_ms, 1),
        }
        if preliminary:
            result["preliminary"] = True
        return result

    def inspection_candidate_result(
        self,
        decision,
        elapsed_ms,
        preliminary=False,
        navigation_metadata=None,
    ):
        del navigation_metadata
        reason = str(
            decision.get("reason")
            or "相機和俯視圖疑似分叉或死路，需要完整環視。"
        ).strip()
        result = {
            "ok": True,
            "walkable": True,
            "goal_publishing": False,
            "pixel": None,
            "pixel_source": "junction_inspection",
            "camera_pixel": None,
            "camera_visible": True,
            "map_pixel": None,
            "target_xyz": None,
            "target_distance_m": 0.0,
            "target_source": "vlm_junction_suspicion",
            "recommended_action": "inspect",
            "heading_delta_deg": 360.0,
            "turn_delta_deg": 360.0,
            "turn_direction": "left",
            "control_mode": "inspect_360",
            "scene": "suspected_junction_or_dead_end",
            "locked": False,
            "confidence": 1.0,
            "reason": reason,
            "mission_event": "inspect_candidate",
            "elapsed_ms": round(elapsed_ms, 1),
        }
        if preliminary:
            result["preliminary"] = True
        return result

    def inspection_decision_to_result(
        self,
        decision,
        elapsed_ms,
        navigation_metadata,
        view_range,
    ):
        metadata = navigation_metadata or {}
        robot_pose = metadata.get("robot_pose") or {}
        reason = str(
            decision.get("reason")
            or "完成360度環視後得到路口判斷。"
        ).strip()
        is_junction = bool(decision.get("junction"))
        is_dead_end = bool(decision.get("dead_end"))
        result = {
            "ok": True,
            "walkable": is_junction,
            "goal_publishing": False,
            "pixel": None,
            "pixel_source": "junction_inspection",
            "camera_pixel": None,
            "camera_visible": False,
            "map_pixel": None,
            "target_xyz": None,
            "target_distance_m": 0.0,
            "target_source": "vlm_360_inspection",
            "recommended_action": "stop",
            "heading_delta_deg": 0.0,
            "control_mode": "junction_decision",
            "scene": (
                "dead_end"
                if is_dead_end
                else ("junction" if is_junction else "corridor")
            ),
            "junction": int(is_junction),
            "dead_end": int(is_dead_end),
            "locked": False,
            "confidence": 1.0,
            "reason": reason,
            "mission_event": "junction_decision",
            "elapsed_ms": round(elapsed_ms, 1),
        }
        if is_junction and not is_dead_end:
            branch, passage_xy = passage_heading(decision, metadata, view_range)
            result["walkable"] = True
            result["control_mode"] = "junction_branch"
            result["recommended_action"] = (
                "turn_left" if branch > 0.0 else "turn_right"
            )
            result["heading_delta_deg"] = round(branch, 2)
            result["turn_delta_deg"] = round(branch, 2)
            result["turn_direction"] = (
                "left" if branch > 0.0 else "right"
            )
            result["branch"] = round(branch, 2)
            result["passage_xy"] = passage_xy
            result["robot_origin"] = [
                round(float(robot_pose.get("x", 0.0)), 4),
                round(float(robot_pose.get("y", 0.0)), 4),
                round(float(robot_pose.get("z", 0.0)), 4),
            ]
            result["robot_yaw_deg"] = round(
                math.degrees(float(robot_pose.get("yaw_rad", 0.0))),
                2,
            )
        return result

    def query(
        self,
        image,
        header,
        camera_info,
        navigation_camera_path,
        navigation_topdown_path,
        navigation_prompt_path,
        navigation_metadata,
        query_generation,
        cancel_event,
    ):
        query_camera = annotate_query_image(image)
        cv2.imwrite(
            str(navigation_camera_path),
            query_camera,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        cv2.imwrite(
            self.args.query_image_path,
            query_camera,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        system_prompt_path = Path(
            self.args.navigation_system_prompt_path
        )
        system_prompt_path.parent.mkdir(parents=True, exist_ok=True)
        history_messages = self.chat_history_snapshot()
        query_requests = []
        mission_mode = bool(
            self.mission_context_snapshot().get("instruction")
        )
        clean_topdown = cv2.imread(
            str(navigation_topdown_path), cv2.IMREAD_COLOR
        )
        if clean_topdown is None:
            raise RuntimeError(
                "cannot read top-down snapshot: %s"
                % navigation_topdown_path
            )
        query_topdown = overlay_decision_history(
            clean_topdown,
            navigation_metadata,
            self.decision_history_snapshot(),
        )
        with self.lock:
            passage = self.last_passage_xy
        if passage is not None:
            passage_pixel = world_xyz_to_topdown_pixel(
                passage, query_topdown.shape[1::-1], navigation_metadata
            )
            if passage_pixel is not None:
                cv2.drawMarker(
                    query_topdown, passage_pixel, (255, 0, 255), cv2.MARKER_CROSS, 22, 2
                )
        heading_up, view_range = heading_up_topdown(query_topdown, navigation_metadata)

        def run_request(
            navigation_mode,
            system_prompt_name,
            system_prompt,
            prompt,
            encoded_images,
            image_paths,
            project_decision,
        ):
            system_prompt_path.write_text(
                system_prompt + "\n", encoding="utf-8"
            )
            navigation_prompt_path.write_text(
                prompt + "\n", encoding="utf-8"
            )
            request_started = time.monotonic()
            self.publish_stream_event(
                {
                    "type": "reset",
                    "unix_time": time.time(),
                    "images": list(image_paths),
                    "navigation_mode": navigation_mode,
                    "system_prompt_name": system_prompt_name,
                }
            )
            query_requests.append(
                {
                    "mode": navigation_mode,
                    "images": list(image_paths),
                    "system_prompt_name": system_prompt_name,
                }
            )
            parser = StreamValueParser()
            visible_stream = DecisionStreamFilter()
            quick_published = False

            def stream_callback(text, channel):
                nonlocal quick_published
                if cancel_event.is_set():
                    raise QueryCancelled("VLM generation cancelled")
                if channel in ("content", "reasoning") and text:
                    visible = (
                        visible_stream.feed(text)
                        if channel == "content"
                        else ""
                    )
                    if visible:
                        self.publish_stream_event(
                            {
                                "type": "delta",
                                "channel": "content",
                                "text": visible,
                            }
                        )
                elif channel == "final":
                    visible = visible_stream.feed("", final=True)
                    if visible:
                        self.publish_stream_event(
                            {
                                "type": "delta",
                                "channel": "content",
                                "text": visible,
                            }
                        )
                if channel not in ("content", "final") or quick_published:
                    return
                values = parser.feed(text, final=channel == "final")
                if values.get("navigation_view") == "topdown":
                    quick_published = True
                    self.publish_stream_event(
                        {
                            "type": "route_decision",
                            "navigation_mode": "topdown",
                            "source": "vlm_camera",
                        }
                    )
                    return
                has_point = (
                    values.get("map_x") is not None
                    and values.get("map_y") is not None
                )
                has_turn = values.get("turn_deg") is not None or values.get("blocked")
                has_inspection = int(values.get("inspect", 0) or 0) == 360
                has_target = int(values.get("target_found", 0) or 0) == 1
                has_junction = (
                    "junction" in values
                    and (
                        "dead_end" in values
                        or "branch" in values
                    )
                )
                if not (
                    has_point
                    or has_turn
                    or has_inspection
                    or has_target
                    or has_junction
                ):
                    return
                if project_decision is None:
                    return
                quick_published = True
                elapsed_ms = (
                    time.monotonic() - request_started
                ) * 1000.0
                try:
                    quick_result = project_decision(
                        values, elapsed_ms, True
                    )
                except Exception as exc:
                    self.get_logger().warning(
                        "Early VLM coordinate projection failed: %s" % exc
                    )
                    return
                with self.lock:
                    if (
                        cancel_event.is_set()
                        or query_generation != self.query_generation
                    ):
                        raise QueryCancelled("VLM generation superseded")
                    has_control = result_has_control(quick_result)
                    if self.args.lock_target and has_control and not mission_mode:
                        self.locked_result = quick_result
                self.publish_result(quick_result, query_camera, header)
                self.publish_stream_event(
                    {
                        "type": "coords",
                        "elapsed_ms": round(elapsed_ms, 1),
                        "pixel": quick_result.get("pixel"),
                        "target_xyz": quick_result.get("target_xyz"),
                        "action": quick_result.get(
                            "recommended_action"
                        ),
                        "heading_delta_deg": quick_result.get(
                            "heading_delta_deg"
                        ),
                        "turn_delta_deg": quick_result.get(
                            "turn_delta_deg"
                        ),
                        "target_distance_m": quick_result.get(
                            "target_distance_m"
                        ),
                        "navigation_mode": navigation_mode,
                    }
                )
                self.get_logger().info(
                    "Early VLM %s decision displayed after %.0f ms at %s"
                    % (
                        navigation_mode,
                        elapsed_ms,
                        quick_result.get("pixel"),
                    )
                )

            decision = query_json(
                self.args,
                prompt,
                encoded_images,
                system_prompt=system_prompt,
                history_messages=history_messages,
                stream_callback=stream_callback,
                cancel_event=cancel_event,
            )
            elapsed_ms = (
                time.monotonic() - request_started
            ) * 1000.0
            self.publish_stream_event(
                {
                    "type": "done",
                    "elapsed_ms": round(elapsed_ms, 1),
                    "navigation_mode": navigation_mode,
                    "decision": decision,
                }
            )
            if decision.get("navigation_view") == "topdown":
                return decision, None
            if project_decision is None:
                raise RuntimeError(
                    "VLM request has no projection handler"
                )
            has_point = (
                decision.get("map_x") is not None
                and decision.get("map_y") is not None
            )
            has_turn = decision.get("turn_deg") is not None or decision.get("blocked")
            has_inspection = int(decision.get("inspect", 0) or 0) == 360
            has_target = int(decision.get("target_found", 0) or 0) == 1
            has_junction = (
                "junction" in decision
                and (
                    "dead_end" in decision
                    or "branch" in decision
                )
            )
            if not (
                has_point
                or has_turn
                or has_inspection
                or has_target
                or has_junction
            ):
                raise RuntimeError(
                    "VLM response contains no navigation decision"
                )
            return decision, project_decision(
                decision, elapsed_ms, False
            )

        encoded_camera = cv2.imencode(
            ".jpg", query_camera, [cv2.IMWRITE_JPEG_QUALITY, 82]
        )[1].tobytes()
        encoded_topdown = cv2.imencode(
            ".jpg", heading_up, [cv2.IMWRITE_JPEG_QUALITY, 82]
        )[1].tobytes()
        camera_path = str(navigation_camera_path)
        topdown_path = str(navigation_topdown_path)

        def project_camera(values, elapsed_ms, preliminary):
            return self.camera_decision_to_result(
                values,
                image,
                header,
                camera_info,
                elapsed_ms,
                preliminary=preliminary,
                navigation_metadata=navigation_metadata,
            )

        camera_fallback_reason = ""
        try:
            if mission_mode:
                camera_system_prompt = MISSION_CAMERA_SYSTEM_PROMPT.format(
                    history=self.mission_history_prompt()
                )
                camera_prompt = self.mission_camera_prompt()
                camera_images = [encoded_camera, encoded_topdown]
                camera_images_paths = [camera_path, topdown_path]
            else:
                camera_system_prompt = CAMERA_ROUTER_SYSTEM_PROMPT
                camera_prompt = CAMERA_USER_PROMPT
                camera_images = [encoded_camera]
                camera_images_paths = [camera_path]
            camera_decision, result = run_request(
                "camera",
                (
                    "MISSION_CAMERA_SYSTEM_PROMPT"
                    if mission_mode
                    else "CAMERA_ROUTER_SYSTEM_PROMPT"
                ),
                camera_system_prompt,
                camera_prompt,
                camera_images,
                camera_images_paths,
                project_camera,
            )
        except RuntimeError as exc:
            message = str(exc)
            if not any(
                marker in message
                for marker in (
                    "camera point",
                    "camera target",
                    "camera ray",
                    "LiDAR",
                    "ground",
                )
            ):
                raise
            camera_decision = {"navigation_view": "topdown"}
            result = None
            camera_fallback_reason = message
            self.get_logger().warning(
                "Camera floor projection failed; trying top-down "
                "localization: %s" % message
            )
        if camera_decision.get("navigation_view") != "topdown":
            if result is None:
                raise RuntimeError(
                    "VLM camera request returned no floor point"
                )
            result["navigation_mode"] = "camera"
            result["query_images"] = camera_images_paths
            result["point_selection_images"] = camera_images_paths
            result["query_requests"] = query_requests
            result["query_system_prompt_name"] = (
                "MISSION_CAMERA_SYSTEM_PROMPT"
                if mission_mode
                else "CAMERA_ROUTER_SYSTEM_PROMPT"
            )
            return result

        passage_image = cv2.imencode(
            ".jpg", annotate_query_image(heading_up), [cv2.IMWRITE_JPEG_QUALITY, 82]
        )[1].tobytes()

        def project_topdown(values, elapsed_ms, preliminary):
            return self.topdown_decision_to_turn_result(
                values,
                view_range,
                elapsed_ms,
                preliminary=preliminary,
                navigation_metadata=navigation_metadata,
            )

        topdown_decision, result = run_request(
            "topdown_localization",
            "TOPDOWN_LOCALIZATION_SYSTEM_PROMPT",
            TOPDOWN_LOCALIZATION_SYSTEM_PROMPT,
            "Mark the centerline of the passage to face.",
            [passage_image],
            [topdown_path],
            project_topdown,
        )
        if result is None:
            raise RuntimeError(
                "VLM returned no top-down turn angle"
            )
        result["navigation_mode"] = "topdown"
        result["fallback_from_camera"] = True
        result["camera_fallback_reason"] = (
            camera_fallback_reason or "VLM requested topdown"
        )
        result["query_images"] = [topdown_path]
        result["point_selection_images"] = [topdown_path]
        result["query_requests"] = query_requests
        result["query_system_prompt_name"] = (
            "TOPDOWN_LOCALIZATION_SYSTEM_PROMPT"
        )
        return result

    def inspection_map(self):
        with self.lock:
            clouds = list(self.inspection_clouds)
            position, rotation, yaw = self.latest_odom_pose
            header = self.latest_image_header
        snapshot = self.lidar_cloud_snapshot(Time.from_msg(header.stamp), clouds)
        tools_dir = str(LOCAL_WS / "debug" / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from capture_mid360_topdown import (
            load_dual_cylinder_model,
            render_green_points_topdown,
            sensor_geometry,
        )

        geometry = sensor_geometry()
        imu_origin = position + rotation @ geometry["imu_position_base"]
        config = LOCAL_WS / "src/planner/plan_manage/config/planner.yaml"
        radius, offset, resolution = load_dual_cylinder_model(config)
        with io.BytesIO() as png:
            metadata = render_green_points_topdown(
                snapshot["points_world"] - imu_origin, None, None,
                5.0, 1.20, 0.01, png, geometry, radius, offset, resolution,
                map_heading_rad=math.radians(yaw),
            )
            full_map = cv2.imdecode(np.frombuffer(png.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        left, top, right, bottom = metadata["map_panel_box"]
        metadata.update(
            map_orientation="world_fixed",
            map_origin_world_xyz_m=imu_origin.tolist(),
            robot_pose={
                "x": float(position[0]), "y": float(position[1]), "z": float(position[2]),
                "yaw_rad": math.radians(yaw),
            },
        )
        return full_map[top:bottom, left:right], metadata, header

    def query_inspection(self, topdown, navigation_metadata, cancel_event):
        with self.lock:
            frames = list(self.inspection_frames)
        if len(frames) != 8:
            raise RuntimeError("环视请求缺少按角度采集的 8 张相机图")
        topdown = overlay_decision_history(
            topdown,
            navigation_metadata,
            self.decision_history_snapshot(),
        )
        heading_up, view_range = heading_up_topdown(topdown, navigation_metadata)
        encoded_images = [
            cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82]
            )[1].tobytes()
            for frame in frames
        ]
        encoded_images.append(
            cv2.imencode(
                ".jpg", annotate_query_image(heading_up), [cv2.IMWRITE_JPEG_QUALITY, 82]
            )[1].tobytes()
        )

        history = self.mission_history_prompt()
        system_prompt = MISSION_INSPECTION_SYSTEM_PROMPT.format(
            history=history
        )
        prompt = (
            "Eight camera frames are in turn order, followed by the final "
            "top-down map. Decide whether the stopped robot is at a junction "
            "or dead end. At a junction mark one passage centerline on the final image."
        )
        junction = self.mission_context_snapshot().get("current_junction") or {}
        if junction.get("summary"):
            prompt += "\nCurrent junction: " + junction["summary"]

        self.publish_stream_event(
            {
                "type": "reset",
                "unix_time": time.time(),
                "images": [],
                "navigation_mode": "inspection",
                "system_prompt_name": "MISSION_INSPECTION_SYSTEM_PROMPT",
                "image_count": len(encoded_images),
            }
        )
        visible_stream = DecisionStreamFilter()
        request_started = time.monotonic()

        def stream_callback(text, channel):
            if cancel_event.is_set():
                raise QueryCancelled("VLM generation cancelled")
            if channel in ("content", "reasoning") and text:
                visible = (
                    visible_stream.feed(text)
                    if channel == "content"
                    else ""
                )
                if visible:
                    self.publish_stream_event(
                        {
                            "type": "delta",
                            "channel": "content",
                            "text": visible,
                        }
                    )
            elif channel == "final":
                visible = visible_stream.feed("", final=True)
                if visible:
                    self.publish_stream_event(
                        {
                            "type": "delta",
                            "channel": "content",
                            "text": visible,
                        }
                    )

        decision = query_json(
            self.args,
            prompt,
            encoded_images,
            system_prompt=system_prompt,
            history_messages=self.chat_history_snapshot(),
            stream_callback=stream_callback,
            cancel_event=cancel_event,
        )
        if (
            "junction" not in decision
            or "dead_end" not in decision
            or (decision["junction"] and decision["dead_end"])
            or (decision["junction"] and (
                decision.get("map_x") is None or decision.get("map_y") is None
            ))
        ):
            raise RuntimeError(
                "VLM inspection response has no junction/dead_end decision"
            )
        elapsed_ms = (time.monotonic() - request_started) * 1000.0
        self.publish_stream_event(
            {
                "type": "done",
                "elapsed_ms": round(elapsed_ms, 1),
                "navigation_mode": "inspection",
                "decision": decision,
            }
        )
        result = self.inspection_decision_to_result(
            decision,
            elapsed_ms,
            navigation_metadata,
            view_range,
        )
        result["navigation_mode"] = "inspection"
        result["query_images"] = []
        result["point_selection_images"] = []
        result["query_requests"] = [
            {
                "mode": "inspection",
                "images": [],
                "image_count": len(encoded_images),
                "system_prompt_name": "MISSION_INSPECTION_SYSTEM_PROMPT",
            }
        ]
        result["query_system_prompt_name"] = (
            "MISSION_INSPECTION_SYSTEM_PROMPT"
        )
        return result

    def lookup_transform(self, source_frame, stamp):
        tf_latest = False
        try:
            transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                source_frame,
                stamp,
                timeout=Duration(seconds=0.3),
            )
        except TransformException:
            transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                source_frame,
                Time(),
                timeout=Duration(seconds=0.5),
            )
            tf_latest = True
        return transform, tf_latest

    def lidar_target_for_ray(
        self,
        origin,
        ray_world,
        ground_normal,
        ground_offset,
        ground_intersection,
        camera_frame,
        query_time,
        camera_info,
        selected_pixel,
        cloud_snapshot,
    ):
        if cloud_snapshot is None:
            raise RuntimeError("no LiDAR snapshot available for target selection")
        points_world = np.asarray(
            cloud_snapshot["points_world"], dtype=np.float64
        )
        if points_world.ndim != 2 or points_world.shape[0] < 50:
            raise RuntimeError("LiDAR history is too sparse for target selection")
        try:
            world_to_camera = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                query_time,
                timeout=Duration(seconds=0.3),
            )
            world_to_camera_latest = False
        except TransformException:
            world_to_camera = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                Time(),
                timeout=Duration(seconds=0.5),
            )
            world_to_camera_latest = True
        camera_rotation = quaternion_matrix(
            world_to_camera.transform.rotation
        )
        camera_translation = np.array(
            [
                world_to_camera.transform.translation.x,
                world_to_camera.transform.translation.y,
                world_to_camera.transform.translation.z,
            ],
            dtype=np.float64,
        )
        points_camera = (
            points_world @ camera_rotation.T + camera_translation
        )
        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            camera_info.d, dtype=np.float64
        ).reshape(-1, 1)
        target, debug = refine_lidar_target(
            origin, ray_world, ground_normal, ground_offset, ground_intersection,
            points_world, points_camera, camera_matrix, distortion, selected_pixel,
        )
        debug.update(
            cloud_age_s=cloud_snapshot["cloud_age_s"],
            history_frames=cloud_snapshot["history_frames"],
            history_span_s=cloud_snapshot["history_span_s"],
            cloud_history_exact_tf=cloud_snapshot.get("cloud_history_exact_tf", False),
            camera_tf_latest=world_to_camera_latest,
        )
        return target, debug

    def reproject_locked_result(self, result, header, camera_info):
        target_world = np.asarray(result["target_xyz"], dtype=np.float64)
        camera_frame = header.frame_id or camera_info.header.frame_id
        query_time = Time.from_msg(header.stamp)
        tf_latest = False
        try:
            transform = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                query_time,
                timeout=Duration(seconds=0.05),
            )
        except TransformException:
            transform = self.tf_buffer.lookup_transform(
                camera_frame,
                self.args.frame_id,
                Time(),
                timeout=Duration(seconds=0.15),
            )
            tf_latest = True

        rotation = quaternion_matrix(transform.transform.rotation)
        translation = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        target_camera = rotation @ target_world + translation
        try:
            robot_transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                self.args.distance_frame,
                query_time,
                timeout=Duration(seconds=0.05),
            )
            robot_tf_latest = False
        except TransformException:
            robot_transform = self.tf_buffer.lookup_transform(
                self.args.frame_id,
                self.args.distance_frame,
                Time(),
                timeout=Duration(seconds=0.15),
            )
            robot_tf_latest = True
        robot_origin = np.array(
            [
                robot_transform.transform.translation.x,
                robot_transform.transform.translation.y,
                robot_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        target_from_robot = target_world - robot_origin
        target_from_camera = target_camera
        projected = dict(result)
        projected["reprojected"] = True
        projected["reprojection_tf_latest"] = tf_latest
        projected["robot_origin"] = [
            round(float(value), 4) for value in robot_origin
        ]
        projected["range_origin"] = self.args.distance_frame
        projected["target_distance_m"] = round(
            float(np.linalg.norm(target_from_robot[:2])), 3
        )
        projected["target_slant_range_m"] = round(
            float(np.linalg.norm(target_from_robot)), 3
        )
        projected["camera_target_distance_m"] = round(
            float(np.linalg.norm(target_from_camera[:2])), 3
        )
        projected["camera_target_slant_range_m"] = round(
            float(np.linalg.norm(target_from_camera)), 3
        )
        projected["distance_tf_latest"] = robot_tf_latest
        projected["visible"] = False
        projected["camera_pixel"] = None
        if target_camera[2] <= 0.05:
            return projected

        camera_matrix = np.asarray(
            camera_info.k, dtype=np.float64
        ).reshape(3, 3)
        distortion = np.asarray(
            camera_info.d, dtype=np.float64
        ).reshape(-1, 1)
        image_point, _ = cv2.fisheye.projectPoints(
            target_camera.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            camera_matrix,
            distortion,
        )
        u, v = image_point.reshape(2)
        if not np.isfinite(u) or not np.isfinite(v):
            return projected
        u_int = int(round(float(u)))
        v_int = int(round(float(v)))
        projected["camera_pixel"] = [u_int, v_int]
        projected["visible"] = (
            0 <= u_int < camera_info.width
            and 0 <= v_int < camera_info.height
        )
        return projected

    def ground_plane(self, cloud_snapshot):
        return ground_plane(cloud_snapshot, self.args.ground_z)

    def publish_result(self, result, image, header, republish=False, topdown=None, metadata=None):
        if not republish:
            self.status_pub.publish(
                String(data=json.dumps(result, ensure_ascii=False))
            )
            self.publish_topdown_result(result, image=topdown, metadata=metadata)
        if not result.get("ok"):
            return

        with self.lock:
            camera_info = self.latest_camera_info
        annotated = draw_forward_guidance(image, camera_info)
        if not result.get("walkable"):
            message = "NO SAFE FORWARD ROUTE"
            box_width = min(image.shape[1] - 24, 430)
            box_left = (image.shape[1] - box_width) // 2
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (18, 18, 18),
                -1,
            )
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (35, 35, 255),
                2,
            )
            cv2.putText(
                annotated,
                message,
                (box_left + 18, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        elif result.get("control_mode") == "sport_turn":
            turn_deg = float(result.get("turn_delta_deg", 0.0))
            message = "VLM IN-PLACE TURN  %+.1f deg" % turn_deg
            box_width = min(image.shape[1] - 24, 430)
            box_left = (image.shape[1] - box_width) // 2
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (18, 18, 18),
                -1,
            )
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (0, 165, 255),
                2,
            )
            cv2.putText(
                annotated,
                message,
                (box_left + 18, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        elif not result.get("camera_pixel"):
            distance = float(result.get("target_distance_m", 0.0))
            map_pixel = result.get("map_pixel")
            message = "VLM SCAN GOAL  %.2f m" % distance
            if map_pixel:
                message = "MAP (%d,%d) -> SCAN GOAL  %.2f m" % (
                    int(map_pixel[0]),
                    int(map_pixel[1]),
                    distance,
                )
            box_width = min(image.shape[1] - 24, 430)
            box_left = (image.shape[1] - box_width) // 2
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (18, 18, 18),
                -1,
            )
            cv2.rectangle(
                annotated,
                (box_left, 18),
                (box_left + box_width, 74),
                (0, 165, 255),
                2,
            )
            cv2.putText(
                annotated,
                message,
                (box_left + 18, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        self.image_pub.publish(bgr_to_image_message(annotated, header))

        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = self.args.frame_id
        clear.header.stamp = self.get_clock().now().to_msg()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        if (
            result.get("walkable")
            and result.get("control_mode") == "sport_turn"
        ):
            from geometry_msgs.msg import Point

            origin = result.get("robot_origin")
            yaw_deg = result.get("robot_yaw_deg")
            turn_deg = result.get("turn_delta_deg")
            if origin is not None and yaw_deg is not None:
                turn_rad = math.radians(float(turn_deg))
                start_yaw = math.radians(float(yaw_deg))
                radius = 0.45
                arc = Marker()
                arc.header.frame_id = self.args.frame_id
                arc.header.stamp = self.get_clock().now().to_msg()
                arc.ns = "vlm_in_place_turn"
                arc.id = 1
                arc.type = Marker.LINE_STRIP
                arc.action = Marker.ADD
                arc.pose.orientation.w = 1.0
                arc.scale.x = 0.055
                arc.color.r = 1.0
                arc.color.g = 0.6
                arc.color.b = 0.05
                arc.color.a = 0.98
                for index in range(33):
                    angle = start_yaw + turn_rad * index / 32.0
                    arc.points.append(
                        Point(
                            x=float(origin[0]) + radius * math.cos(angle),
                            y=float(origin[1]) + radius * math.sin(angle),
                            z=float(origin[2]) + 0.18,
                        )
                    )
                markers.markers.append(arc)
                if not republish:
                    self.marker_pub.publish(markers)
            return
        if not result.get("walkable") or not result.get("target_xyz"):
            self.marker_pub.publish(markers)
            return

        target = result["target_xyz"]
        origin = result.get("robot_origin") or [0.0, 0.0, 0.0]
        stamp = self.get_clock().now().to_msg()
        ray = Marker()
        ray.header.frame_id = self.args.frame_id
        ray.header.stamp = stamp
        ray.ns = "vlm_pixel_ray"
        ray.id = 1
        ray.type = Marker.LINE_LIST
        ray.action = Marker.ADD
        ray.pose.orientation.w = 1.0
        ray.scale.x = 0.025
        ray.color.r, ray.color.g, ray.color.b, ray.color.a = (
            1.0,
            0.75,
            0.05,
            0.95,
        )
        from geometry_msgs.msg import Point

        ray.points = [Point(x=origin[0], y=origin[1], z=origin[2]),
                      Point(x=target[0], y=target[1], z=target[2])]
        markers.markers.append(ray)

        base = Marker()
        base.header.frame_id = self.args.frame_id
        base.header.stamp = stamp
        base.ns = "vlm_pixel_target"
        base.id = 2
        base.type = Marker.CYLINDER
        base.action = Marker.ADD
        base.pose.position.x = target[0]
        base.pose.position.y = target[1]
        base.pose.position.z = target[2] + 0.015
        base.pose.orientation.w = 1.0
        base.scale.x = base.scale.y = 0.24
        base.scale.z = 0.03
        base.color.r, base.color.g, base.color.b, base.color.a = (
            1.0,
            0.05,
            0.03,
            0.95,
        )
        markers.markers.append(base)

        stem = Marker()
        stem.header.frame_id = self.args.frame_id
        stem.header.stamp = stamp
        stem.ns = "vlm_pixel_target"
        stem.id = 3
        stem.type = Marker.CYLINDER
        stem.action = Marker.ADD
        stem.pose.position.x = target[0]
        stem.pose.position.y = target[1]
        stem.pose.position.z = target[2] + 0.4
        stem.pose.orientation.w = 1.0
        stem.scale.x = stem.scale.y = 0.06
        stem.scale.z = 0.8
        stem.color.r, stem.color.g, stem.color.b, stem.color.a = (
            1.0,
            0.05,
            0.03,
            0.95,
        )
        markers.markers.append(stem)

        head = Marker()
        head.header.frame_id = self.args.frame_id
        head.header.stamp = stamp
        head.ns = "vlm_pixel_target"
        head.id = 4
        head.type = Marker.SPHERE
        head.action = Marker.ADD
        head.pose.position.x = target[0]
        head.pose.position.y = target[1]
        head.pose.position.z = target[2] + 0.86
        head.pose.orientation.w = 1.0
        head.scale.x = head.scale.y = head.scale.z = 0.22
        head.color.r, head.color.g, head.color.b, head.color.a = (
            1.0,
            0.05,
            0.03,
            0.95,
        )
        markers.markers.append(head)

        label = Marker()
        label.header.frame_id = self.args.frame_id
        label.header.stamp = stamp
        label.ns = "vlm_pixel_target"
        label.id = 5
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = target[0]
        label.pose.position.y = target[1]
        label.pose.position.z = target[2] + 1.08
        label.pose.orientation.w = 1.0
        label.scale.z = 0.18
        label.color.r, label.color.g, label.color.b, label.color.a = (
            1.0,
            0.2,
            0.1,
            0.98,
        )
        if result.get("pixel"):
            label.text = "VLM (%d,%d) DOG %.2fm" % (
                result["pixel"][0],
                result["pixel"][1],
                result["target_distance_m"],
            )
        else:
            label.text = "VLM TARGET DOG %.2fm" % result[
                "target_distance_m"
            ]
        markers.markers.append(label)
        if not republish:
            self.marker_pub.publish(markers)
            self.get_logger().info(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-topic", default="/go2/front_camera/image_raw"
    )
    parser.add_argument(
        "--camera-info-topic", default="/go2/front_camera/camera_info"
    )
    parser.add_argument(
        "--marker-topic", default="/vlm_pixel_shadow"
    )
    parser.add_argument(
        "--ground-cloud-topic", default="/LIO/clouds_lidar"
    )
    parser.add_argument(
        "--mission-context-topic", default="/mission/context"
    )
    parser.add_argument(
        "--cloud-history-seconds",
        type=float,
        default=5.0,
        help="recent dual-LiDAR history used for local depth recovery",
    )
    parser.add_argument(
        "--cloud-history-frames",
        type=int,
        default=60,
        help=(
            "maximum fused LiDAR messages retained in memory; "
            "60 covers 5 s at the configured 10 Hz with headroom"
        ),
    )
    parser.add_argument(
        "--distance-frame",
        default="base",
        help="robot-center frame used for the displayed target range",
    )
    parser.add_argument(
        "--image-output-topic", default="/go2/front_camera/vlm_point_overlay"
    )
    parser.add_argument(
        "--status-topic", default="/vlm_pixel_shadow/status"
    )
    parser.add_argument("--frame-id", default="world")
    parser.add_argument(
        "--ground-z",
        type=float,
        default=None,
        help="override the LiDAR-estimated ground height in the world frame",
    )
    parser.add_argument("--max-range", type=float, default=50.0)
    parser.add_argument(
        "--max-target-distance",
        type=float,
        default=4.5,
        help="maximum accepted horizontal target range from the distance frame",
    )
    parser.add_argument(
        "--min-camera-target-range",
        type=float,
        default=0.5,
        help="minimum camera-ray ground target range",
    )
    parser.add_argument("--interval", type=float, default=8.0)
    parser.add_argument(
        "--drive",
        action="store_true",
        help="publish one goal only after RViz approval of the locked target",
    )
    parser.add_argument(
        "--goal-topic", default="/move_base_simple/goal"
    )
    parser.add_argument(
        "--approval-topic", default="/go2/vlm_approval"
    )
    parser.add_argument(
        "--turn-script",
        default=str(LOCAL_WS / "tools/run_sport_turn.sh"),
        help="native GO2 in-place turn launcher",
    )
    parser.add_argument(
        "--turn-yaw-rate",
        type=float,
        default=1.0,
        help="native Sport yaw rate used for approved in-place turns",
    )
    parser.add_argument(
        "--inspect-yaw-rate",
        type=float,
        default=1.0,
        help="native Sport yaw rate used for approved 360-degree inspection",
    )
    parser.add_argument(
        "--turn-command-rate",
        type=float,
        default=100.0,
        help="Sport Move command rate used for approved in-place turns",
    )
    parser.add_argument(
        "--turn-timeout",
        type=float,
        default=30.0,
        help="maximum native turn process duration",
    )
    parser.add_argument(
        "--lock-target", dest="lock_target", action="store_true"
    )
    parser.add_argument(
        "--no-lock-target", dest="lock_target", action="store_false"
    )
    parser.set_defaults(lock_target=True, drive=False)
    parser.add_argument(
        "--query-image-path", default="/tmp/vlm_pixel_query.jpg"
    )
    parser.add_argument(
        "--navigation-snapshot-script",
        default=str(
            LOCAL_WS / "debug/tools/capture_vlm_navigation_snapshot.sh"
        ),
    )
    parser.add_argument(
        "--navigation-camera-image",
        default=str(
            LOCAL_WS / "debug/pointcloud_views/front_camera_current.jpg"
        ),
    )
    parser.add_argument(
        "--navigation-topdown-image",
        default=str(
            LOCAL_WS / "debug/pointcloud_views/mid360_topdown_5s.png"
        ),
    )
    parser.add_argument(
        "--navigation-prompt-path",
        default=str(
            LOCAL_WS
            / "debug/pointcloud_views/vlm_navigation_current.txt"
        ),
    )
    parser.add_argument(
        "--navigation-system-prompt-path",
        default=str(
            LOCAL_WS
            / "debug/pointcloud_views/vlm_navigation_system.txt"
        ),
    )
    parser.add_argument(
        "--navigation-metadata-path",
        default=str(
            LOCAL_WS
            / "debug/pointcloud_views/vlm_navigation_current.json"
        ),
    )
    parser.add_argument(
        "--topdown-image-path",
        default=str(
            LOCAL_WS / "debug/pointcloud_views/mid360_topdown_5s.png"
        ),
    )
    parser.add_argument(
        "--topdown-topic", default="/vlm_navigation/topdown"
    )
    parser.add_argument(
        "--stream-topic", default="/vlm_pixel_shadow/stream"
    )
    parser.add_argument(
        "--navigation-snapshot-timeout",
        type=float,
        default=60.0,
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8001/v1/chat/completions",
    )
    parser.add_argument("--model", default="unsloth/Qwen3.5-27B-GGUF")
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default="low",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="disable template-level reasoning for local models",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=128,
        help="maximum reasoning plus coordinate tokens per VLM request",
    )
    parser.add_argument("--api-timeout", type=float, default=60.0)
    parser.add_argument(
        "--env-file", default=os.path.expanduser("~/.env")
    )
    args = parser.parse_args()
    if (
        args.interval <= 0.0
        or args.max_range <= 0.1
        or args.max_target_distance <= 0.0
        or args.max_target_distance >= args.max_range
        or args.min_camera_target_range <= 0.0
        or args.min_camera_target_range >= args.max_target_distance
        or not 0.5 <= args.turn_yaw_rate <= 1.2
        or not 0.5 <= args.inspect_yaw_rate <= 1.2
        or not 10.0 <= args.turn_command_rate <= 300.0
        or args.turn_timeout <= 0.0
        or args.max_output_tokens < 16
        or args.cloud_history_seconds <= 0.0
        or args.cloud_history_frames < 2
    ):
        parser.error("target range settings are invalid")
    load_dotenv(args.env_file)
    rclpy.init()
    node = VlmPixelShadow(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
