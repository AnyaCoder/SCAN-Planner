#!/usr/bin/env python3
"""Jev fast-slow navigation controller for Go2 and SCAN."""

import argparse
import json
import math
import os
import sys
import threading
import time
from collections import deque
from dataclasses import replace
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
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


HERE = Path(__file__).resolve().parent
LOCAL_WS = HERE.parent
SCRIPTS = LOCAL_WS / "src/planner/plan_manage/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from planner import (  # noqa: E402
    MacroCandidateManager,
    SubtaskMemory,
    build_jev_decision,
    navigation_candidate,
    request_plan_update,
)
from vlm_ground_projection import (  # noqa: E402
    ground_plane,
)
from vlm_pixel_shadow import (  # noqa: E402
    bgr_to_image_message,
    draw_forward_guidance,
    forward_guidance_paths,
    image_message_to_bgr,
    quaternion_matrix,
)


class JevNavigation(Node):
    def __init__(self, args):
        super().__init__("jev_navigation")
        self.args = args
        self.lock = threading.Lock()
        self.latest_image = None
        self.latest_overlay = None
        self.latest_header = None
        self.latest_camera_info = None
        self.latest_odom = None
        self.cloud_history = deque(maxlen=args.cloud_history_frames)
        self.latest_obstacle_cloud = None
        self.memory = SubtaskMemory()
        self.macro_manager = MacroCandidateManager()
        self.route_history = []
        self.last_route_pose = None
        self.task_started_at = 0.0
        self.next_macro_refresh_at = 0.0
        self.pending_slow_reason = ""
        self.slow_plan_request_reason = ""
        self.active = False
        self.task_epoch = 0
        self.phase = "IDLE"
        self.phase_reason = "等待任务"
        self.last_decision = {}
        self.slow_plan_state = "idle"
        self.slow_plan_detail = "等待 Jev 请求"
        self.vlm_context = {
            "system_prompt": "",
            "prompt": "",
            "images": [],
            "request_reason": "",
        }
        self.scan_event = "idle"
        self.scan_detail = "无目标"
        self.stop_count = 0
        self.fast_worker = None
        self.plan_worker = None
        self.plan_worker_epoch = 0
        self.action_in_progress = False
        self.action_goal_id = ""
        self.action_candidate = None
        self.candidate_preview = []
        self.candidate_build_lock = threading.Lock()
        self.candidate_worker = None
        self.next_candidate_refresh_at = 0.0
        self.last_candidate_warning_at = 0.0
        self.next_cycle_at = 0.0
        self.last_topdown_mtime_ns = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        info_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        state_qos = QoSProfile(
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.create_subscription(Image, args.image_topic, self.on_image, image_qos)
        self.create_subscription(
            CameraInfo, args.camera_info_topic, self.on_camera_info, info_qos
        )
        self.create_subscription(
            PointCloud2, args.cloud_topic, self.on_cloud, qos_profile_sensor_data
        )
        self.create_subscription(
            PointCloud2,
            args.obstacle_cloud_topic,
            self.on_obstacle_cloud,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Odometry, args.odom_topic, self.on_odom, qos_profile_sensor_data
        )
        self.create_subscription(
            String, args.mission_control_topic, self.on_mission_control, 10
        )
        self.create_subscription(
            String, args.navigation_status_topic, self.on_navigation_status, state_qos
        )
        self.image_pub = self.create_publisher(Image, args.image_output_topic, image_qos)
        self.marker_pub = self.create_publisher(
            MarkerArray, args.marker_topic, state_qos
        )
        self.clear_legacy_candidate_markers()
        self.status_pub = self.create_publisher(
            String, args.status_topic, state_qos
        )
        self.mission_status_pub = self.create_publisher(
            String, args.mission_status_topic, state_qos
        )
        self.stream_pub = self.create_publisher(String, args.stream_topic, state_qos)
        self.topdown_pub = self.create_publisher(Image, args.topdown_topic, image_qos)
        self.goal_pub = self.create_publisher(PoseStamped, args.goal_topic, 10)
        self.navigation_command_pub = self.create_publisher(
            String, args.navigation_command_topic, 10
        )

        self.create_timer(0.25, self.tick)
        self.create_timer(0.5, self.publish_topdown)
        self.create_timer(0.5, self.publish_mission_status)
        self.publish_mission_status()
        self.get_logger().info(
            "Jev navigation ready; Jev=%s VLM=%s"
            % (args.jev_url, args.api_url)
        )

    def on_image(self, message):
        try:
            image = image_message_to_bgr(message)
        except Exception as exc:
            self.get_logger().warning("camera frame rejected: %s" % exc)
            return
        with self.lock:
            self.latest_image = image
            self.latest_header = message.header
            camera_info = self.latest_camera_info
            candidates = list(self.candidate_preview)
        if candidates:
            try:
                candidates = self.reproject_candidates(
                    candidates, message.header, camera_info
                )
            except Exception as exc:
                now = time.monotonic()
                if now - self.last_candidate_warning_at >= 2.0:
                    self.last_candidate_warning_at = now
                    self.get_logger().warning(
                        "camera reprojection failed: %s" % exc
                    )
                candidates = [
                    replace(candidate, pixel=None)
                    for candidate in candidates
                ]
            self.publish_candidate_markers(candidates, message.header)
            annotated = self.draw_candidates(image, camera_info, candidates)
        else:
            annotated = draw_forward_guidance(image, camera_info)
        with self.lock:
            self.latest_overlay = annotated.copy()
        self.image_pub.publish(bgr_to_image_message(annotated, message.header))

    def on_camera_info(self, message):
        with self.lock:
            self.latest_camera_info = message

    def on_odom(self, message):
        pose = message.pose.pose
        rotation = quaternion_matrix(pose.orientation)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        with self.lock:
            self.latest_odom = (
                np.asarray(
                    [pose.position.x, pose.position.y, pose.position.z],
                    dtype=np.float64,
                ),
                rotation,
                yaw,
            )

    def on_cloud(self, message):
        points = self.pointcloud_xyz(message)
        if points is None:
            return
        with self.lock:
            self.cloud_history.append(
                (
                    points,
                    message.header.frame_id,
                    message.header.stamp,
                    time.monotonic(),
                )
            )

    def on_obstacle_cloud(self, message):
        points = self.pointcloud_xyz(message)
        if points is None:
            return
        with self.lock:
            self.latest_obstacle_cloud = (
                points,
                message.header.frame_id,
                message.header.stamp,
                time.monotonic(),
            )

    def on_mission_control(self, message):
        try:
            command = json.loads(message.data)
        except json.JSONDecodeError:
            return
        if not isinstance(command, dict):
            return
        action = command.get("command")
        if action in ("start", "restart"):
            instruction = " ".join(str(command.get("instruction", "")).split())
            if not instruction:
                return
            if self.active:
                self.cancel_motion()
            with self.lock:
                self.task_epoch += 1
                self.memory.begin(instruction)
                self.macro_manager.reset()
                self.route_history = []
                self.last_route_pose = None
                self.task_started_at = time.monotonic()
                self.next_macro_refresh_at = 0.0
                self.pending_slow_reason = ""
                self.slow_plan_request_reason = "任务启动"
                self.active = True
                self.phase = "OBSERVE"
                self.phase_reason = "Jev 正在生成可执行动作"
                self.last_decision = {}
                self.slow_plan_state = "idle"
                self.slow_plan_detail = "等待 Jev 请求"
                self.vlm_context = {
                    "system_prompt": "",
                    "prompt": "",
                    "images": [],
                    "request_reason": "",
                }
                self.scan_event = "idle"
                self.scan_detail = "无目标"
                self.stop_count = 0
                self.action_in_progress = False
                self.action_goal_id = ""
                self.action_candidate = None
                self.candidate_preview = []
                self.next_cycle_at = time.monotonic()
            self.request_slow_plan("任务启动")
            self.publish_mission_status()
        elif action == "stop":
            self.stop_mission(str(command.get("reason") or "操作员停止任务"))

    def on_navigation_status(self, message):
        try:
            data = json.loads(message.data)
        except json.JSONDecodeError:
            return
        with self.lock:
            goal_id = self.action_goal_id
            candidate = self.action_candidate
            epoch = self.task_epoch
        if not goal_id or str(data.get("goal_id")) != goal_id:
            return
        event = str(data.get("event", ""))
        detail = str(data.get("detail", event))
        with self.lock:
            if goal_id == self.action_goal_id:
                self.scan_event = event
                self.scan_detail = detail
        if event not in {
            "goal_reached",
            "plan_failed",
            "plan_rejected",
            "goal_cancelled",
        }:
            self.publish_mission_status()
            return
        success = event == "goal_reached"
        if candidate is not None:
            self.finish_action(
                epoch,
                success,
                f"前进 {candidate.distance_m:.2f} 米，结果"
                + ("成功" if success else f"失败：{detail}"),
            )

    def stop_mission(self, reason):
        with self.lock:
            self.active = False
            goal_id = self.action_goal_id
            self.candidate_preview = []
            self.phase = "IDLE"
            self.phase_reason = reason
            self.pending_slow_reason = ""
            self.scan_event = "goal_cancelled" if goal_id else "idle"
            self.scan_detail = reason if goal_id else "无目标"
        if goal_id:
            self.navigation_command_pub.publish(
                String(data=f"cancel {goal_id}")
            )
        self.publish_candidate_markers([], None)
        self.publish_mission_status()

    def cancel_motion(self):
        with self.lock:
            goal_id = self.action_goal_id
        if goal_id:
            self.navigation_command_pub.publish(String(data=f"cancel {goal_id}"))

    def publish_status(self, data):
        self.status_pub.publish(
            String(data=json.dumps(data, ensure_ascii=False))
        )

    def publish_mission_status(self):
        with self.lock:
            robot_pose = None
            if self.latest_odom is not None:
                robot_pose = {
                    "x": round(float(self.latest_odom[0][0]), 3),
                    "y": round(float(self.latest_odom[0][1]), 3),
                    "z": round(float(self.latest_odom[0][2]), 3),
                    "yaw_deg": round(math.degrees(float(self.latest_odom[2])), 1),
                }
            payload = {
                "pipeline": "jev",
                "task_epoch": self.task_epoch,
                "phase": self.phase,
                "reason": self.phase_reason,
                "instruction": self.memory.task,
                "subtask": self.memory.subtask,
                "completion": self.memory.completion,
                "stop_count": self.stop_count,
                "approval_required": False,
                "decision": self.last_decision,
                "slow_plan": {
                    "state": self.slow_plan_state,
                    "detail": self.slow_plan_detail,
                    "request_reason": self.slow_plan_request_reason,
                },
                "vlm_context": self.vlm_context,
                "robot_pose": robot_pose,
                "route": {
                    "count": len(self.route_history),
                    "recent": self.route_history[-6:],
                },
                "macro_candidates": self.macro_manager.status(),
                "scan": {
                    "event": self.scan_event,
                    "detail": self.scan_detail,
                },
                "candidate": {
                    "candidate_id": (
                        self.action_candidate.id if self.action_candidate else ""
                    ),
                    "control_mode": (
                        self.action_candidate.kind if self.action_candidate else ""
                    ),
                },
            }
        self.mission_status_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False))
        )

    def tick(self):
        now = time.monotonic()
        with self.lock:
            refresh_task = self.active and now >= self.next_macro_refresh_at
            if refresh_task:
                self.next_macro_refresh_at = now + 0.5
        if refresh_task:
            self.refresh_task_state(now)
        with self.lock:
            active = self.active
            action = self.action_in_progress
            goal_id = self.action_goal_id
            ready = (
                self.latest_image is not None
                and self.latest_header is not None
                and self.latest_camera_info is not None
                and self.latest_odom is not None
                and bool(self.cloud_history)
                and self.latest_obstacle_cloud is not None
            )
            due = now >= self.next_cycle_at
            fast_running = self.fast_worker is not None and self.fast_worker.is_alive()
            candidate_running = (
                self.candidate_worker is not None
                and self.candidate_worker.is_alive()
            )
            candidate_due = now >= self.next_candidate_refresh_at
            epoch = self.task_epoch
            if ready and candidate_due and not candidate_running:
                self.next_candidate_refresh_at = now + 0.5
                self.candidate_worker = threading.Thread(
                    target=self.refresh_candidates,
                    args=(epoch,),
                    name="jev-candidate-refresh",
                    daemon=True,
                )
                self.candidate_worker.start()
                candidate_running = True
        if active and goal_id:
            self.navigation_command_pub.publish(String(data=f"lease {goal_id}"))
        if (
            active
            and ready
            and not action
            and due
            and not fast_running
            and not candidate_running
        ):
            self.fast_worker = threading.Thread(
                target=self.fast_cycle,
                args=(epoch,),
                name="jev-fast-cycle",
                daemon=True,
            )
            self.fast_worker.start()

    def refresh_task_state(self, now):
        metadata = self.read_metadata()
        slow_reason = ""
        with self.lock:
            if not self.active or self.latest_odom is None:
                return
            epoch = self.task_epoch
            origin, _, yaw = self.latest_odom
            robot_xy = (float(origin[0]), float(origin[1]))
            if (
                self.last_route_pose is None
                or math.hypot(
                    robot_xy[0] - self.last_route_pose[0],
                    robot_xy[1] - self.last_route_pose[1],
                )
                >= 0.3
            ):
                self.route_history.append(
                    {
                        "x": round(robot_xy[0], 2),
                        "y": round(robot_xy[1], 2),
                        "yaw_deg": round(math.degrees(float(yaw)), 1),
                        "elapsed_s": round(now - self.task_started_at, 1),
                    }
                )
                self.last_route_pose = robot_xy
                if len(self.route_history) > 500:
                    self.route_history = self.route_history[-500:]
            _, changed, newly_visited = self.macro_manager.update(
                metadata,
                robot_xy,
                float(yaw),
            )
            if changed:
                slow_reason = "宏观候选集合发生明显变化"
            if newly_visited:
                visited = "、".join(
                    candidate.id for candidate in newly_visited
                )
                slow_reason = (
                    f"{slow_reason}；" if slow_reason else ""
                ) + f"已通过候选 {visited}"
        if slow_reason:
            self.request_slow_plan(slow_reason, epoch)

    def refresh_candidates(self, epoch):
        try:
            _, header, camera_info = self.sensor_snapshot()
            candidates = self.build_candidate_set(header, camera_info, epoch)
            with self.lock:
                if epoch != self.task_epoch:
                    return
            self.publish_candidate_markers(candidates, header)
        except Exception as exc:
            now = time.monotonic()
            with self.lock:
                report = now - self.last_candidate_warning_at >= 2.0
                if report:
                    self.last_candidate_warning_at = now
            if report:
                self.get_logger().warning(
                    "candidate refresh failed: %s" % exc
                )
        finally:
            with self.lock:
                self.candidate_worker = None

    def build_candidate_set(self, header, camera_info, epoch=None):
        with self.candidate_build_lock:
            candidates = self.build_candidates(header, camera_info)
        with self.lock:
            if epoch is None or epoch == self.task_epoch:
                self.candidate_preview = list(candidates)
        return candidates

    def fast_cycle(self, epoch):
        try:
            image, header, camera_info = self.sensor_snapshot()
            candidates = self.build_candidate_set(header, camera_info, epoch)
            self.publish_candidate_markers(candidates, header)
            choices = candidates
            annotated = self.draw_candidates(image, camera_info, candidates)
            encoded = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88]
            )[1].tobytes()
            self.image_pub.publish(bgr_to_image_message(annotated, header))
            state, macro = self.decision_state(choices)
            decision = build_jev_decision(
                state,
                choices,
                encoded,
                self.args.jev_url,
                self.args.jev_timeout,
            )
            if decision.request_vlm:
                self.request_slow_plan("Jev 请求慢思考", epoch)
            with self.lock:
                if not self.active or epoch != self.task_epoch:
                    return
                chosen = next(
                    candidate
                    for candidate in choices
                    if candidate.id == decision.action_id
                )
                self.phase_reason = (
                    f"Jev 选择 {chosen.option}；{decision.reason}"
                )
                self.last_decision = {
                    "action": chosen.id,
                    "kind": chosen.kind,
                    "distance_m": chosen.distance_m,
                    "target_xyz": chosen.target_xyz,
                    "request_vlm": decision.request_vlm,
                    "reason": decision.reason,
                }
            self.publish_stream_event(
                {
                    "type": "jev_decision",
                    "action": chosen.id,
                    "request_vlm": decision.request_vlm,
                    "reason": decision.reason,
                    "frame_stamp": {
                        "sec": header.stamp.sec,
                        "nanosec": header.stamp.nanosec,
                    },
                    "candidates": [
                        {
                            "id": candidate.id,
                            "kind": candidate.kind,
                            "distance_m": candidate.distance_m,
                            "target_xyz": candidate.target_xyz,
                            "pixel": candidate.pixel,
                            "radius_px": candidate.radius_px,
                        }
                        for candidate in candidates
                    ],
                    "memory": self.memory.text,
                    "macro_candidates": [
                        item.description for item in macro
                    ],
                },
                epoch,
            )
            self.execute_candidate(chosen, epoch)
        except Exception as exc:
            current = False
            with self.lock:
                if self.active and epoch == self.task_epoch:
                    current = True
                    self.phase = "OBSERVE"
                    self.phase_reason = f"快决策重试：{exc}"
                    self.next_cycle_at = time.monotonic() + 1.0
            self.get_logger().warning("Jev fast cycle failed: %s" % exc)
            if current:
                self.publish_stream_event(
                    {
                        "type": "error",
                        "source": "fast_decision",
                        "text": str(exc),
                    },
                    epoch,
                )
        finally:
            self.publish_mission_status()

    def sensor_snapshot(self):
        with self.lock:
            if (
                self.latest_image is None
                or self.latest_header is None
                or self.latest_camera_info is None
                or self.latest_odom is None
            ):
                raise RuntimeError("sensor snapshot is incomplete")
            return (
                self.latest_image.copy(),
                self.latest_header,
                self.latest_camera_info,
            )

    def decision_state(self, candidates):
        metadata = self.read_metadata()
        with self.lock:
            if self.latest_odom is None:
                macro = self.macro_manager.snapshot(active_only=True)
            else:
                origin, _, yaw = self.latest_odom
                self.macro_manager.update(
                    metadata,
                    (float(origin[0]), float(origin[1])),
                    float(yaw),
                )
                macro = self.macro_manager.snapshot(active_only=True)
            state = (
                f"Original task: {self.memory.task}\n"
                f"Current subtask: {self.memory.subtask}\n"
                f"Completion condition: {self.memory.completion}\n"
                f"Append-only memory:\n{self.memory.text}\n"
                "Reachable macro choices: "
                + ("; ".join(item.description for item in macro) or "none")
                + "\nExecutable choices: "
                + "; ".join(candidate.option for candidate in candidates)
            )
        return state, macro

    def draw_candidates(self, image, camera_info, candidates):
        annotated = image.copy()
        paths = forward_guidance_paths(
            camera_info, (image.shape[1], image.shape[0])
        )
        anchors = sorted(
            (
                float(candidate.pixel[1]),
                float(candidate.pixel[0]),
            )
            for candidate in candidates
            if candidate.pixel is not None
        )
        center = paths[2]
        deltas = []
        for row, pixel_x in anchors:
            center_x = float(np.interp(row, center[:, 1], center[:, 0]))
            deltas.append(pixel_x - center_x)
        for path in paths:
            if deltas:
                path[:, 0] += np.interp(
                    path[:, 1],
                    [anchor[0] for anchor in anchors],
                    deltas,
                )
            points = np.rint(path).astype(np.int32).reshape(-1, 1, 2)
            color = (
                (0, 255, 255)
                if path is paths[2]
                else (0, 0, 255)
            )
            cv2.polylines(
                annotated, [points], False, color, 2, cv2.LINE_AA
            )
        for candidate in candidates:
            if candidate.kind != "forward" or candidate.pixel is None:
                continue
            u, v = candidate.pixel
            radius = candidate.radius_px
            color = (0, 220, 255)
            cv2.circle(
                annotated,
                (u, v),
                radius,
                color,
                2,
                cv2.LINE_AA,
            )
            scale = max(0.35, min(1.6, radius / 13.0))
            thickness = max(1, int(round(radius / 10.0)))
            size = cv2.getTextSize(
                candidate.id, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
            )[0]
            cv2.putText(
                annotated,
                candidate.id,
                (u - size[0] // 2, v + size[1] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (0, 0, 0),
                thickness + 2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                candidate.id,
                (u - size[0] // 2, v + size[1] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
        return annotated

    def reproject_candidates(self, candidates, header, camera_info):
        if camera_info is None:
            return [
                replace(candidate, pixel=None)
                for candidate in candidates
                if candidate.kind == "forward"
            ]
        projected = []
        for candidate in candidates:
            if candidate.kind != "forward" or candidate.target_xyz is None:
                continue
            projection = self.project_world(
                candidate.target_xyz, header, camera_info
            )
            projected.append(
                replace(
                    candidate,
                    pixel=(
                        None if projection is None else projection["pixel"]
                    ),
                    radius_px=(
                        candidate.radius_px
                        if projection is None
                        else projection["radius_px"]
                    ),
                )
            )
        return projected

    def build_candidates(self, header, camera_info):
        with self.lock:
            odom = self.latest_odom
            obstacle_snapshot = (
                self.latest_obstacle_cloud
                if self.latest_obstacle_cloud is not None
                else None
            )
        if odom is None or obstacle_snapshot is None:
            raise RuntimeError("robot pose or obstacle cloud is unavailable")

        origin = np.asarray(odom[0], dtype=np.float64)
        direction_xy = np.asarray(odom[1][:2, 0], dtype=np.float64)
        direction_xy /= max(1e-9, float(np.linalg.norm(direction_xy)))
        direction = np.asarray(
            [direction_xy[0], direction_xy[1], 0.0], dtype=np.float64
        )
        obstacle_points = self.obstacle_points_world(obstacle_snapshot)
        camera_frame = header.frame_id or camera_info.header.frame_id
        camera_transform = self.lookup_transform(
            self.args.frame_id, camera_frame, header.stamp
        )
        ray_origin = np.asarray(
            [
                origin[0],
                origin[1],
                camera_transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        clearance, found = self.ray_cylinder_clearance(
            ray_origin,
            direction,
            obstacle_points,
            self.args.map_resolution,
        )
        if not found:
            clearance = self.args.max_forward_distance
        hit_point = origin + clearance * direction

        snapshot = self.cloud_snapshot()
        normal, offset, _ = ground_plane(snapshot, self.args.ground_z)
        midpoint = 0.5 * (origin + hit_point)
        hit_ground = self.ground_at_xy(
            normal, offset, hit_point[0], hit_point[1]
        )
        midpoint_ground = self.ground_at_xy(
            normal, offset, midpoint[0], midpoint[1]
        )
        targets = [
            (
                "HIT",
                (
                    "advance to the double-cylinder clearance before the obstacle"
                    if found
                    else "move to the forward range boundary"
                ),
                hit_ground,
            ),
            (
                "MID",
                "move to the ground below the midpoint between robot and HIT",
                midpoint_ground,
            ),
        ]
        candidates = []
        for candidate_id, description, target in targets:
            target_xyz = tuple(float(value) for value in target)
            distance = float(
                np.linalg.norm(np.asarray(target_xyz[:2]) - origin[:2])
            )
            projection = self.project_world(target_xyz, header, camera_info)
            candidates.append(
                navigation_candidate(
                    candidate_id,
                    description,
                    distance,
                    target_xyz,
                    None if projection is None else projection["pixel"],
                    radius_px=(
                        None
                        if projection is None
                        else projection["radius_px"]
                    ),
                )
            )
        return candidates

    def cloud_snapshot(self):
        with self.lock:
            history = list(self.cloud_history)
            odom = self.latest_odom
        if not history or odom is None:
            raise RuntimeError("LiDAR history is unavailable")
        robot_origin = np.asarray(odom[0], dtype=np.float64)
        newest = time.monotonic()
        chunks = []
        for points, frame_id, stamp, received in history:
            if newest - received > self.args.cloud_history_seconds:
                continue
            if frame_id != self.args.frame_id:
                try:
                    transform = self.lookup_transform(
                        self.args.frame_id, frame_id, stamp
                    )
                except RuntimeError:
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
                points = points @ rotation.T + translation
            radius = np.hypot(
                points[:, 0] - robot_origin[0],
                points[:, 1] - robot_origin[1],
            )
            points = points[radius <= self.args.max_forward_distance + 5.0]
            if len(points):
                chunks.append(points)
        if not chunks:
            raise RuntimeError("local LiDAR snapshot is empty")
        return {
            "points_world": np.concatenate(chunks),
            "robot_origin": robot_origin,
            "history_frames": len(chunks),
            "history_span_s": self.args.cloud_history_seconds,
            "cloud_history_exact_tf": True,
        }

    @staticmethod
    def pointcloud_xyz(message):
        if not message.width or not message.height:
            return None
        fields = {field.name: field for field in message.fields}
        if not {"x", "y", "z"} <= fields.keys():
            return None
        byte_order = ">" if message.is_bigendian else "<"
        datatype = {
            1: "i1",
            2: "u1",
            3: "i2",
            4: "u2",
            5: "i4",
            6: "u4",
            7: "f4",
            8: "f8",
        }
        row_width = message.row_step * message.height
        data = np.frombuffer(message.data, dtype=np.uint8, count=row_width)
        pixels = data.reshape(message.height, message.row_step)
        pixels = pixels[:, : message.width * message.point_step]
        pixels = pixels.reshape(
            message.height, message.width, message.point_step
        )
        coordinates = []
        for name in ("x", "y", "z"):
            field = fields[name]
            code = datatype.get(int(field.datatype))
            if code is None:
                return None
            item_size = np.dtype(code).itemsize
            if field.offset + item_size > message.point_step:
                return None
            values = pixels[
                :, :, field.offset : field.offset + item_size
            ].copy()
            coordinates.append(
                values.view(byte_order + code).reshape(-1)
            )
        points = np.column_stack(coordinates).astype(np.float64)
        return points[np.all(np.isfinite(points), axis=1)]

    def obstacle_points_world(self, snapshot):
        points, frame_id, stamp, _ = snapshot
        if frame_id != self.args.frame_id:
            transform = self.lookup_transform(
                self.args.frame_id, frame_id, stamp
            )
            rotation = quaternion_matrix(transform.transform.rotation)
            translation = np.asarray(
                [
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                ],
                dtype=np.float64,
            )
            points = points @ rotation.T + translation
        return points

    def ray_cylinder_clearance(self, origin, direction, points, voxel_size):
        half_voxel = 0.5 * float(voxel_size)
        in_ray_layer = np.abs(points[:, 2] - origin[2]) <= half_voxel
        if not np.any(in_ray_layer):
            return self.args.max_forward_distance, False

        delta_xy = points[in_ray_layer, :2] - origin[:2]
        direction_xy = direction[:2]
        along = delta_xy @ direction_xy
        lateral = np.abs(
            delta_xy[:, 0] * direction_xy[1]
            - delta_xy[:, 1] * direction_xy[0]
        )
        radius = float(self.args.robot_cylinder_radius)
        front_extent = float(self.args.robot_cylinder_offset)
        contact = (
            along
            - np.sqrt(np.maximum(0.0, radius * radius - lateral * lateral))
            - front_extent
        )
        relevant = (
            (along >= 0.0)
            & (lateral <= radius)
            & (contact <= self.args.max_forward_distance)
        )
        if not np.any(relevant):
            return self.args.max_forward_distance, False
        return max(0.0, float(np.min(contact[relevant]))), True

    @staticmethod
    def ground_at_xy(normal, offset, x, y):
        normal = np.asarray(normal, dtype=np.float64)
        z = (
            -float(offset) - normal[0] * float(x) - normal[1] * float(y)
        ) / max(1e-6, float(normal[2]))
        return np.asarray([float(x), float(y), z], dtype=np.float64)

    def project_world(self, target, header, camera_info):
        camera_frame = header.frame_id or camera_info.header.frame_id
        transform = self.lookup_transform(
            camera_frame, self.args.frame_id, header.stamp
        )
        rotation = quaternion_matrix(transform.transform.rotation)
        translation = np.asarray(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        target_camera = rotation @ np.asarray(target) + translation
        if target_camera[2] <= 0.05:
            return None
        camera_matrix = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
        distortion = np.asarray(camera_info.d, dtype=np.float64).reshape(-1, 1)
        projected, _ = cv2.fisheye.projectPoints(
            target_camera.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            camera_matrix,
            distortion,
        )
        u, v = projected.reshape(2)
        if not np.isfinite(u) or not np.isfinite(v):
            return None
        pixel = (int(round(float(u))), int(round(float(v))))
        if not (
            0 <= pixel[0] < camera_info.width
            and 0 <= pixel[1] < camera_info.height
        ):
            return None
        focal = 0.5 * (
            float(camera_matrix[0, 0]) + float(camera_matrix[1, 1])
        )
        radius = int(round(focal * 0.035 / max(0.2, float(target_camera[2]))))
        return {"pixel": pixel, "radius_px": max(3, min(48, radius))}

    def lookup_transform(self, target, source, stamp):
        try:
            return self.tf_buffer.lookup_transform(
                target,
                source,
                Time.from_msg(stamp),
                timeout=Duration(seconds=0.25),
            )
        except TransformException:
            try:
                return self.tf_buffer.lookup_transform(
                    target, source, Time(), timeout=Duration(seconds=0.4)
                )
            except TransformException as exc:
                raise RuntimeError(str(exc)) from exc

    def execute_candidate(self, candidate, epoch):
        with self.lock:
            if not self.active or epoch != self.task_epoch:
                return
            self.action_candidate = candidate
            self.action_in_progress = True
            self.phase = "MOVING"
            self.phase_reason = candidate.option
            self.scan_event = "goal_sent"
            self.scan_detail = f"{candidate.id} · {candidate.distance_m:.2f} m"
        if self.args.dry_run:
            self.finish_action(epoch, True, f"模拟执行 {candidate.option}")
            return
        self.publish_mission_status()
        goal = PoseStamped()
        goal.header.frame_id = self.args.frame_id
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = float(candidate.target_xyz[0])
        goal.pose.position.y = float(candidate.target_xyz[1])
        goal.pose.position.z = float(candidate.target_xyz[2])
        goal.pose.orientation.w = 1.0
        goal_id = f"{goal.header.stamp.sec}:{goal.header.stamp.nanosec}"
        with self.lock:
            self.action_goal_id = goal_id
        self.publish_goal_marker(candidate, goal_id)
        self.goal_pub.publish(goal)
        self.publish_status(
            {
                "ok": True,
                "control_mode": "scan_goal",
                "candidate": candidate.id,
                "goal_id": goal_id,
                "target_xyz": list(candidate.target_xyz),
                "reason": self.phase_reason,
            }
        )

    def finish_action(self, epoch, success, memory_line):
        slow_reason = ""
        with self.lock:
            if epoch != self.task_epoch:
                return
            yaw = float(self.latest_odom[2]) if self.latest_odom else 0.0
            macro = self.macro_manager.mark_action(
                success,
                yaw,
                memory_line,
            )
            if self.active and not success and macro is not None:
                slow_reason = (
                    f"SCAN 动作失败，候选 {macro.id} 状态变化"
                )
            self.memory.append_action(memory_line)
            memory_text = self.memory.text
            self.action_in_progress = False
            self.action_goal_id = ""
            self.action_candidate = None
            self.phase = "OBSERVE" if self.active else "IDLE"
            self.phase_reason = memory_line
            self.scan_event = "goal_reached" if success else "plan_failed"
            self.scan_detail = memory_line
            self.next_cycle_at = time.monotonic() + 0.7
            if success:
                self.stop_count += 1
        self.publish_stream_event(
            {
                "type": "action_result",
                "ok": bool(success),
                "reason": memory_line,
                "memory": memory_text,
            },
            epoch,
        )
        self.marker_pub.publish(
            MarkerArray(markers=self.delete_goal_markers())
        )
        self.publish_status(
            {
                "ok": bool(success),
                "mission_event": "action_completed" if success else "action_failed",
                "reason": memory_line,
            }
        )
        self.publish_mission_status()
        if slow_reason:
            self.request_slow_plan(slow_reason, epoch)

    def publish_goal_marker(self, candidate, goal_id):
        marker = Marker()
        marker.header.frame_id = self.args.frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "jev_navigation"
        marker.id = 1
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y = candidate.target_xyz[:2]
        marker.pose.position.z = candidate.target_xyz[2] + 0.02
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = 0.28
        marker.scale.z = 0.04
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = (
            1.0,
            0.15,
            0.05,
            0.95,
        )
        label = Marker()
        label.header = marker.header
        label.ns = "jev_navigation"
        label.id = 2
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = candidate.target_xyz[0]
        label.pose.position.y = candidate.target_xyz[1]
        label.pose.position.z = candidate.target_xyz[2] + 0.55
        label.pose.orientation.w = 1.0
        label.scale.z = 0.22
        label.color.r, label.color.g, label.color.b, label.color.a = (
            1.0,
            0.3,
            0.05,
            1.0,
        )
        label.text = f"{candidate.id} {candidate.distance_m:.2f} m"
        self.marker_pub.publish(MarkerArray(markers=[label, marker]))
        self.publish_status({"goal_id": goal_id, "candidate": candidate.id})

    def candidate_marker(self, candidate_index, part, marker_type):
        marker = Marker()
        marker.header.frame_id = self.args.frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "vlm_pixel_target"
        marker.id = {
            "stem": 100 + candidate_index,
            "head": 200 + candidate_index,
            "label": 300 + candidate_index,
        }[part]
        marker.type = marker_type
        return marker

    def clear_legacy_candidate_markers(self):
        markers = []
        for candidate_index in (2, 3):
            markers.extend(
                (
                    self.candidate_marker(
                        candidate_index, "stem", Marker.CYLINDER
                    ),
                    self.candidate_marker(
                        candidate_index, "head", Marker.SPHERE
                    ),
                    self.candidate_marker(
                        candidate_index, "label", Marker.TEXT_VIEW_FACING
                    ),
                )
            )
        for marker in markers:
            marker.action = Marker.DELETE
        self.marker_pub.publish(MarkerArray(markers=markers))

    def publish_candidate_markers(self, candidates, header):
        markers = []
        by_id = {
            candidate.id: candidate
            for candidate in candidates
            if candidate.kind == "forward" and candidate.target_xyz is not None
        }
        for candidate_id, index in (("HIT", 0), ("MID", 1)):
            candidate = by_id.get(candidate_id)
            stem = self.candidate_marker(index, "stem", Marker.CYLINDER)
            head = self.candidate_marker(index, "head", Marker.SPHERE)
            label = self.candidate_marker(
                index, "label", Marker.TEXT_VIEW_FACING
            )
            if header is not None:
                stem.header.stamp = header.stamp
                head.header.stamp = header.stamp
                label.header.stamp = header.stamp
            if candidate is None:
                stem.action = head.action = label.action = Marker.DELETE
                markers.extend((stem, head, label))
                continue
            x, y, z = candidate.target_xyz
            color = (
                (1.0, 0.2, 0.05, 0.95)
                if candidate.id == "HIT"
                else (1.0, 0.75, 0.02, 0.95)
            )
            stem.pose.position.x = x
            stem.pose.position.y = y
            stem.pose.position.z = z + 0.275
            stem.pose.orientation.w = 1.0
            stem.scale.x = stem.scale.y = 0.035
            stem.scale.z = 0.55
            stem.color.r, stem.color.g, stem.color.b, stem.color.a = color

            head.pose.position.x = x
            head.pose.position.y = y
            head.pose.position.z = z + 0.58
            head.pose.orientation.w = 1.0
            head.scale.x = head.scale.y = head.scale.z = 0.11
            head.color.r, head.color.g, head.color.b, head.color.a = color

            label.pose.position.x = x
            label.pose.position.y = y
            label.pose.position.z = z + 0.8
            label.pose.orientation.w = 1.0
            label.scale.z = 0.14
            label.color.r, label.color.g, label.color.b, label.color.a = color
            label.text = candidate.id
            markers.extend((stem, head, label))
        self.marker_pub.publish(MarkerArray(markers=markers))

    def delete_goal_markers(self):
        markers = []
        for marker_id in (1, 2):
            marker = Marker()
            marker.header.frame_id = self.args.frame_id
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "jev_navigation"
            marker.id = marker_id
            marker.action = Marker.DELETE
            markers.append(marker)
        return markers

    def request_slow_plan(self, reason, epoch=None):
        with self.lock:
            if not self.active:
                return
            if epoch is not None and epoch != self.task_epoch:
                return
            if (
                self.plan_worker is not None
                and self.plan_worker.is_alive()
            ):
                self.pending_slow_reason = reason
                return
            request_epoch = self.task_epoch
            self.plan_worker_epoch = request_epoch
            self.slow_plan_request_reason = reason
            self.plan_worker = threading.Thread(
                target=self.plan_cycle,
                args=(request_epoch, reason),
                name="jev-slow-plan",
                daemon=True,
            )
            self.plan_worker.start()

    def plan_cycle(self, epoch, request_reason):
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self.lock:
                    image = None
                    if self.latest_overlay is not None:
                        image = self.latest_overlay.copy()
                    elif self.latest_image is not None:
                        image = self.latest_image.copy()
                if image is not None:
                    break
                time.sleep(0.1)
            if image is None:
                raise RuntimeError("slow plan has no camera frame")
            front_jpeg = cv2.imencode(
                ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84]
            )[1].tobytes()
            topdown = cv2.imread(
                str(self.args.topdown_image_path),
                cv2.IMREAD_COLOR,
            )
            topdown_jpeg = (
                cv2.imencode(
                    ".jpg", topdown, [cv2.IMWRITE_JPEG_QUALITY, 84]
                )[1].tobytes()
                if topdown is not None
                else None
            )
            metadata = self.read_metadata()
            with self.lock:
                if not self.active or epoch != self.task_epoch:
                    return
                origin, _, yaw = self.latest_odom
                self.macro_manager.update(
                    metadata,
                    (float(origin[0]), float(origin[1])),
                    float(yaw),
                )
                macro = self.macro_manager.snapshot()[:6]
                memory = self.memory.snapshot()
                action = self.action_candidate or self.last_decision
                navigation_state = {
                    "robot_pose": {
                        "x": float(origin[0]),
                        "y": float(origin[1]),
                        "z": float(origin[2]),
                        "yaw_deg": math.degrees(float(yaw)),
                    },
                    "recent_route": list(self.route_history[-8:]),
                    "current_action": (
                        {
                            "id": action.id,
                            "distance_m": action.distance_m,
                            "target_xyz": action.target_xyz,
                        }
                        if hasattr(action, "id")
                        else action
                    ),
                    "request_reason": request_reason,
                    "elapsed_s": round(
                        time.monotonic() - self.task_started_at, 1
                    ),
                }
                self.slow_plan_state = "running"
                self.slow_plan_detail = (
                    f"{request_reason}：VLM 正在判断当前子任务和视觉证据"
                )
            self.publish_mission_status()
            decision = request_plan_update(
                self.args.api_url,
                os.environ.get("VLM_API_KEY", ""),
                self.args.model,
                memory,
                macro,
                front_jpeg,
                topdown_jpeg,
                self.args.api_timeout,
                navigation_state=navigation_state,
                on_context=lambda system_prompt, prompt, images:
                    self.capture_vlm_context(
                        epoch,
                        request_reason,
                        system_prompt,
                        prompt,
                        images,
                    ),
            )
            with self.lock:
                if not self.active or epoch != self.task_epoch:
                    return
                self.memory.apply_plan(decision)
                self.macro_manager.apply_assessments(
                    decision.candidate_assessments
                )
                self.slow_plan_state = decision.status
                self.slow_plan_detail = (
                    decision.evidence
                    or {
                        "continue": "继续当前子任务",
                        "advance": "进入下一子任务",
                        "complete": "原任务完成",
                    }.get(decision.status, decision.status)
                )
                if decision.status == "complete":
                    self.active = False
                    self.phase = "TARGET_FOUND"
                    self.phase_reason = (
                        decision.evidence or "VLM 确认任务完成"
                    )
                else:
                    self.phase_reason = (
                        f"VLM 更新：{self.memory.subtask}"
                        if decision.status == "advance"
                        else "VLM 确认继续当前子任务"
                    )
            self.publish_stream_event(
                {
                    "type": "vlm_plan",
                    "status": decision.status,
                    "subtask": self.memory.subtask,
                    "completion": self.memory.completion,
                    "evidence": decision.evidence,
                    "request_reason": request_reason,
                    "candidate_assessment": list(
                        decision.candidate_assessments
                    ),
                },
                epoch,
            )
        except Exception as exc:
            current = False
            with self.lock:
                if self.active and epoch == self.task_epoch:
                    current = True
                    self.phase_reason = f"VLM 慢思考重试：{exc}"
                    self.slow_plan_state = "error"
                    self.slow_plan_detail = str(exc)
            self.get_logger().warning("VLM plan update failed: %s" % exc)
            if current:
                self.publish_stream_event(
                    {
                        "type": "error",
                        "source": "slow_plan",
                        "text": str(exc),
                    },
                    epoch,
                )
        finally:
            next_reason = ""
            next_epoch = epoch
            with self.lock:
                if self.plan_worker_epoch == epoch:
                    self.plan_worker = None
                    self.plan_worker_epoch = 0
                if self.active and self.pending_slow_reason:
                    next_reason = self.pending_slow_reason
                    self.pending_slow_reason = ""
                    next_epoch = self.task_epoch
            self.publish_mission_status()
        if next_reason:
            self.request_slow_plan(next_reason, next_epoch)

    def read_metadata(self):
        try:
            return json.loads(
                Path(self.args.navigation_metadata_path).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError):
            return {}

    def publish_stream_event(self, event, epoch):
        with self.lock:
            if epoch != self.task_epoch:
                return
            payload = dict(event)
            payload["task_epoch"] = self.task_epoch
        self.stream_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False))
        )

    def capture_vlm_context(
        self,
        epoch,
        request_reason,
        system_prompt,
        prompt,
        images,
    ):
        with self.lock:
            if not self.active or epoch != self.task_epoch:
                return
            self.vlm_context = {
                "system_prompt": system_prompt,
                "prompt": prompt,
                "images": [label for label, _ in images],
                "captured_at": time.strftime("%H:%M:%S"),
                "request_reason": request_reason,
            }
        self.publish_mission_status()

    def publish_topdown(self):
        path = Path(self.args.topdown_image_path)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return
        if mtime == self.last_topdown_mtime_ns:
            return
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            return
        message = Image()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        message.height, message.width = image.shape[:2]
        message.encoding = "bgr8"
        message.step = message.width * 3
        message.data = np.ascontiguousarray(image).tobytes()
        self.topdown_pub.publish(message)
        self.last_topdown_mtime_ns = mtime


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-topic", default="/go2/front_camera/image_raw")
    parser.add_argument("--camera-info-topic", default="/go2/front_camera/camera_info")
    parser.add_argument("--cloud-topic", default="/LIO/clouds_lidar")
    parser.add_argument("--obstacle-cloud-topic", default="/grid_map/occupancy")
    parser.add_argument("--odom-topic", default="/LIO/odom_vehicle")
    parser.add_argument("--mission-control-topic", default="/mission/control")
    parser.add_argument("--mission-status-topic", default="/mission/status")
    parser.add_argument("--navigation-status-topic", default="/planning/navigation_status")
    parser.add_argument("--navigation-command-topic", default="/planning/navigation_command")
    parser.add_argument("--goal-topic", default="/planning/mission_goal")
    parser.add_argument("--image-output-topic", default="/go2/front_camera/vlm_point_overlay")
    parser.add_argument("--marker-topic", default="/vlm_pixel_shadow")
    parser.add_argument("--status-topic", default="/vlm_pixel_shadow/status")
    parser.add_argument("--stream-topic", default="/vlm_pixel_shadow/stream")
    parser.add_argument("--topdown-topic", default="/vlm_navigation/topdown")
    parser.add_argument("--frame-id", default="world")
    parser.add_argument("--ground-z", type=float, default=None)
    parser.add_argument("--max-forward-distance", type=float, default=4.5)
    parser.add_argument("--robot-cylinder-radius", type=float, default=0.18)
    parser.add_argument("--robot-cylinder-offset", type=float, default=0.18)
    parser.add_argument("--map-resolution", type=float, default=0.05)
    parser.add_argument("--cloud-history-seconds", type=float, default=5.0)
    parser.add_argument("--cloud-history-frames", type=int, default=60)
    parser.add_argument("--jev-url", default="http://10.126.56.7:8771/decide")
    parser.add_argument("--jev-timeout", type=float, default=20.0)
    parser.add_argument("--api-url", default="http://127.0.0.1:8001/v1/chat/completions")
    parser.add_argument("--model", default="unsloth/Qwen3.5-27B-GGUF")
    parser.add_argument("--api-timeout", type=float, default=60.0)
    parser.add_argument("--navigation-metadata-path", default=str(
        LOCAL_WS / "debug/pointcloud_views/vlm_navigation_current.json"
    ))
    parser.add_argument("--topdown-image-path", default=str(
        LOCAL_WS / "debug/pointcloud_views/mid360_topdown_5s.png"
    ))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main():
    parser = build_parser()
    args, ros_args = parser.parse_known_args()
    if args.max_forward_distance <= 0.3:
        parser.error("max forward distance is too short")
    if args.robot_cylinder_radius <= 0.0:
        parser.error("robot cylinder radius must be positive")
    if args.robot_cylinder_offset < 0.0:
        parser.error("robot cylinder offset must be non-negative")
    if args.map_resolution <= 0.0:
        parser.error("map resolution must be positive")
    rclpy.init(args=ros_args)
    node = JevNavigation(args)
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
