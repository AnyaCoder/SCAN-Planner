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
from uuid import uuid4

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
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


HERE = Path(__file__).resolve().parent
LOCAL_WS = HERE.parent
SCRIPTS = LOCAL_WS / "src/planner/plan_manage/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from planner import (  # noqa: E402
    JEV_ACTION_INSTRUCTION,
    JEV_SCENE_DESCRIPTION,
    MacroCandidateManager,
    build_jev_decision,
    navigation_candidate,
    request_plan_update,
    turn_candidate,
)
from camera import FrameHistory, OverlayFrame, decode_image, draw_candidates
from control import CommandLedger
from memory import SubtaskMemory
from geometry import ground_at_xy, pointcloud_xyz, ray_cylinder_clearance
from motion import run_turn

from vlm_ground_projection import (  # noqa: E402
    ground_plane,
)
from vlm_camera import (  # noqa: E402
    bgr_to_image_message,
    quaternion_matrix,
)


def candidate_action_text(candidate):
    if candidate.kind == "turn" and candidate.yaw_delta_rad is not None:
        direction = "左转" if candidate.yaw_delta_rad > 0.0 else "右转"
        turn_deg = abs(math.degrees(float(candidate.yaw_delta_rad)))
        return f"{direction} {turn_deg:.0f} 度"
    if candidate.distance_m is not None:
        return f"前行 {candidate.distance_m:.2f} 米"
    return candidate.option


class JevNavigation(Node):
    def __init__(self, args):
        super().__init__("jev_navigation")
        self.args = args
        self.lock = threading.Lock()
        self.latest_image_message = None
        self.latest_image_received_at = 0.0
        self.last_overlay_message = None
        self.latest_overlay_frame = None
        self.frame_history = FrameHistory()
        self.commands = CommandLedger()
        self.control_result = {}
        self.pending_assessment = None
        self.latest_header = None
        self.latest_camera_info = None
        self.latest_odom = None
        self.latest_odom_received_at = 0.0
        self.last_stationary_pose = None
        self.stationary_since = None
        self.cloud_history = deque(maxlen=args.cloud_history_frames)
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
            "messages": [],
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
        self.action_id = ""
        self.action_manual = False
        self.turn_cancel = threading.Event()
        self.candidate_preview = []
        self.candidate_preview_at = 0.0
        self.candidate_worker = None
        self.candidate_build_lock = threading.Lock()
        self.next_candidate_refresh_at = 0.0
        self.last_candidate_warning_at = 0.0
        self.last_live_overlay_at = 0.0
        self.live_overlay_worker = None
        self.live_overlay_ready = False
        self.next_cycle_at = 0.0
        self.last_topdown_mtime_ns = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        preview_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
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

        self.create_subscription(
            CompressedImage,
            args.image_topic,
            self.on_compressed_image,
            image_qos,
        )
        self.create_subscription(
            CameraInfo, args.camera_info_topic, self.on_camera_info, info_qos
        )
        self.create_subscription(
            PointCloud2, args.cloud_topic, self.on_cloud, qos_profile_sensor_data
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
        self.image_pub = self.create_publisher(
            Image, args.image_output_topic, image_qos
        )
        self.visible_candidate_pub = self.create_publisher(
            String, args.visible_candidate_topic, preview_qos
        )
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
        self.publish_mission_status()
        self.get_logger().info(
            "Jev navigation ready; Jev=%s VLM=%s"
            % (args.jev_url, args.api_url)
        )

    def on_compressed_image(self, message):
        # The ROS callback only retains the latest compressed frame.
        with self.lock:
            previous = self.latest_image_message
            if previous is not None and message.header == previous.header:
                return
            self.latest_image_message = message
            self.latest_image_received_at = time.monotonic()
            self.latest_header = message.header

    def process_live_overlay(self, message, received_at):
        try:
            with self.lock:
                camera_info = self.latest_camera_info
                candidates = list(self.candidate_preview)
                candidates_at = self.candidate_preview_at
            if camera_info is None:
                return
            image = decode_image(message)
            try:
                candidates = self.reproject_candidates(candidates, message.header, camera_info)
            except RuntimeError as exc:
                self.warn_camera("camera reprojection failed", exc)
                candidates = [replace(candidate, pixel=None) for candidate in candidates]
            annotated = draw_candidates(image, camera_info, candidates)
            frame = OverlayFrame(annotated, message.header, tuple(candidates), received_at)
            assessment_text = ""
            with self.lock:
                self.latest_overlay_frame = frame
                self.frame_history.add(frame)
                if self.pending_assessment is not None:
                    action_id, completed_at = self.pending_assessment
                    if (
                        received_at > completed_at and candidates_at > completed_at
                        and not self.action_in_progress
                    ):
                        assessment_text = self.memory.assess_action(
                            action_id,
                            "passable"
                            if any(item.pixel is not None for item in candidates)
                            else "blocked",
                        )
                        self.pending_assessment = None
                epoch = self.task_epoch
            self.publish_visible_candidate_options(candidates, message.header)
            self.image_pub.publish(bgr_to_image_message(annotated, message.header))
            if assessment_text:
                self.publish_stream_event(
                    {"type": "local_action_assessment", "text": assessment_text}, epoch
                )
                self.publish_mission_status()
            if not self.live_overlay_ready:
                self.live_overlay_ready = True
                self.get_logger().info("live camera overlay ready")
        except Exception as exc:
            self.warn_camera("camera overlay failed", exc)

    def warn_camera(self, message, exc):
        now = time.monotonic()
        with self.lock:
            report = now - self.last_candidate_warning_at >= 2.0
            if report:
                self.last_candidate_warning_at = now
        if report:
            self.get_logger().warning("%s: %s" % (message, exc))

    def publish_visible_candidate_options(self, candidates, header):
        visible = [
            candidate
            for candidate in candidates
            if candidate.kind == "forward" and candidate.pixel is not None
        ]
        with self.lock:
            odom = self.latest_odom
        robot_yaw = None if odom is None else float(odom[2])
        payload = {
            "frame_stamp_ns": (
                int(header.stamp.sec) * 1_000_000_000
                + int(header.stamp.nanosec)
            ),
            "frame_id": self.args.frame_id,
            "robot_yaw_rad": robot_yaw,
            "stationary": self.is_stationary(),
            "scene_description": JEV_SCENE_DESCRIPTION,
            "action_instruction": JEV_ACTION_INSTRUCTION,
            "candidates": [
                {
                    "id": candidate.id,
                    "option": candidate.option,
                    "distance_m": candidate.distance_m,
                    "target_xyz": list(candidate.target_xyz),
                    "pixel": list(candidate.pixel),
                }
                for candidate in visible
            ],
        }
        self.visible_candidate_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False))
        )

    def on_camera_info(self, message):
        with self.lock:
            self.latest_camera_info = message

    def on_odom(self, message):
        pose = message.pose.pose
        rotation = quaternion_matrix(pose.orientation)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        now = time.monotonic()
        position = (
            float(pose.position.x),
            float(pose.position.y),
            float(yaw),
        )
        with self.lock:
            self.latest_odom_received_at = now
            self.latest_odom = (
                np.asarray(
                    [pose.position.x, pose.position.y, pose.position.z],
                    dtype=np.float64,
                ),
                rotation,
                yaw,
            )
            if self.last_stationary_pose is not None:
                previous = self.last_stationary_pose
                moved = (
                    math.hypot(
                        position[0] - previous[0],
                        position[1] - previous[1],
                    )
                    >= 0.005
                    or abs(
                        (position[2] - previous[2] + math.pi)
                        % (2.0 * math.pi)
                        - math.pi
                    )
                    >= math.radians(0.1)
                )
                if moved or self.stationary_since is None:
                    self.stationary_since = now
            else:
                self.stationary_since = now
            self.last_stationary_pose = position

    def on_cloud(self, message):
        points = pointcloud_xyz(message)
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

    def on_mission_control(self, message):
        try:
            command = json.loads(message.data)
        except json.JSONDecodeError:
            return
        if not isinstance(command, dict):
            return
        request_id = str(command.get("request_id") or "")
        previous = self.commands.get(request_id)
        if previous is not None:
            self.control_result = previous
            self.publish_mission_status()
            return
        accepted, reason = True, ""
        try:
            if "task_epoch" in command and command["task_epoch"] != self.task_epoch:
                raise ValueError("任务已更新，请重新判断")
            self.apply_control(command)
        except (ValueError, RuntimeError) as exc:
            accepted, reason = False, str(exc)
        self.control_result = {
            "request_id": request_id, "accepted": accepted, "reason": reason,
        }
        self.commands.remember(request_id, self.control_result)
        self.publish_mission_status()

    def apply_control(self, command):
        action = command.get("command")
        if action in ("start", "restart"):
            instruction = " ".join(str(command.get("instruction", "")).split())
            if not instruction:
                raise ValueError("任务内容为空")
            if action == "start" and self.active and instruction == self.memory.task:
                return
            self.stop_mission("启动新任务")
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
                    "system_prompt": "", "prompt": "", "images": [],
                    "messages": [], "request_reason": "",
                }
                self.scan_event = "idle"
                self.scan_detail = "无目标"
                self.stop_count = 0
                self.next_cycle_at = time.monotonic()
            self.request_slow_plan("任务启动")
        elif action == "stop":
            self.stop_mission(str(command.get("reason") or "操作员停止任务"))
        elif action == "clear_local_memory":
            with self.lock:
                self.memory.clear_local()
                self.pending_assessment = None
                epoch = self.task_epoch
            self.publish_stream_event({"type": "local_memory_cleared", "scope": "local"}, epoch)
        elif action == "set_short_term_memory":
            with self.lock:
                previous = self.memory.short_term
                self.memory.set_short_term(command.get("text", ""))
                text, epoch = self.memory.short_term, self.task_epoch
            if text != previous:
                self.publish_stream_event({"type": "short_term_memory", "text": text}, epoch)
        elif action == "execute_manual_action":
            if command.get("task_epoch") != self.task_epoch:
                raise ValueError("任务已更新，请重新判断")
            request_id = str(command.get("request_id") or "")
            if not request_id:
                raise ValueError("执行动作需要 request_id")
            action_id = str(command.get("action_id") or "")
            stamp_ns = command.get("frame_stamp_ns")
            if not isinstance(stamp_ns, int):
                raise ValueError("相机帧编号无效")
            with self.lock:
                if self.active or self.action_in_progress:
                    raise ValueError("已有动作或自动任务正在执行")
                frame = self.frame_history.get(stamp_ns)
                if frame is None:
                    raise ValueError("画面已过期，请重新判断")
                if action_id in {"TURN_LEFT", "TURN_RIGHT"}:
                    candidate = turn_candidate(action_id[len("TURN_"):].lower())
                else:
                    candidate = next(
                        (item for item in frame.candidates
                         if item.id == action_id and item.pixel is not None), None,
                    )
                epoch = self.task_epoch
            if candidate is None:
                raise ValueError("判断画面里没有这个地面点")
            if not self.is_stationary():
                raise ValueError("等待机器人停稳")
            if not self.execute_candidate(candidate, epoch, manual=True, request_id=request_id):
                raise ValueError("任务已更新，请重新判断")
        else:
            raise ValueError("未知控制命令")

    def on_navigation_status(self, message):
        try:
            data = json.loads(message.data)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        with self.lock:
            goal_id = self.action_goal_id
            candidate = self.action_candidate
            epoch = self.task_epoch
            action_id = self.action_id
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
            action_text = candidate_action_text(candidate)
            self.finish_action(
                epoch,
                action_id,
                success,
                action_text
                + "，结果"
                + ("成功" if success else f"失败：{detail}"),
                action_text=action_text,
                update_macro=candidate.kind == "forward",
            )

    def stop_mission(self, reason):
        with self.lock:
            self.active = False
            self.turn_cancel.set()
            goal_id = self.action_goal_id
            self.action_in_progress = False
            self.action_goal_id = ""
            self.action_candidate = None
            self.pending_assessment = None
            self.phase = "IDLE"
            self.phase_reason = reason
            self.pending_slow_reason = ""
            self.scan_event = "goal_cancelled" if goal_id else "idle"
            self.scan_detail = reason if goal_id else "无目标"
            if goal_id:
                self.navigation_command_pub.publish(String(data=f"cancel {goal_id}"))
        self.marker_pub.publish(MarkerArray(markers=self.delete_goal_markers()))
        self.publish_mission_status()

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
                "action_in_progress": self.action_in_progress,
                "action_request_id": self.action_id,
                "control_result": dict(self.control_result),
                "reason": self.phase_reason,
                "instruction": self.memory.task,
                "subtask": self.memory.subtask,
                "completion": self.memory.completion,
                "local_memory": {
                    "recent": self.memory.local_text,
                    "short_term": self.memory.short_term,
                },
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

    def is_stationary(self):
        with self.lock:
            return (
                self.stationary_since is not None
                and time.monotonic() - self.stationary_since >= 0.5
                and time.monotonic() - self.latest_odom_received_at < 1.0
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
            if (
                self.latest_image_message is not None
                and self.latest_image_message is not self.last_overlay_message
                and now - self.last_live_overlay_at >= 0.5
                and (self.live_overlay_worker is None or not self.live_overlay_worker.is_alive())
            ):
                self.last_live_overlay_at = now
                self.last_overlay_message = self.latest_image_message
                self.live_overlay_worker = threading.Thread(
                    target=self.process_live_overlay,
                    args=(self.latest_image_message, self.latest_image_received_at),
                    name="jev-live-overlay", daemon=True,
                )
                self.live_overlay_worker.start()
            active = self.active
            action = self.action_in_progress
            ready = (
                self.latest_image_message is not None
                and now - self.latest_image_received_at < 2.0
                and self.latest_header is not None
                and self.latest_camera_info is not None
                and self.latest_odom is not None
                and now - self.latest_odom_received_at < 1.0
                and bool(self.cloud_history)
                and now - self.cloud_history[-1][3] < 1.0
                and now - self.cloud_history[0][3] >= 1.0
            )
            due = now >= self.next_cycle_at
            stationary = (
                self.stationary_since is not None
                and now - self.stationary_since >= 0.5
            )
            fast_running = self.fast_worker is not None and self.fast_worker.is_alive()
            candidate_running = (
                self.candidate_worker is not None
                and self.candidate_worker.is_alive()
            )
            candidate_due = now >= self.next_candidate_refresh_at
            epoch = self.task_epoch
        if ready and candidate_due and not candidate_running:
            with self.lock:
                self.next_candidate_refresh_at = now + 1.0
            self.candidate_worker = threading.Thread(
                target=self.refresh_candidates,
                args=(epoch,),
                name="jev-candidate-refresh",
                daemon=True,
            )
            self.candidate_worker.start()
            candidate_running = True
        if (
            active
            and self.latest_overlay_frame is not None
            and ready
            and not action
            and due
            and stationary
            and self.pending_assessment is None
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

    def refresh_candidates(self, epoch):
        try:
            with self.lock:
                header = self.latest_header
                camera_info = self.latest_camera_info
            if header is None or camera_info is None:
                raise RuntimeError("camera metadata is unavailable")
            candidates = self.build_candidate_set(header, camera_info, epoch)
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
                self.next_candidate_refresh_at = time.monotonic() + 1.0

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

    def build_candidate_set(self, header, camera_info, epoch=None):
        with self.candidate_build_lock:
            candidates = self.build_candidates(header, camera_info)
        with self.lock:
            if epoch is None or epoch == self.task_epoch:
                self.candidate_preview = list(candidates)
                self.candidate_preview_at = time.monotonic()
        return candidates

    def fast_cycle(self, epoch):
        try:
            with self.lock:
                frame = self.latest_overlay_frame
                revision = self.memory.revision
            if frame is None or time.monotonic() - frame.received_at > 2.0:
                raise RuntimeError("waiting for a fresh camera overlay")
            header = frame.header
            candidates = frame.candidates
            visible_forward = [
                candidate
                for candidate in candidates
                if candidate.kind == "forward" and candidate.pixel is not None
            ]
            choices = list(visible_forward)
            choices.extend([turn_candidate("left"), turn_candidate("right")])
            encoded = cv2.imencode(
                ".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 88]
            )[1].tobytes()
            state, macro, jev_history = self.decision_state(choices)
            decision = build_jev_decision(
                state,
                choices,
                encoded,
                self.args.jev_url,
                self.args.jev_timeout,
                history=jev_history,
            )
            with self.lock:
                if (
                    not self.active or epoch != self.task_epoch
                    or revision != self.memory.revision or self.action_in_progress
                ):
                    return
                chosen = next(
                    candidate
                    for candidate in choices
                    if candidate.id == decision.action_id
                )
                self.phase_reason = (
                    f"Jev 选择 {chosen.option}；{decision.reason}"
                )
                self.memory.append_jev_exchange(
                    decision.request_text,
                    decision.response_text,
                )
                self.last_decision = {
                    "action": chosen.id,
                    "kind": chosen.kind,
                    "distance_m": chosen.distance_m,
                    "target_xyz": chosen.target_xyz,
                    "request_vlm": decision.request_vlm,
                    "reason": decision.reason,
                }
            if decision.request_vlm:
                self.request_slow_plan("Jev 请求慢思考", epoch)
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
            self.execute_candidate(chosen, epoch, revision=revision)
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
                JEV_SCENE_DESCRIPTION
                + JEV_ACTION_INSTRUCTION
                + "\n\n"
                + f"Task: {self.memory.task}\n"
                f"Subtask: {self.memory.subtask}\n"
                f"Done when: {self.memory.completion}\n"
                f"Short-term memory:\n"
                f"{self.memory.short_term or '(empty)'}\n"
                f"Recent action history:\n"
                f"{self.memory.local_text or '(empty)'}\n"
                "Actions: "
                + "; ".join(candidate.option for candidate in candidates)
            )
            jev_history = [
                dict(item) for item in self.memory.jev_history
            ][-4:]
        return state, macro, jev_history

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
        if odom is None:
            raise RuntimeError("robot pose or obstacle cloud is unavailable")

        origin = np.asarray(odom[0], dtype=np.float64)
        direction_xy = np.asarray(odom[1][:2, 0], dtype=np.float64)
        direction_xy /= max(1e-9, float(np.linalg.norm(direction_xy)))
        direction = np.asarray(
            [direction_xy[0], direction_xy[1], 0.0], dtype=np.float64
        )
        snapshot = self.cloud_snapshot()
        obstacle_points = snapshot["points_world"]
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
        clearance, found = ray_cylinder_clearance(
            ray_origin,
            direction,
            obstacle_points,
            self.args.robot_cylinder_radius,
            self.args.robot_cylinder_offset,
            self.args.max_forward_distance,
        )
        if not found:
            clearance = self.args.max_forward_distance
        hit_point = origin + clearance * direction

        normal, offset, _ = ground_plane(snapshot, self.args.ground_z)
        midpoint = 0.5 * (origin + hit_point)
        hit_ground = ground_at_xy(
            normal, offset, hit_point[0], hit_point[1]
        )
        midpoint_ground = ground_at_xy(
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

    def execute_candidate(self, candidate, epoch, manual=False, request_id="", revision=None):
        with self.lock:
            if (
                epoch != self.task_epoch or self.action_in_progress
                or (not manual and not self.active) or (manual and self.active)
                or (revision is not None and revision != self.memory.revision)
            ):
                return False
            action_id = request_id or uuid4().hex
            self.action_id = action_id
            self.action_manual = manual
            self.action_candidate = candidate
            self.action_in_progress = True
            self.turn_cancel = threading.Event()
            cancel = self.turn_cancel
            self.phase = "MOVING"
            self.phase_reason = candidate.option
            self.scan_event = "goal_sent"
            self.scan_detail = candidate.option
        if self.args.dry_run:
            self.finish_action(
                epoch, action_id, True, f"模拟执行 {candidate.option}",
                action_text=candidate_action_text(candidate),
                update_macro=not manual and candidate.kind == "forward",
            )
            return True
        if candidate.kind == "turn":
            threading.Thread(
                target=self.run_sport_turn,
                args=(candidate, epoch, action_id, cancel),
                name="jev-sport-turn", daemon=True,
            ).start()
        else:
            goal = PoseStamped()
            goal.header.frame_id = self.args.frame_id
            goal.header.stamp = self.get_clock().now().to_msg()
            goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = candidate.target_xyz
            goal.pose.orientation.w = 1.0
            with self.lock:
                if epoch != self.task_epoch or not self.action_in_progress:
                    return False
                self.action_goal_id = f"{goal.header.stamp.sec}:{goal.header.stamp.nanosec}"
                self.publish_goal_marker(candidate, self.action_goal_id)
                self.goal_pub.publish(goal)
        self.publish_mission_status()
        return True

    def run_sport_turn(self, candidate, epoch, action_id, cancel):
        direction = "left" if candidate.yaw_delta_rad > 0.0 else "right"
        turn_deg = abs(math.degrees(float(candidate.yaw_delta_rad)))
        command = [
            str(LOCAL_WS / "tools/run_sport_turn.sh"),
            "--direction", direction, "--angle-deg", f"{turn_deg:.2f}",
            "--yaw-rate", f"{self.args.turn_yaw_rate:.3f}",
            "--rate-hz", f"{self.args.turn_command_rate:.1f}", "--watch-stdin",
        ]
        success, detail = run_turn(command, LOCAL_WS, cancel, self.args.turn_timeout)
        action_text = candidate_action_text(candidate)
        self.finish_action(
            epoch, action_id, success,
            action_text if success else f"{action_text}，结果失败：{detail[-500:]}",
            action_text=action_text, update_macro=False,
        )

    def finish_action(
        self,
        epoch,
        action_id,
        success,
        memory_line,
        action_text=None,
        update_macro=True,
    ):
        slow_reason = ""
        with self.lock:
            if (
                epoch != self.task_epoch or not self.action_in_progress
                or action_id != self.action_id
            ):
                return
            update_macro = update_macro and not self.action_manual
            yaw = float(self.latest_odom[2]) if self.latest_odom else 0.0
            macro = (
                self.macro_manager.mark_action(
                    success,
                    yaw,
                    memory_line,
                )
                if update_macro
                else None
            )
            if self.active and not success and macro is not None:
                slow_reason = (
                    f"SCAN 动作失败，候选 {macro.id} 状态变化"
                )
            if action_text:
                self.memory.record_action(action_text, action_id)
                self.pending_assessment = (action_id, time.monotonic())
            else:
                self.memory.append(memory_line)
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
                    frame = self.latest_overlay_frame
                    image = None if frame is None else frame.image.copy()
                if image is not None:
                    break
                time.sleep(0.1)
            if image is None:
                raise RuntimeError("slow plan has no camera frame")
            front_jpeg = cv2.imencode(
                ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84]
            )[1].tobytes()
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
                self.args.api_timeout,
                navigation_state=navigation_state,
                on_context=lambda system_prompt, prompt, images, history:
                    self.capture_vlm_context(
                        epoch,
                        request_reason,
                        system_prompt,
                        prompt,
                        images,
                        history,
                    ),
            )
            with self.lock:
                if (
                    not self.active or epoch != self.task_epoch
                    or memory.revision != self.memory.revision
                ):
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
                    self.turn_cancel.set()
                    if self.action_goal_id:
                        self.navigation_command_pub.publish(
                            String(data=f"cancel {self.action_goal_id}")
                        )
                    self.action_in_progress = False
                    self.action_goal_id = ""
                    self.action_candidate = None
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
        history,
    ):
        with self.lock:
            if not self.active or epoch != self.task_epoch:
                return
            messages = [
                {
                    "role": str(item.get("role", "")),
                    "content": str(item.get("content", "")),
                }
                for item in history
            ]
            messages.append({"role": "user", "content": prompt})
            self.vlm_context = {
                "system_prompt": system_prompt,
                "prompt": prompt,
                "images": [label for label, _ in images],
                "messages": messages,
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
    parser.add_argument(
        "--image-topic",
        default="/go2/front_camera/image_raw/compressed",
    )
    parser.add_argument("--camera-info-topic", default="/go2/front_camera/camera_info")
    parser.add_argument("--cloud-topic", default="/LIO/clouds_lidar")
    parser.add_argument("--odom-topic", default="/LIO/odom_vehicle")
    parser.add_argument("--mission-control-topic", default="/mission/control")
    parser.add_argument("--mission-status-topic", default="/mission/status")
    parser.add_argument("--navigation-status-topic", default="/planning/navigation_status")
    parser.add_argument("--navigation-command-topic", default="/planning/navigation_command")
    parser.add_argument("--goal-topic", default="/planning/mission_goal")
    parser.add_argument("--image-output-topic", default="/go2/front_camera/vlm_point_overlay")
    parser.add_argument(
        "--visible-candidate-topic",
        default="/go2/front_camera/visible_candidates",
    )
    parser.add_argument("--marker-topic", default="/vlm_pixel_shadow")
    parser.add_argument("--status-topic", default="/vlm_pixel_shadow/status")
    parser.add_argument("--stream-topic", default="/vlm_pixel_shadow/stream")
    parser.add_argument("--topdown-topic", default="/vlm_navigation/topdown")
    parser.add_argument("--frame-id", default="world")
    parser.add_argument("--ground-z", type=float, default=None)
    parser.add_argument("--max-forward-distance", type=float, default=4.5)
    parser.add_argument("--robot-cylinder-radius", type=float, default=0.215)
    parser.add_argument("--robot-cylinder-offset", type=float, default=0.20)
    parser.add_argument("--cloud-history-seconds", type=float, default=5.0)
    parser.add_argument("--cloud-history-frames", type=int, default=60)
    parser.add_argument("--jev-url", default="http://10.126.56.7:8771/decide")
    parser.add_argument("--jev-timeout", type=float, default=20.0)
    parser.add_argument(
        "--turn-yaw-rate",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--turn-command-rate",
        type=float,
        default=100.0,
    )
    parser.add_argument("--turn-timeout", type=float, default=30.0)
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
