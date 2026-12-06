"""ROS 2 adapter for the ProFocus mission and the SCAN navigation protocol."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from math import atan2, cos, degrees, sin, sqrt
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from urllib.error import URLError
from uuid import uuid4

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from .candidates import propose_candidates
from .depth import MonoDepth, camera_intrinsics
from .mission import run_mission
from .model import Model
from .protocol import Action, Ask, BatchAsk, Candidates, Observe, Reachable, View
from .search import Pose
from .segment import Sam2
from .vision import Observation, annotate_waypoints, quaternion_matrix, topdown

sys.path.insert(0, str(Path(get_package_prefix("scan_planner")) / "lib" / "scan_planner"))


class ProFocus(Node):
    def __init__(self, model, frame, camera_topic, depth, segmenter, sport_host):
        super().__init__("profocus")
        self.model = model
        self.depth = depth
        self.segmenter = segmenter
        self.sport_host = sport_host
        self.sport_turn = None
        self.frame = frame
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.neighbor_request = None
        self.mission = self.operation = self.goal_id = self.candidate_key = None
        self.instruction = ""
        self.stop_count = 0
        self.odom = self.calibration = None
        self.map_clouds = deque()
        self.camera_frames = deque(maxlen=6)
        self.camera_waypoints = []
        self.overlay_received = 0.0
        self.still_since = None
        self.deadline = self.lease_at = self.settle_after = 0.0
        self.last_map_at = 0.0
        self.observation_wait = ""
        self.receipt = self.stop_reason = None
        self.scan_command = self.create_publisher(String, "/planning/navigation_command", 10)
        self.scan_goal = self.create_publisher(PoseStamped, "/planning/mission_goal", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = self.create_publisher(String, "/profocus/status", latched)
        self.map = self.create_publisher(Image, "/profocus/topdown", latched)
        self.camera_overlay = self.create_publisher(Image, "/profocus/camera_overlay", 1)
        self.detail = self.create_publisher(String, "/profocus/detail", 10)
        self.create_subscription(String, "/profocus/control", self.on_control, 10)
        self.create_subscription(String, "/planning/navigation_status", self.on_receipt, 10)
        self.create_subscription(String, "/planning/candidates", self.on_neighbors, 10)
        self.create_subscription(Odometry, "/LIO/odom_vehicle", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(CompressedImage, camera_topic, self.on_camera, 3)
        self.create_subscription(CameraInfo, "/go2/front_camera/camera_info", self.on_calibration, latched)
        self.create_subscription(PointCloud2, "/LIO/clouds_lidar", self.on_cloud, qos_profile_sensor_data)
        self.create_timer(0.1, self.tick)
        self.publish_status("IDLE", "输入导航任务")

    def publish_status(self, phase, reason):
        self.status.publish(String(data=json.dumps({
            "phase": phase, "reason": reason, "instruction": self.instruction,
            "stop_count": self.stop_count, "approval_required": self.candidate_key is not None,
            "candidate": {"candidate_id": self.candidate_key or "",
                          "control_mode": self.operation.kind if isinstance(self.operation, Action) else ""},
        }, ensure_ascii=False)))

    def log_detail(self, kind, value):
        self.detail.publish(String(data=json.dumps({"type": kind, "text": value}, ensure_ascii=False)))

    def on_control(self, message):
        try:
            data = json.loads(message.data)
            command = data["command"]
            if command in ("start", "restart") and self.mission is None:
                instruction = data["instruction"].strip()
                if instruction:
                    self.instruction = instruction
                    self.stop_count = 0
                    self.log_detail("reset", "")
                    self.mission = run_mission(instruction)
                    self.advance()
            elif command == "stop" and self.mission is not None:
                self.stop("操作员停止任务")
            elif command == "approve" and self.candidate_key and data.get("candidate_id") == self.candidate_key:
                self.candidate_key = None
                self.execute()
        except (ValueError, KeyError, TypeError) as error:
            self.get_logger().warning(f"无效的任务指令：{error}")

    def on_odom(self, msg):
        self.odom = (msg, monotonic())
        linear, angular = msg.twist.twist.linear, msg.twist.twist.angular
        still = sqrt(linear.x**2 + linear.y**2 + linear.z**2) <= 0.06 and abs(angular.z) <= 0.12
        self.still_since = (self.still_since or monotonic()) if still else None

    def on_camera(self, msg):
        self.camera_frames.append((msg, monotonic()))

    def on_cloud(self, msg):
        received = monotonic()
        self.map_clouds.append((msg, received, None))
        while self.map_clouds[0][1] < received - 5.0:
            self.map_clouds.popleft()

    def on_calibration(self, msg):
        self.calibration = msg

    def pose(self):
        pose = self.odom[0].pose.pose
        rotation = quaternion_matrix(pose.orientation)
        return Pose(pose.position.x, pose.position.y, pose.position.z,
                    atan2(rotation[1, 0], rotation[0, 0]))

    def transform(self, header):
        if header.frame_id == self.frame:
            return np.eye(3), np.zeros(3)
        transform = self.tf.lookup_transform(self.frame, header.frame_id, Time.from_msg(header.stamp)).transform
        return quaternion_matrix(transform.rotation), np.array([
            transform.translation.x, transform.translation.y, transform.translation.z])

    def world_cloud(self, cloud):
        rotation, origin = self.transform(cloud.header)
        points = np.asarray(list(read_points(cloud, field_names=("x", "y", "z"), skip_nans=True)),
                            dtype=np.float64).reshape(-1, 3)
        return points @ rotation.T + origin

    def snapshot(self, now):
        if not self.still(now):
            self.observation_wait = "等待新鲜里程计确认停稳"
            return None
        if self.calibration is None:
            self.observation_wait = "缺少前相机标定"
            return None
        cutoff = max(now - 0.75, self.settle_after)
        self.observation_wait = "等待停稳后的前相机画面"
        for camera, received in reversed(self.camera_frames):
            if received <= cutoff:
                continue
            try:
                rotation, origin = self.transform(camera.header)
            except TransformException as error:
                self.observation_wait = f"相机 TF · {error}"
                continue
            break
        else:
            return None
        image = cv2.imdecode(np.frombuffer(camera.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.observation_wait = "前相机 JPEG 解码失败"
            return None
        info = self.calibration
        return Observation(self.pose(), image, rotation.T, camera_intrinsics(info, image),
                           np.asarray(info.d), info.distortion_model == "equidistant", origin)

    def still(self, now):
        return (self.odom is not None and now - self.odom[1] < 0.5
                and self.still_since is not None and now - self.still_since >= 0.4)

    def publish_camera_overlay(self, now):
        for camera, received in reversed(self.camera_frames):
            if received <= self.overlay_received or now - received > .75:
                return
            if self.camera_waypoints and self.calibration is not None:
                try:
                    rotation, origin = self.transform(camera.header)
                except TransformException:
                    if now - received < .5:
                        continue
                    rotation = None
            else:
                rotation = None
            image = cv2.imdecode(np.frombuffer(camera.data, np.uint8), cv2.IMREAD_COLOR)
            self.overlay_received = received
            if image is None:
                return
            if rotation is not None:
                info = self.calibration
                annotate_waypoints(image, self.camera_waypoints, origin, rotation.T,
                                   camera_intrinsics(info, image), np.asarray(info.d),
                                   info.distortion_model == "equidistant")
            height, width = image.shape[:2]
            self.camera_overlay.publish(Image(header=camera.header, height=height, width=width,
                                              encoding="bgr8", step=width * 3, data=image.tobytes()))
            return

    def ask(self, operation):
        return self.model.ask(operation.prompt, operation.context, *operation.images,
                              response_schema=operation.response_schema)

    def ask_batch(self, operation):
        with ThreadPoolExecutor(max_workers=len(operation.requests)) as workers:
            results = list(workers.map(self.ask, operation.requests))
        for request, result in zip(operation.requests, results):
            if not result["objects"]:
                continue
            try:
                if request.observation.depth is None:
                    self.depth.attach(request.observation)
            except (URLError, OSError, ValueError, cv2.error) as error:
                self.get_logger().warning(f"单目深度请求失败：{error}")
                continue
            request.observation.masks = self.segmenter.masks(
                request.observation.image, result["objects"])
        return results

    def on_neighbors(self, message):
        if not isinstance(self.operation, Reachable):
            return
        reply = json.loads(message.data)
        if reply.get("request_id") != self.neighbor_request:
            return
        if not reply["ready"]:
            self.finish("ABORTED", "SCAN 局部地图或里程计未就绪")
            return
        pose = self.pose()
        result = []
        for item in reply["neighbors"]:
            index = item["index"]
            x, y, z = item["x"], item["y"], item["z"]
            yaw = atan2(y - pose.y, x - pose.x)
            if index >= 0:
                candidate = replace(self.operation.poses[index], x=x, y=y, z=z, yaw=yaw)
            else:
                candidate = Pose(x, y, z, yaw)
            result.append((candidate, item["length"]))
        self.advance(result)

    def advance(self, value=None):
        try:
            while True:
                self.operation = self.mission.send(value)
                value = None
                operation = self.operation
                if isinstance(operation, View):
                    self.camera_waypoints = operation.candidates
                    self.publish_map(operation.observation.pose, operation.candidates)
                elif isinstance(operation, Observe):
                    self.camera_waypoints = []
                    self.deadline = monotonic() + 15
                    self.publish_status("OBSERVE", "等待停稳后的相机和标定")
                    return
                elif isinstance(operation, Candidates):
                    clouds = self.recent_world_clouds()
                    points = np.concatenate(clouds) if clouds else np.empty((0, 3))
                    self.publish_status("OBSERVE", "从 RGB 和深度图提出候选点")
                    self.future = self.pool.submit(
                        propose_candidates, operation, points, len(clouds),
                        self.depth, self.ask, self.get_logger().warning,
                    )
                    return
                elif isinstance(operation, Reachable):
                    self.neighbor_request = uuid4().int & ((1 << 64) - 1)
                    self.deadline = monotonic() + 10
                    mode = "frontier" if operation.frontier else "points"
                    coords = " ".join(f"{pose.x} {pose.y}" for pose in operation.poses)
                    self.publish_status("OBSERVE", "SCAN 搜索探索前沿" if operation.frontier else "SCAN 试规划")
                    self.send(f"reachable_neighbors {self.neighbor_request} {mode} {coords}")
                    return
                elif isinstance(operation, (Ask, BatchAsk)):
                    self.publish_status("OBSERVE", operation.detail)
                    handler = self.ask_batch if isinstance(operation, BatchAsk) else self.ask
                    self.future = self.pool.submit(handler, operation)
                    return
                elif isinstance(operation, Action):
                    self.log_detail("delta", operation.detail + "\n")
                    if operation.approval_required:
                        self.candidate_key = uuid4().hex
                        self.publish_status("WAIT_APPROVAL", operation.detail)
                    else:
                        self.execute()
                    return
        except StopIteration as done:
            self.finish(*done.value)
        except (KeyError, ValueError, TypeError, AttributeError) as error:
            self.finish("ABORTED", f"任务数据错误 · {error}")

    def recent_world_clouds(self):
        cutoff = monotonic() - 5.0
        while self.map_clouds and self.map_clouds[0][1] < cutoff:
            self.map_clouds.popleft()
        clouds = []
        for index, (message, received, points) in enumerate(self.map_clouds):
            if points is None:
                try:
                    points = self.world_cloud(message)
                except TransformException:
                    continue
                self.map_clouds[index] = (None, received, points)
            clouds.append(points)
        return clouds

    def publish_map(self, pose, candidates):
        clouds = self.recent_world_clouds()
        if not clouds:
            return
        image = topdown(pose, np.concatenate(clouds), candidates)
        message = Image()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.frame
        message.height, message.width = image.shape[:2]
        message.encoding = "bgr8"
        message.step = message.width * 3
        message.data = image.tobytes()
        self.map.publish(message)

    def on_receipt(self, msg):
        if self.goal_id is None:
            return
        data = json.loads(msg.data)
        if data["goal_id"] == self.goal_id and data["event"] in (
                "goal_reached", "plan_failed", "plan_rejected", "goal_cancelled"):
            self.receipt = data
            self.settle_after = monotonic()

    def execute(self):
        action = self.operation
        if action.kind == "confirm":
            self.advance()
            return
        if action.kind == "turn":
            self.start_sport_turn(action)
            return
        stamp = self.get_clock().now().to_msg()
        self.goal_id = f"{stamp.sec}:{stamp.nanosec}"
        self.deadline = monotonic() + 90
        self.lease_at = monotonic() + 0.5
        goal = PoseStamped()
        goal.header.frame_id, goal.header.stamp = self.frame, stamp
        goal.pose.position.x = action.target.x
        goal.pose.position.y = action.target.y
        goal.pose.position.z = action.target.z
        goal.pose.orientation.w = 1.0
        self.scan_goal.publish(goal)
        phase = "BACKTRACKING" if action.kind == "backtrack" else "MOVING"
        self.publish_status(phase, action.detail)

    def start_sport_turn(self, action):
        delta = action.target.yaw - self.pose().yaw
        angle = degrees(atan2(sin(delta), cos(delta)))
        if abs(angle) < 0.5:
            self.settle_after = monotonic()
            self.advance(self.pose())
            return
        script = Path(__file__).resolve().parents[2] / "tools/run_sport_turn.sh"
        command = [str(script), "--direction", "left" if angle > 0 else "right",
                   "--angle-deg", f"{abs(angle):.3f}", "--watch-stdin"]
        try:
            self.sport_turn = subprocess.Popen(
                command, env={**os.environ, "SCAN_REMOTE_SSH": self.sport_host},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=0)
        except OSError as error:
            self.finish("ABORTED", f"Unitree Sport 启动失败 · {error}")
            return
        self.receipt = None
        self.deadline = monotonic() + 20
        self.publish_status("TURNING", action.detail)

    def tick_sport_turn(self, now):
        turn = self.sport_turn
        if turn.poll() is None:
            if now >= self.deadline:
                if self.stop_reason is None:
                    self.stop("Unitree Sport 转向超时")
                else:
                    turn.kill()
            elif not turn.stdin.closed:
                try:
                    turn.stdin.write(b".")
                except BrokenPipeError:
                    turn.stdin.close()
            return

        if self.receipt is None:
            output = turn.stdout.read().decode(errors="replace").strip()
            turn.stdout.close()
            turn.stdin.close()
            self.receipt = output or f"Unitree Sport exit {turn.returncode}"
            self.get_logger().info(self.receipt)
            self.settle_after = now
            self.deadline = now + 4
        if self.still(now) and now - self.settle_after >= 0.4:
            reason = self.stop_reason
            if turn.returncode and not reason:
                reason = self.receipt.splitlines()[-1]
            self.sport_turn = self.stop_reason = self.receipt = None
            if reason:
                self.finish("ABORTED", reason)
            else:
                self.settle_after = now
                self.advance(self.pose())
        elif now >= self.deadline:
            self.sport_turn = None
            self.finish("ABORTED", self.stop_reason or "转向结束后未收到停稳确认")

    def send(self, command):
        self.scan_command.publish(String(data=command))

    def stop(self, reason):
        if self.sport_turn is not None:
            if self.stop_reason is None:
                self.stop_reason = reason
                self.deadline = monotonic() + 5
                self.sport_turn.stdin.close()
                self.publish_status("STOPPING", reason)
        elif self.goal_id is None:
            self.finish("ABORTED", reason)
        elif self.stop_reason is None:
            self.stop_reason = reason
            self.deadline = monotonic() + 4
            self.lease_at = 0.0
            self.send(f"cancel {self.goal_id}")
            self.publish_status("STOPPING", reason)

    def finish(self, phase, reason):
        self.mission = self.operation = self.goal_id = self.candidate_key = None
        self.camera_waypoints = []
        self.stop_reason = self.receipt = None
        if self.future is not None:
            self.future.cancel()
            self.future = None
        self.publish_status(phase, reason)

    def tick(self):
        now = monotonic()
        if self.camera_overlay.get_subscription_count():
            self.publish_camera_overlay(now)
        if ((self.operation is None or isinstance(self.operation, Observe)) and
                now - self.last_map_at >= 0.5 and self.odom and self.map_clouds):
            self.last_map_at = now
            self.publish_map(self.pose(), [])
        if self.sport_turn is not None:
            self.tick_sport_turn(now)
        elif self.goal_id is not None:
            self.tick_motion(now)
        elif isinstance(self.operation, Observe):
            observation = self.snapshot(now)
            if observation is not None:
                self.advance(observation)
            elif now >= self.deadline:
                self.get_logger().warning(self.observation_wait)
                self.finish("ABORTED", self.observation_wait)
        elif isinstance(self.operation, Reachable) and now >= self.deadline:
            self.finish("ABORTED", "等待 SCAN 邻居查询超时")
        elif self.future is not None and self.future.done():
            future, self.future = self.future, None
            try:
                output = future.result()
            except Exception as error:
                self.finish("ABORTED", f"模型请求失败 · {error}")
                return
            if isinstance(self.operation, Candidates):
                coords = [{"x": round(p.x, 2), "y": round(p.y, 2)} for p in output]
                self.log_detail("delta", "RGB＋深度候选点 " + json.dumps(coords) + "\n")
            else:
                self.log_detail("delta", json.dumps(output, ensure_ascii=False) + "\n")
            self.advance(output)

    def tick_motion(self, now):
        if self.receipt is not None and self.still(now) and now - self.settle_after >= 0.4:
            event, detail = self.receipt["event"], self.receipt.get("detail", "")
            self.goal_id = self.receipt = None
            if self.stop_reason:
                self.finish("ABORTED", self.stop_reason or detail or event)
            elif event != "goal_reached":
                self.log_detail("delta", f"SCAN 未到达路点 · {detail or event}\n")
                self.settle_after = now
                self.advance(None)
            else:
                self.stop_count += 1
                self.settle_after = now
                self.advance(self.pose())
        elif now >= self.deadline and self.stop_reason is not None:
            if self.still(now):
                self.finish("ABORTED", self.stop_reason)
        elif now >= self.deadline:
            self.stop("等待 SCAN 回执或停稳超时")
        elif now >= self.lease_at and self.receipt is None:
            self.send(f"{'cancel' if self.stop_reason else 'lease'} {self.goal_id}")
            self.lease_at = now + 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1/chat/completions")
    parser.add_argument("--model", default="unsloth/Qwen3.5-27B-GGUF")
    parser.add_argument("--frame", default="world")
    parser.add_argument("--camera-topic", default="/go2/front_camera/image_raw/compressed")
    parser.add_argument("--depth-url", default="http://192.168.76.1:8768/depth")
    parser.add_argument("--sam2-model-dir", required=True)
    parser.add_argument("--sport-host", default=os.environ.get("GO2_HOST", "unitree@192.168.76.1"))
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    model = Model(args.url, args.model, os.environ.get("VLM_API_KEY", "local-llama-cpp"), 90)
    segmenter = Sam2(args.sam2_model_dir)
    node = ProFocus(model, args.frame, args.camera_topic, MonoDepth(args.depth_url), segmenter,
                    args.sport_host)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.sport_turn is not None:
            node.sport_turn.stdin.close()
        if rclpy.ok() and node.goal_id is not None:
            node.send(f"cancel {node.goal_id}")
        node.pool.shutdown(wait=False)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
