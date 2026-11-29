#!/usr/bin/env python3
"""ROS adapter for the long-horizon Go2 exploration state machine."""

import argparse
import json
import math

import rclpy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from mission_state import MissionMachine, Phase, PoseSample


class MissionManager(Node):
    def __init__(self, args):
        super().__init__("mission_manager")
        self.args = args
        self.machine = MissionMachine()
        self.latest_odom = None
        self.latest_odom_at = None

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.control_sub = self.create_subscription(
            String, args.control_topic, self.control_callback, 10
        )
        self.vlm_status_sub = self.create_subscription(
            String,
            args.vlm_status_topic,
            self.vlm_status_callback,
            latched_qos,
        )
        self.scan_status_sub = self.create_subscription(
            String,
            args.scan_status_topic,
            self.scan_status_callback,
            latched_qos,
        )
        self.mission_approval_sub = self.create_subscription(
            String,
            args.mission_approval_topic,
            self.mission_approval_callback,
            10,
        )
        self.odom_sub = self.create_subscription(
            Odometry,
            args.odom_topic,
            self.odom_callback,
            qos_profile_sensor_data,
        )

        self.status_pub = self.create_publisher(
            String, args.status_topic, latched_qos
        )
        self.context_pub = self.create_publisher(
            String, args.context_topic, latched_qos
        )
        self.vlm_command_pub = self.create_publisher(
            String, args.vlm_approval_topic, 10
        )
        self.scan_goal_pub = self.create_publisher(
            PoseStamped, args.scan_goal_topic, 10
        )
        self.navigation_command_pub = self.create_publisher(
            String, "/planning/navigation_command", 10
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, args.marker_topic, latched_qos
        )
        self.publish_status()
        self.create_timer(0.4, self.watch_scan)
        self.get_logger().info(
            "Mission Manager idle; publish a start command on %s"
            % args.control_topic
        )

    def control_callback(self, message):
        text = message.data.strip()
        if not text:
            return
        try:
            payload = json.loads(text)
            if isinstance(payload, str):
                payload = {"command": "start", "instruction": payload}
        except json.JSONDecodeError:
            payload = {"command": "start", "instruction": text}
        if not isinstance(payload, dict):
            self.publish_error("任务命令需要 JSON 对象或任务指令")
            return
        command = str(payload.get("command", "start")).strip().lower()
        if command in ("start", "restart"):
            pose = self.current_pose()
            if pose is None:
                self.publish_error("尚未收到 /LIO/odom_vehicle")
                return
            self.dispatch(
                self.machine.start(
                    payload.get("instruction", ""), pose, self.now()
                )
            )
        elif command in ("stop", "abort"):
            self.dispatch(
                self.machine.stop(
                    str(payload.get("reason", "操作员停止任务")), now=self.now()
                )
            )
        else:
            self.publish_error("未知任务命令: %s" % command)

    def vlm_status_callback(self, message):
        payload = self._parse_json(message.data)
        if payload is None:
            return
        self.dispatch(self.machine.handle_vlm_status(payload, self.now()))

    def scan_status_callback(self, message):
        payload = self._parse_json(message.data)
        if payload is None:
            return
        self.dispatch(self.machine.handle_scan_status(payload, self.now()))

    def mission_approval_callback(self, message):
        self.dispatch(
            self.machine.handle_mission_approval(
                message.data.strip().lower(), self.now()
            )
        )

    def odom_callback(self, message):
        self.latest_odom = message
        self.latest_odom_at = self.now()
        pose = self.odom_to_pose(message)
        self.dispatch(self.machine.update_pose(pose, self.now()))

    def dispatch(self, actions):
        context_needed = False
        request = ""
        for action in actions:
            if action.kind == "status":
                self.status_pub.publish(
                    String(data=json.dumps(action.data, ensure_ascii=False))
                )
            elif action.kind == "context":
                context_needed = True
            elif action.kind == "vlm":
                command = action.data["command"]
                if command == "hold":
                    self.vlm_command_pub.publish(String(data=command))
                else:
                    request = command
            elif action.kind == "scan_goal":
                self.publish_scan_goal(action.data)
            elif action.kind == "cancel_scan":
                self.send_scan_command("cancel")
        if context_needed or request:
            context = self.machine.context_payload()
            if request:
                context["request"] = request
            self.context_pub.publish(String(data=json.dumps(context, ensure_ascii=False)))
        if actions:
            self.publish_markers()

    def watch_scan(self):
        now = self.now()
        self.dispatch(self.machine.tick(now))
        if not self.machine.goal_id or self.machine.pending_stop is not None:
            return
        if self.machine.phase == Phase.STOPPING:
            self.send_scan_command("cancel")
        elif self.latest_odom_at is not None and now - self.latest_odom_at < 1.0:
            self.send_scan_command("lease")

    def send_scan_command(self, command):
        self.navigation_command_pub.publish(String(data=f"{command} {self.machine.goal_id}"))

    def publish_status(self):
        self.status_pub.publish(
            String(data=json.dumps(self.machine.status_payload(), ensure_ascii=False))
        )

    def publish_error(self, text):
        self.status_pub.publish(
            String(
                data=json.dumps(
                    dict(self.machine.status_payload(), ok=False, error=text),
                    ensure_ascii=False,
                )
            )
        )

    def publish_scan_goal(self, data):
        goal = PoseStamped()
        goal.header.frame_id = self.args.frame_id
        goal.header.stamp = self.get_clock().now().to_msg()
        stamp = goal.header.stamp
        self.machine.goal_id = "%d:%d" % (stamp.sec, stamp.nanosec)
        goal.pose.position.x = float(data["x"])
        goal.pose.position.y = float(data["y"])
        goal.pose.position.z = float(data["z"])
        goal.pose.orientation.w = 1.0
        self.scan_goal_pub.publish(goal)

    def publish_markers(self):
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        clear.header.frame_id = self.args.frame_id
        clear.header.stamp = self.get_clock().now().to_msg()
        markers.markers.append(clear)
        stops = list(self.machine.stops)
        if stops:
            route = Marker()
            route.header.frame_id = self.args.frame_id
            route.header.stamp = self.get_clock().now().to_msg()
            route.ns = "mission_stop_route"
            route.id = 1
            route.type = Marker.LINE_STRIP
            route.action = Marker.ADD
            route.pose.orientation.w = 1.0
            route.scale.x = 0.045
            route.color.r = 0.20
            route.color.g = 0.72
            route.color.b = 1.0
            route.color.a = 0.92
            route.points = [
                Point(x=record.x, y=record.y, z=record.z + 0.035)
                for record in stops
            ]
            markers.markers.append(route)
            for index, record in enumerate(stops):
                point = Marker()
                point.header = route.header
                point.ns = "mission_stops"
                point.id = index
                point.type = Marker.SPHERE
                point.action = Marker.ADD
                point.pose.position.x = record.x
                point.pose.position.y = record.y
                point.pose.position.z = record.z + 0.035
                point.pose.orientation.w = 1.0
                point.scale.x = point.scale.y = point.scale.z = 0.10
                point.color.r = 0.20
                point.color.g = 0.72
                point.color.b = 1.0
                point.color.a = 0.95
                markers.markers.append(point)
        for index, junction in enumerate(self.machine.junctions):
            if not (0 <= junction.stop_index < len(stops)):
                continue
            record = stops[junction.stop_index]
            marker = Marker()
            marker.header.frame_id = self.args.frame_id
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "mission_junctions"
            marker.id = 100 + index
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            marker.pose.position.x = record.x
            marker.pose.position.y = record.y
            marker.pose.position.z = record.z + 0.02
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = 0.34
            marker.scale.z = 0.025
            marker.color.r = 1.0
            marker.color.g = 0.58 if junction.exhausted else 0.18
            marker.color.b = 0.05
            marker.color.a = 0.88
            markers.markers.append(marker)
            for branch in junction.branches:
                if branch.outcome != "dead_end":
                    continue
                arrow = Marker()
                arrow.header = marker.header
                arrow.ns = "mission_dead_branches"
                arrow.id = len(markers.markers)
                arrow.type = Marker.ARROW
                arrow.action = Marker.ADD
                arrow.pose.orientation.w = 1.0
                arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.04, 0.09, 0.12
                arrow.color.r, arrow.color.g, arrow.color.a = 1.0, 0.25, 0.95
                bearing = math.radians(branch.world_bearing_deg)
                arrow.points = [
                    Point(x=record.x, y=record.y, z=record.z + 0.06),
                    Point(x=record.x + 0.55 * math.cos(bearing),
                          y=record.y + 0.55 * math.sin(bearing), z=record.z + 0.06),
                ]
                markers.markers.append(arrow)
        candidate = self.machine.status_payload().get("candidate")
        if candidate and candidate["control_mode"] == "backtrack_goal":
            target = Marker()
            target.header = clear.header
            target.ns = "mission_backtrack_goal"
            target.type = Marker.SPHERE
            target.action = Marker.ADD
            target.pose.orientation.w = 1.0
            target.pose.position = Point(
                x=candidate["target_xyz"][0], y=candidate["target_xyz"][1],
                z=candidate["target_xyz"][2] + 0.10,
            )
            target.scale.x = target.scale.y = target.scale.z = 0.22
            target.color.r, target.color.g, target.color.a = 1.0, 0.6, 0.9
            markers.markers.append(target)
        self.marker_pub.publish(markers)

    def current_pose(self):
        if self.latest_odom_at is None or self.now() - self.latest_odom_at > 1.0:
            return None
        return self.odom_to_pose(self.latest_odom)

    @staticmethod
    def odom_to_pose(message):
        q = message.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        twist = message.twist.twist.linear
        return PoseSample(
            x=float(message.pose.pose.position.x),
            y=float(message.pose.pose.position.y),
            z=float(message.pose.pose.position.z),
            yaw_rad=float(yaw),
            speed_mps=float(math.hypot(twist.x, twist.y)),
        )

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def _parse_json(text):
        try:
            payload = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-topic", default="/mission/control")
    parser.add_argument("--status-topic", default="/mission/status")
    parser.add_argument("--context-topic", default="/mission/context")
    parser.add_argument("--marker-topic", default="/mission/visualization")
    parser.add_argument("--odom-topic", default="/LIO/odom_vehicle")
    parser.add_argument(
        "--vlm-status-topic", default="/vlm_pixel_shadow/status"
    )
    parser.add_argument(
        "--scan-status-topic", default="/planning/navigation_status"
    )
    parser.add_argument(
        "--vlm-approval-topic", default="/go2/vlm_approval"
    )
    parser.add_argument(
        "--mission-approval-topic", default="/go2/mission_approval"
    )
    parser.add_argument(
        "--scan-goal-topic", default="/planning/mission_goal"
    )
    parser.add_argument("--frame-id", default="world")
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = MissionManager(args)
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
