#!/usr/bin/env python3
"""Pull the Go2 front-camera JPEG stream and publish a compressed ROS image."""

import argparse
import http.client
import os
import time
from urllib.parse import urlsplit

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage


class FrontCameraRelay(Node):
    def __init__(self, url, topic, frame_id, fps):
        super().__init__("go2_front_camera_relay")
        self.url = url
        self.fps = fps
        self.frame_id = frame_id
        self.last_sequence = None
        self.last_warning = 0.0
        parsed = urlsplit(url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError("camera URL must be an http URL")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.path = parsed.path or "/"
        if parsed.query:
            self.path += "?" + parsed.query
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.publisher = self.create_publisher(CompressedImage, topic, qos)
        self.timer = self.create_timer(1.0 / self.fps, self.poll)
        self.get_logger().info(
            "direct camera %s -> %s at up to %.1f Hz"
            % (self.url, topic, self.fps)
        )

    def poll(self):
        connection = None
        try:
            connection = http.client.HTTPConnection(
                self.host, self.port, timeout=1.0
            )
            connection.request(
                "GET", self.path, headers={"Accept": "image/jpeg"}
            )
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError("camera returned HTTP %d" % response.status)
            sequence = response.getheader("X-Frame-Sequence")
            length = int(response.getheader("Content-Length", "0"))
            if length <= 0 or length > 4 * 1024 * 1024:
                raise RuntimeError("camera returned an invalid JPEG length")
            data = response.read(length)
            if len(data) != length:
                raise RuntimeError("camera returned a truncated JPEG")
            if sequence is not None and sequence == self.last_sequence:
                return
            message = CompressedImage()
            message.header.stamp = self.get_clock().now().to_msg()
            message.header.frame_id = self.frame_id
            message.format = "jpeg"
            message.data = data
            self.publisher.publish(message)
            self.last_sequence = sequence
        except Exception as exc:
            now = time.monotonic()
            if now - self.last_warning >= 10.0:
                self.get_logger().warning("front camera unavailable: %s" % (exc,))
                self.last_warning = now
        finally:
            if connection is not None:
                connection.close()

    def stop(self):
        if self.timer is not None:
            self.destroy_timer(self.timer)
            self.timer = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url",
        default=os.environ.get("SCAN_CAMERA_URL")
        or "http://%s:8765/frame.jpg"
        % os.environ.get("GO2_WIFI_HOST", "192.168.76.1"),
    )
    parser.add_argument(
        "--topic", default="/go2/front_camera/image_raw/compressed"
    )
    parser.add_argument("--frame-id", default="go2_front_camera_optical_frame")
    parser.add_argument("--fps", type=float, default=5.0)
    args = parser.parse_args()
    if args.fps <= 0.0:
        parser.error("--fps must be positive")
    rclpy.init()
    node = FrontCameraRelay(args.url, args.topic, args.frame_id, args.fps)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
