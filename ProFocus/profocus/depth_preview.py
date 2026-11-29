"""Publish a colorized front-camera depth preview for RViz."""

import argparse
from urllib.error import URLError

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

from .depth import MonoDepth, camera_intrinsics, colorize_depth


class DepthPreview(Node):
    def __init__(self, camera_topic, depth_url):
        super().__init__("profocus_depth_preview")
        self.depth = MonoDepth(depth_url)
        self.camera = self.calibration = None
        self.publisher = self.create_publisher(Image, "/profocus/depth_preview", 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(CameraInfo, "/go2/front_camera/camera_info",
                                 self.on_calibration, latched)
        self.create_subscription(CompressedImage, camera_topic, self.on_camera, 1)
        self.create_timer(.5, self.publish_depth)

    def on_calibration(self, info):
        self.calibration = info

    def on_camera(self, camera):
        self.camera = camera

    def publish_depth(self):
        if self.camera is None or self.calibration is None:
            return
        camera, self.camera = self.camera, None
        info = self.calibration
        image = cv2.imdecode(np.frombuffer(camera.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return
        try:
            depth, _ = self.depth.infer(image, camera_intrinsics(info, image),
                                        np.asarray(info.d), info.distortion_model == "equidistant")
        except (URLError, OSError, ValueError, cv2.error) as error:
            self.get_logger().warning(f"单目深度预览：{error}", throttle_duration_sec=5.0)
            return
        preview = colorize_depth(depth)
        h, w = image.shape[:2]
        preview = cv2.resize(preview, (depth.shape[1], round(depth.shape[1] * h/w)))
        height, width = preview.shape[:2]
        self.publisher.publish(Image(header=camera.header, height=height, width=width,
                                     encoding="bgr8", step=width*3, data=preview.tobytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-topic", required=True)
    parser.add_argument("--depth-url", required=True)
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = DepthPreview(args.camera_topic, args.depth_url)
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
