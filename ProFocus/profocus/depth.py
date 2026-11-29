"""Request depth on the exact front-camera frame used for semantic detection."""

from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np


def camera_intrinsics(info, image):
    height, width = image.shape[:2]
    intrinsics = np.asarray(info.k).reshape(3, 3).copy()
    intrinsics[0] *= width / info.width
    intrinsics[1] *= height / info.height
    return intrinsics


def rectified_camera(image, intrinsics, distortion, fisheye):
    if fisheye:
        h, w = image.shape[:2]
        matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            intrinsics, distortion, (w, h), np.eye(3), balance=.25)
        return cv2.fisheye.undistortImage(image, intrinsics, distortion, Knew=matrix), matrix
    return cv2.undistort(image, intrinsics, distortion), intrinsics


def colorize_depth(depth):
    # Keep the mapping fixed across frames. Near surfaces are brighter.
    fraction = np.clip((depth - .2) / (5.5 - .2), 0, 1)
    palette = np.rint(252 - 204 * fraction).astype(np.uint8)
    return cv2.applyColorMap(palette, cv2.COLORMAP_INFERNO)


class MonoDepth:
    def __init__(self, url):
        self.url = url
        self.http = build_opener(ProxyHandler({}))

    def attach(self, observation):
        observation.depth, observation.depth_intrinsics = self.infer(
            observation.image, observation.intrinsics,
            observation.distortion, observation.fisheye)

    def infer(self, image, intrinsics, distortion, fisheye):
        image, rectified = rectified_camera(image, intrinsics, distortion, fisheye)
        return self.infer_rectified(image), rectified

    def infer_rectified(self, image):
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("Depth input JPEG encoding failed")
        request = Request(self.url, encoded.tobytes(), {"Content-Type": "image/jpeg"})
        with self.http.open(request, timeout=5) as response:
            payload = np.frombuffer(response.read(), dtype=np.uint8)
        depth = cv2.imdecode(payload, cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError("Expected a 16-bit depth PNG")
        return depth.astype(np.float32) / 1000
