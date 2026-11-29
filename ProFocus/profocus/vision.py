"""Robot-centric geometry and image evidence."""

from dataclasses import dataclass
from math import atan2, cos, degrees, sin

import cv2
import numpy as np

def quaternion_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def heading_up_xy(xy, pose):
    """Convert world XY to metres right of and ahead of the robot."""
    offset = np.asarray(xy) - [pose.x, pose.y]
    c, s = cos(pose.yaw), sin(pose.yaw)
    return offset @ np.array([[s, c], [-c, s]])


def heading_up_pixels(xy, pose, size=640, width_m=10.0):
    return (size - 1) * (0.5 + heading_up_xy(xy, pose) * [1, -1] / width_m)


def topdown(pose, points, candidates):
    from debug.tools.capture_mid360_topdown import (
        OBSTACLE_MIN_HEIGHT_M, estimate_ground_z, green_points_raster,
    )

    range_m, projection_resolution = 5., .01
    xy = heading_up_xy(points[:, :2], pose)
    in_range = ((xy >= -range_m) & (xy < range_m)).all(axis=1)
    local = np.column_stack((xy[in_range], points[in_range, 2] - pose.z))
    if len(local):
        height = local[:, 2] - estimate_ground_z(local)
        keep = (height >= -.08) & (height <= 1.20)
        local = local[keep]
        height = height[keep]
    else:
        height = local[:, 2]
    raster = green_points_raster(local[:, 0], local[:, 1], height < OBSTACLE_MIN_HEIGHT_M,
                                 range_m, projection_resolution)
    image = cv2.cvtColor(np.flipud(raster), cv2.COLOR_RGB2BGR)
    size = image.shape[0]
    center = (size // 2, size // 2)
    cv2.arrowedLine(image, center, (center[0], center[1] - 60), (0, 145, 255), 4, cv2.LINE_AA)
    for node in candidates:
        x, y = heading_up_pixels([node.pose.x, node.pose.y], pose, size).astype(int)
        cv2.circle(image, (x, y), 17, (218, 211, 50), 3, cv2.LINE_AA)
        cv2.putText(image, node.id, (x + 20, y + 7), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (218, 211, 50), 3, cv2.LINE_AA)
    return image


def signed_degrees(angle):
    return round(degrees(atan2(sin(angle), cos(angle))), 1)


def normalized_box(values):
    x0, y0, x1, y1 = (float(value) / 1000 for value in values)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"无效的相机框 {values}")
    return x0, y0, x1, y1


@dataclass
class Observation:
    pose: object
    image: np.ndarray
    world_to_camera: np.ndarray
    intrinsics: np.ndarray
    distortion: np.ndarray
    fisheye: bool
    camera_origin: np.ndarray
    depth: np.ndarray = None
    depth_intrinsics: np.ndarray = None
    masks: np.ndarray = None

    def candidate_context(self, node):
        heading = atan2(node.pose.y - self.pose.y, node.pose.x - self.pose.x)
        return {"id": node.id, "bearing_deg": signed_degrees(heading - self.pose.yaw),
                "distance_m": round(self.pose.distance(node.pose), 2)}

    def box_bearing(self, box, stop_yaw):
        x0, y0, x1, y1 = box
        h, w = self.image.shape[:2]
        center = np.array([[[(x0 + x1) * w / 2, (y0 + y1) * h / 2]]])
        undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
        ray = undistort(center, self.intrinsics, self.distortion)[0, 0]
        world = self.world_to_camera.T @ [*ray, 1.0]
        return signed_degrees(atan2(world[1], world[0]) - stop_yaw)

    def semantic_map(self, detections, stop_yaw):
        records = []
        undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
        for index, item in enumerate(detections):
            box = normalized_box(item["box"])
            mask = self.masks[index] if self.masks is not None else None
            records.append(dict(label=item["label"], box=item["box"],
                                bearing_deg=self.box_bearing(box, stop_yaw),
                                depth_hint=self.depth_hint(mask, undistort)))
        return records

    def depth_hint(self, mask, undistort):
        if self.depth is None or mask is None:
            return None
        y, x = np.nonzero(mask)
        h, w = self.image.shape[:2]
        if not len(x):
            return None
        pixels = np.column_stack(((x + .5) * w / mask.shape[1],
                                  (y + .5) * h / mask.shape[0])).reshape(-1, 1, 2)
        rectified = undistort(pixels, self.intrinsics, self.distortion,
                              P=self.depth_intrinsics)[:, 0]
        dh, dw = self.depth.shape
        u, v = np.rint((rectified + .5) * [dw/w, dh/h] - .5).astype(int).T
        inside = (u >= 0) & (u < dw) & (v >= 0) & (v < dh)
        values = self.depth[v[inside], u[inside]]
        values = values[np.isfinite(values) & (values > 0)]
        return round(float(np.median(values)), 2) if len(values) else None

    def crop(self, bounds):
        x0, y0, x1, y1 = bounds
        h, w = self.image.shape[:2]
        return self.image[int(y0*h):max(int(y0*h) + 1, int(y1*h)),
                          int(x0*w):max(int(x0*w) + 1, int(x1*w))]


def annotate_waypoints(image, candidates, camera_origin, world_to_camera, intrinsics, distortion, fisheye):
    height, width = image.shape[:2]
    project = cv2.fisheye.projectPoints if fisheye else cv2.projectPoints
    zero = np.zeros(3)
    for waypoint in candidates:
        pose = waypoint.pose
        if pose.ground_z is None:
            continue
        point = world_to_camera @ (np.array([pose.x, pose.y, pose.ground_z]) - camera_origin)
        if point[2] <= 0:
            continue
        pixels, _ = project(point.reshape(1, 1, 3), zero, zero, intrinsics, distortion)
        u, v = np.rint(pixels[0, 0]).astype(int)
        if 0 <= u < width and 0 <= v < height:
            cv2.circle(image, (u, v), 15, (15, 15, 15), 5, cv2.LINE_AA)
            cv2.circle(image, (u, v), 15, (0, 165, 255), 3, cv2.LINE_AA)
            cv2.circle(image, (u, v), 4, (0, 80, 255), -1, cv2.LINE_AA)
            label = (max(0, min(u + 19, width - 55)), max(20, v - 12))
            cv2.putText(image, waypoint.id, label, cv2.FONT_HERSHEY_SIMPLEX,
                        .7, (15, 15, 15), 4, cv2.LINE_AA)
            cv2.putText(image, waypoint.id, label, cv2.FONT_HERSHEY_SIMPLEX,
                        .7, (0, 165, 255), 2, cv2.LINE_AA)
