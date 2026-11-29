"""Propose ground waypoints from each RGB and depth panorama view."""

from concurrent.futures import ThreadPoolExecutor
from math import atan2

import cv2
import numpy as np

from .depth import colorize_depth, rectified_camera
from .protocol import Ask
from .search import Pose


def propose_candidates(operation, points, history_frames, depth_model, ask, warn):
    from vlm_ground_projection import NoGroundTarget, ground_intersection, ground_plane, lidar_target_for_ray

    requests = []
    for frame in operation.frames:
        rgb, intrinsics = rectified_camera(frame.image, frame.intrinsics,
                                           frame.distortion, frame.fisheye)
        frame.depth = depth_model.infer_rectified(rgb)
        frame.depth_intrinsics = intrinsics
        height, width = rgb.shape[:2]
        size = (640, round(640 * height / width))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        depth = cv2.resize(colorize_depth(frame.depth), size)
        requests.append(Ask(
            "提出探索候选点",
            'The first image is RGB. The second is the same view in depth colors. '
            'Bright yellow is near, dark purple is far. Choose one visible floor point '
            'in an open passage that would give a useful next view for the task. '
            'Check the RGB for mirror boundaries and reflections, including mirrored furniture, '
            'doors and apparent floor continuing inside a mirror. Treat a mirror as a solid '
            'surface and choose a point along a real opening outside the reflection. '
            'Monocular depth can also depict reflected space. '
            'Prefer a nearby observation point about 1–2 meters away along that passage. '
            'Return {"point":[x,y]} in a 0–1000 image grid measured from the top left '
            'of either image, or {"point":null} if this view contains no suitable floor point.',
            {"task": operation.task}, (rgb, depth),
            response_schema={
                "type": "object",
                "properties": {"point": {"anyOf": [
                    {"type": "array", "minItems": 2, "maxItems": 2,
                     "items": {"type": "integer", "minimum": 0, "maximum": 1000}},
                    {"type": "null"},
                ]}},
                "required": ["point"],
                "additionalProperties": False,
            }))
    with ThreadPoolExecutor(max_workers=len(requests)) as workers:
        selected = list(workers.map(ask, requests))
    if not any(result["point"] is not None for result in selected) or len(points) < 50:
        return []
    pose = operation.frames[0].pose
    local = points[np.hypot(points[:, 0] - pose.x, points[:, 1] - pose.y) <= 9.5]
    try:
        normal, offset, _ = ground_plane({
            "points_world": local, "robot_origin": (pose.x, pose.y, pose.z),
            "history_frames": history_frames, "history_span_s": 5.0,
            "cloud_history_exact_tf": True,
        })
    except RuntimeError as error:
        warn(str(error))
        return []
    proposals = []
    for frame, result in zip(operation.frames, selected):
        if result["point"] is None:
            continue
        height, width = frame.image.shape[:2]
        u, v = np.asarray(result["point"]) * [width - 1, height - 1] / 1000
        optical_ray = np.linalg.solve(frame.depth_intrinsics, [u, v, 1.0])
        ray = frame.world_to_camera.T @ optical_ray
        ray /= np.linalg.norm(ray)
        try:
            intersection = ground_intersection(frame.camera_origin, ray, normal, offset)
        except NoGroundTarget:
            continue
        pixel, _ = cv2.fisheye.projectPoints(
            optical_ray.reshape(1, 1, 3), np.zeros(3), np.zeros(3),
            frame.intrinsics, frame.distortion)
        target, _ = lidar_target_for_ray(
            frame.camera_origin, ray, normal, offset, intersection, local,
            (local - frame.camera_origin) @ frame.world_to_camera.T,
            frame.intrinsics, frame.distortion, pixel.reshape(2))
        x, y, ground_z = map(float, target)
        candidate = Pose(x, y, pose.z, atan2(y - pose.y, x - pose.x), ground_z)
        if pose.distance(candidate) <= 4.5:
            proposals.append(candidate)
    return proposals
