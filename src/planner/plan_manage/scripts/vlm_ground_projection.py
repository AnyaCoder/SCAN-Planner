"""Shared VLM Shadow ground projection and LiDAR ray refinement."""

import cv2
import numpy as np


class NoGroundTarget(RuntimeError):
    """The selected ray has no usable floor intersection."""


def ground_intersection(camera_origin, ray_world, ground_normal, ground_offset, min_range=0.5):
    denominator = float(np.dot(ground_normal, ray_world))
    if denominator >= -1e-5:
        raise NoGroundTarget("selected camera ray does not hit the ground")
    ray_length = -(
        float(np.dot(ground_normal, camera_origin)) + ground_offset
    ) / denominator
    if ray_length < min_range:
        raise NoGroundTarget(
            "selected camera ground point is too close: %.3f m"
            % ray_length
        )
    ground_intersection = camera_origin + ray_length * ray_world
    return ground_intersection


def ground_plane(cloud_snapshot, ground_z=None):
    if ground_z is not None:
        return (
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            -float(ground_z),
            {
                "source": "argument",
                "z": round(float(ground_z), 4),
                "normal": [0.0, 0.0, 1.0],
            },
        )
    if cloud_snapshot is None:
        raise RuntimeError("no LiDAR snapshot available for ground estimation")
    points_world = np.asarray(
        cloud_snapshot["points_world"], dtype=np.float64
    )
    origin = np.asarray(
        cloud_snapshot["robot_origin"], dtype=np.float64
    )
    if points_world.ndim != 2 or points_world.shape[0] < 50:
        raise RuntimeError("LiDAR history is too sparse for ground estimation")
    radius = np.hypot(
        points_world[:, 0] - origin[0],
        points_world[:, 1] - origin[1],
    )
    ground_candidates = points_world[
        (radius > 0.45)
        & (radius < 6.0)
        & (points_world[:, 2] < origin[2] - 0.15)
    ]
    if len(ground_candidates) < 30:
        raise RuntimeError("not enough nearby points to estimate the ground")

    z_values = ground_candidates[:, 2]
    lower = min(float(np.percentile(z_values, 1)) - 0.04, origin[2] - 1.2)
    upper = float(origin[2] - 0.15)
    bins = np.arange(lower, upper + 0.0201, 0.02)
    counts, edges = np.histogram(z_values, bins=bins)
    if len(counts) < 9:
        raise RuntimeError("LiDAR ground histogram is too short")
    smoothed = np.convolve(counts, np.ones(5, dtype=np.int64), mode="same")
    minimum = max(25, int(0.40 * float(np.max(smoothed))))
    peak_indices = [
        index
        for index in range(2, len(smoothed) - 2)
        if smoothed[index] >= minimum
        and smoothed[index] >= smoothed[index - 2]
        and smoothed[index] >= smoothed[index + 2]
    ]
    if not peak_indices:
        raise RuntimeError("LiDAR ground histogram has no stable peak")
    groups = [[peak_indices[0]]]
    for index in peak_indices[1:]:
        if float(edges[index] - edges[groups[-1][-1]]) <= 0.10:
            groups[-1].append(index)
        else:
            groups.append([index])
    floor_group = min(
        groups, key=lambda group: float(np.mean([edges[index] for index in group]))
    )
    group_peak = max(floor_group, key=lambda index: int(smoothed[index]))
    run_low = float(edges[group_peak]) - 0.045
    run_high = float(edges[group_peak]) + 0.045
    inliers = ground_candidates[
        (ground_candidates[:, 2] >= run_low)
        & (ground_candidates[:, 2] <= run_high)
    ]
    required_inliers = max(12, int(0.015 * len(points_world)))
    if len(inliers) < required_inliers:
        run_low = float(edges[group_peak]) - 0.08
        run_high = float(edges[group_peak]) + 0.08
        inliers = ground_candidates[
            (ground_candidates[:, 2] >= run_low)
            & (ground_candidates[:, 2] <= run_high)
        ]
    if len(inliers) < required_inliers:
        raise RuntimeError("LiDAR ground fit has too few inliers")

    design = np.column_stack(
        (inliers[:, 0], inliers[:, 1], np.ones(len(inliers)))
    )
    slope_x, slope_y, intercept = np.linalg.lstsq(
        design, inliers[:, 2], rcond=None
    )[0]
    normal_raw = np.array(
        [-slope_x, -slope_y, 1.0], dtype=np.float64
    )
    normal_norm = float(np.linalg.norm(normal_raw))
    normal = normal_raw / normal_norm
    offset = -float(intercept) / normal_norm
    ground_z = float(
        np.median(
            slope_x * inliers[:, 0]
            + slope_y * inliers[:, 1]
            + intercept
        )
    )
    if abs(float(normal[2])) < 0.98:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ground_z = float(np.median(inliers[:, 2]))
        offset = -ground_z
    return (
        normal,
        offset,
        {
            "source": "lidar",
            "z": round(ground_z, 4),
            "normal": [round(float(value), 5) for value in normal],
            "inliers": int(len(inliers)),
            "cloud_points": int(len(points_world)),
            "history_frames": cloud_snapshot["history_frames"],
            "history_span_s": cloud_snapshot["history_span_s"],
            "cloud_history_exact_tf": cloud_snapshot.get(
                "cloud_history_exact_tf", False
            ),
        },
    )


def estimate_lidar_ray_depth(
    points_world,
    pixel_errors,
    origin,
    ray_world,
    max_pixel_error=12.0,
    max_points=24,
):
    """Estimate camera-ray depth from nearby registered floor points."""
    points_world = np.asarray(points_world, dtype=np.float64)
    pixel_errors = np.asarray(pixel_errors, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    ray_world = np.asarray(ray_world, dtype=np.float64)
    valid = (
        np.isfinite(pixel_errors)
        & (pixel_errors <= float(max_pixel_error))
    )
    indices = np.flatnonzero(valid)
    debug = {
        "support_points": int(indices.size),
        "support_pixel_error_px": (
            None
            if indices.size == 0
            else round(float(np.min(pixel_errors[indices])), 3)
        ),
        "support_depth_spread_m": None,
    }
    if indices.size < 3:
        return None, debug

    closest = indices[
        np.argsort(pixel_errors[indices], kind="stable")[: int(max_points)]
    ]
    depths = (points_world[closest] - origin) @ ray_world
    depths = depths[np.isfinite(depths) & (depths > 0.2)]
    if depths.size < 3:
        return None, debug
    depth = float(np.median(depths))
    mad = float(np.median(np.abs(depths - depth)))
    debug["support_depth_spread_m"] = round(1.4826 * mad, 3)
    return depth, debug


def lidar_target_for_ray(
    origin, ray_world, ground_normal, ground_offset, ground_intersection,
    points_world, points_camera, camera_matrix, distortion, selected_pixel,
):
    floor_error = np.abs(points_world @ ground_normal + ground_offset)
    floor_indices = np.flatnonzero(floor_error <= 0.15)
    pixel_error = np.full(len(points_world), np.inf, dtype=np.float64)
    forward = points_camera[:, 2] > 0.05
    if np.any(forward):
        projected, _ = cv2.fisheye.projectPoints(
            points_camera[forward].reshape(-1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            camera_matrix,
            distortion,
        )
        projected = projected.reshape(-1, 2)
        finite = np.all(np.isfinite(projected), axis=1)
        finite_indices = np.flatnonzero(forward)[finite]
        pixel_error[finite_indices] = np.linalg.norm(
            projected[finite] - selected_pixel[np.newaxis, :],
            axis=1,
        )

    support_distance = None
    matched_floor_indices = floor_indices[
        pixel_error[floor_indices] <= 20.0
    ]
    if matched_floor_indices.size:
        support_distance = float(
            np.min(
                np.linalg.norm(
                    points_world[matched_floor_indices]
                    - ground_intersection,
                    axis=1,
                )
            )
        )
    support_depth, depth_debug = estimate_lidar_ray_depth(
        points_world[floor_indices],
        pixel_error[floor_indices],
        origin,
        ray_world,
    )
    supported = support_depth is not None
    target = (
        origin + support_depth * ray_world
        if supported
        else ground_intersection
    )
    debug = {
        "source": (
            "lidar_history_ray"
            if supported
            else "camera_ground_intersection_sparse_lidar"
        ),
        "ground_support_distance_m": (
            None
            if support_distance is None
            else round(support_distance, 3)
        ),
        "ground_support_available": supported,
        "support_points": depth_debug["support_points"],
        "support_pixel_error_px": depth_debug[
            "support_pixel_error_px"
        ],
        "support_depth_spread_m": depth_debug[
            "support_depth_spread_m"
        ],
        "cloud_points": int(len(points_world)),
    }
    return target, debug
