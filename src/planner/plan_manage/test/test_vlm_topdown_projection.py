from collections import deque
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from rclpy.time import Time


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from vlm_pixel_shadow import (  # noqa: E402
    VlmPixelShadow,
    estimate_lidar_ray_depth,
    heading_up_topdown,
    passage_heading,
    result_has_control,
    world_xyz_to_topdown_pixel,
)
import vlm_pixel_shadow as vlm_module  # noqa: E402


def test_world_point_projects_to_topdown_pixel():
    pixel = world_xyz_to_topdown_pixel(
        np.asarray([1.0, 0.0, 0.0]),
        (101, 101),
        {
            "range_m": 5.0,
            "map_orientation": "world_fixed",
            "map_origin_world_xyz_m": [0.0, 0.0, 0.0],
        },
    )

    assert pixel == (60, 50)


def test_inspection_sends_eight_ordered_frames_and_one_map(monkeypatch):
    frames = [np.full((24, 24, 3), 20 * index, np.uint8) for index in range(8)]
    topdown = np.full((100, 100, 3), 234, np.uint8)
    metadata = {
        "range_m": 5.0,
        "map_origin_world_xyz_m": [0.0, 0.0, 0.0],
        "robot_pose": {"x": 0.0, "y": 0.0, "z": 0.0, "yaw_rad": np.pi / 2},
    }
    shadow = SimpleNamespace(
        lock=threading.Lock(),
        inspection_frames=frames,
        args=SimpleNamespace(),
        decision_history_snapshot=lambda: [],
        mission_history_prompt=lambda: "Task: find the office",
        mission_context_snapshot=lambda: {"current_junction": {"summary": "+90° dead_end"}},
        chat_history_snapshot=lambda: [],
        publish_stream_event=lambda event: None,
        inspection_decision_to_result=lambda decision, elapsed, metadata, view_range: dict(decision),
    )

    def query(args, prompt, images, **kwargs):
        assert "+90° dead_end" in prompt
        assert len(images) == 9
        decoded = [
            vlm_module.cv2.imdecode(np.frombuffer(data, np.uint8), vlm_module.cv2.IMREAD_COLOR)
            for data in images
        ]
        assert [int(image[0, 0, 0]) for image in decoded[:8]] == list(range(0, 160, 20))
        assert decoded[-1].shape == topdown.shape
        assert np.mean(decoded[-1][45:49, 45:49]) == pytest.approx(234, abs=5)
        return {"junction": 1, "dead_end": 0, "map_x": 0.5, "map_y": 0.3, "reason": "直行。"}

    monkeypatch.setattr(vlm_module, "query_json", query)
    result = VlmPixelShadow.query_inspection(
        shadow, topdown, metadata, vlm_module.QueryCancellation()
    )
    assert result["map_x"] == 0.5
    assert result["query_images"] == []


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2, -2.2])
def test_heading_up_map_round_trips_the_same_world_passage(yaw):
    image = np.zeros((501, 501, 3), np.uint8)
    pose = {"x": 1.0, "y": -0.25, "yaw_rad": yaw}
    metadata = {
        "range_m": 5.0,
        "map_orientation": "world_fixed",
        "map_origin_world_xyz_m": [1.3, -0.15, 0.0],
        "robot_pose": pose,
    }
    for lateral in (-1.5, 1.5):
        expected = (
            pose["x"] + 2.0 * np.cos(yaw) - lateral * np.sin(yaw),
            pose["y"] + 2.0 * np.sin(yaw) + lateral * np.cos(yaw),
        )
        image.fill(0)
        pixel = world_xyz_to_topdown_pixel(expected, (501, 501), metadata)
        vlm_module.cv2.circle(image, pixel, 3, (255, 255, 255), -1)
        aligned, view_range = heading_up_topdown(image, metadata)
        ys, xs = np.nonzero(aligned[:, :, 0])
        decision = {"map_x": xs.mean() / 500, "map_y": ys.mean() / 500}
        angle, actual_xy = passage_heading(decision, metadata, view_range)
        assert actual_xy == pytest.approx(expected, abs=0.04)
        assert angle == pytest.approx(np.degrees(np.arctan2(lateral, 2.0)), abs=1.0)


def test_lidar_history_depth_uses_median_of_matched_floor_points():
    origin = np.asarray([0.0, 0.0, 1.0])
    ray = np.asarray([0.0, 1.0, 0.0])
    depths = np.asarray([2.08, 1.96, 2.03, 1.99, 2.01, 5.0, 2.04])
    points = origin + depths[:, np.newaxis] * ray

    depth, debug = estimate_lidar_ray_depth(
        points,
        np.asarray([3.0, 4.0, 5.0, 6.0, 7.0, 0.5, 8.0]),
        origin,
        ray,
    )

    assert depth == 2.03
    assert debug["support_points"] == 7
    assert debug["support_pixel_error_px"] == 0.5


def test_lidar_snapshot_is_frozen_for_one_camera_frame(monkeypatch):
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(
        frame_id="world",
        distance_frame="base",
        cloud_history_seconds=8.0,
        max_target_distance=4.5,
    )
    node.lock = threading.Lock()
    node.cloud_history = deque()
    node.cloud_snapshot_cache_key = None
    node.cloud_snapshot_cache = None
    header = SimpleNamespace(
        frame_id="world",
        stamp=SimpleNamespace(sec=10, nanosec=0),
    )
    now = time.monotonic()
    node.cloud_history.append((object(), header, now))
    node.cloud_history.append((object(), header, now + 0.1))
    node.lookup_transform = lambda source, stamp: (
        SimpleNamespace(
            transform=SimpleNamespace(
                translation=SimpleNamespace(x=0.0, y=0.0, z=0.1)
            )
        ),
        False,
    )
    monkeypatch.setattr(
        vlm_module.point_cloud2,
        "read_points",
        lambda message, **kwargs: np.asarray([[1.0, 0.0, 0.0]]),
    )

    query_time = Time(nanoseconds=10_000_000_000)
    snapshot = node.lidar_cloud_snapshot(query_time)
    node.cloud_history.append((object(), header, now + 0.2))
    repeated = node.lidar_cloud_snapshot(query_time)
    later = node.lidar_cloud_snapshot(
        Time(nanoseconds=10_000_000_001)
    )

    assert repeated is snapshot
    assert snapshot["history_frames"] == 2
    assert snapshot["cloud_points"] == 2
    assert later["history_frames"] == 3


def test_topdown_turn_is_not_converted_to_a_scan_goal():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(distance_frame="base")
    result = node.topdown_decision_to_turn_result(
        {"map_x": 0.7, "map_y": 0.5},
        5.0,
        12.0,
        navigation_metadata={
            "robot_pose": {
                "x": 1.0,
                "y": 2.0,
                "z": 0.1,
                "yaw_rad": 0.25,
            }
        },
    )

    assert result["control_mode"] == "sport_turn"
    assert result["turn_delta_deg"] == -90.0
    assert result["recommended_action"] == "turn_right"
    assert result["target_xyz"] is None
    assert result_has_control(result)


def test_topdown_centerline_already_ahead_produces_no_turn():
    node = VlmPixelShadow.__new__(VlmPixelShadow)
    node.args = SimpleNamespace(distance_frame="base")
    result = node.topdown_decision_to_turn_result(
        {"map_x": 0.5, "map_y": 0.3},
        5.0,
        12.0,
        navigation_metadata={
            "robot_pose": {"x": 1.0, "y": 2.0, "z": 0.1, "yaw_rad": 1.7},
        },
    )
    assert result["mission_event"] == "motion_blocked"
    assert not result_has_control(result)
