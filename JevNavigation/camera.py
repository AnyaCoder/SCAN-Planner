"""Camera rendering and frame snapshots shared by automatic and manual decisions."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class OverlayFrame:
    image: np.ndarray
    header: object
    candidates: tuple
    received_at: float

    @property
    def stamp_ns(self) -> int:
        return int(self.header.stamp.sec) * 1_000_000_000 + int(self.header.stamp.nanosec)


@dataclass(frozen=True)
class CandidateFrame:
    stamp_ns: int
    candidates: tuple
    received_at: float


class FrameHistory:
    """Keep the exact candidates shown in each recent decision image."""

    def __init__(self):
        self.frames = deque(maxlen=32)

    def add(self, frame: OverlayFrame) -> None:
        if not any(item.stamp_ns == frame.stamp_ns for item in self.frames):
            self.frames.append(CandidateFrame(frame.stamp_ns, frame.candidates, frame.received_at))

    def get(self, stamp_ns: int):
        for frame in reversed(self.frames):
            if frame.stamp_ns == stamp_ns:
                if time.monotonic() - frame.received_at > 10.0:
                    break
                return frame
        return None


def decode_image(message):
    image = cv2.imdecode(np.frombuffer(message.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("camera JPEG decode failed")
    return image


def draw_candidates(image, camera_info, candidates):
    from vlm_camera import forward_guidance_paths

    annotated = image.copy()
    paths = forward_guidance_paths(
        camera_info, (image.shape[1], image.shape[0])
    )
    anchors = sorted(
        (
            float(candidate.pixel[1]),
            float(candidate.pixel[0]),
        )
        for candidate in candidates
        if candidate.pixel is not None
    )
    center = paths[2]
    deltas = []
    for row, pixel_x in anchors:
        center_x = float(np.interp(row, center[:, 1], center[:, 0]))
        deltas.append(pixel_x - center_x)
    for path in paths:
        if deltas:
            path[:, 0] += np.interp(
                path[:, 1],
                [anchor[0] for anchor in anchors],
                deltas,
            )
        points = np.rint(path).astype(np.int32).reshape(-1, 1, 2)
        color = (
            (0, 255, 255)
            if path is paths[2]
            else (0, 0, 255)
        )
        cv2.polylines(
            annotated, [points], False, color, 2, cv2.LINE_AA
        )
    for candidate in candidates:
        if candidate.kind != "forward" or candidate.pixel is None:
            continue
        u, v = candidate.pixel
        radius = candidate.radius_px
        color = (0, 220, 255)
        cv2.circle(
            annotated,
            (u, v),
            radius,
            color,
            2,
            cv2.LINE_AA,
        )
        scale = max(0.35, min(1.6, radius / 13.0))
        thickness = max(1, int(round(radius / 10.0)))
        size = cv2.getTextSize(
            candidate.id, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )[0]
        cv2.putText(
            annotated,
            candidate.id,
            (u - size[0] // 2, v + size[1] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            candidate.id,
            (u - size[0] // 2, v + size[1] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return annotated
