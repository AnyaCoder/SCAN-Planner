"""Shared camera conversion, fisheye guidance, and rotation helpers."""

import cv2
import numpy as np
from sensor_msgs.msg import Image


FORWARD_GUIDANCE_IMAGE_SIZE = (1280, 720)
FORWARD_GUIDANCE_VANISHING_POINT = np.asarray(
    [652.4202327565235, 329.50279241753094], dtype=np.float64
)
FORWARD_GUIDANCE_LEFT_LOWER = np.asarray(
    [502.1722972972973, 718.0], dtype=np.float64
)
FORWARD_GUIDANCE_RIGHT_LOWER = np.asarray(
    [802.6681682157498, 718.0], dtype=np.float64
)
FORWARD_GUIDANCE_CENTER_LOWER = np.asarray(
    [652.4202327565235, 718.0], dtype=np.float64
)


def image_message_to_bgr(message):
    if message.encoding not in ("bgr8", "rgb8"):
        raise ValueError("unsupported image encoding %s" % message.encoding)
    row = np.frombuffer(message.data, dtype=np.uint8).reshape(
        message.height, message.step
    )
    image = row[:, : message.width * 3].reshape(
        message.height, message.width, 3
    )
    if message.encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image.copy()


def bgr_to_image_message(image, header):
    message = Image()
    message.header = header
    message.height = int(image.shape[0])
    message.width = int(image.shape[1])
    message.encoding = "bgr8"
    message.is_bigendian = 0
    message.step = message.width * 3
    message.data = np.ascontiguousarray(image).tobytes()
    return message


def forward_guidance_paths(camera_info, image_size, balance=0.3):
    """Project the calibrated three-line guide back into raw fisheye pixels."""
    width, height = (int(value) for value in image_size)
    camera_matrix = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(camera_info.d, dtype=np.float64).reshape(-1, 1)
    rectified_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        camera_matrix,
        distortion,
        (width, height),
        np.eye(3, dtype=np.float64),
        balance=balance,
    )

    base_width, base_height = FORWARD_GUIDANCE_IMAGE_SIZE
    scale = np.asarray(
        [width / base_width, height / base_height], dtype=np.float64
    )
    center_x = float(rectified_matrix[0, 2])
    vanishing = np.asarray(
        [center_x, FORWARD_GUIDANCE_VANISHING_POINT[1] * scale[1]],
        dtype=np.float64,
    )
    half_width = (
        FORWARD_GUIDANCE_RIGHT_LOWER[0]
        - FORWARD_GUIDANCE_VANISHING_POINT[0]
    ) * scale[0]
    lower_points = (
        np.asarray(
            [
                center_x - half_width,
                FORWARD_GUIDANCE_LEFT_LOWER[1] * scale[1],
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [
                center_x + half_width,
                FORWARD_GUIDANCE_RIGHT_LOWER[1] * scale[1],
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [
                center_x,
                FORWARD_GUIDANCE_CENTER_LOWER[1] * scale[1],
            ],
            dtype=np.float64,
        ),
    )
    sample_fraction = np.linspace(0.0, 1.0, 96)[:, np.newaxis]
    paths = []
    for lower in lower_points:
        rectified = vanishing + sample_fraction * (lower - vanishing)
        rays = np.column_stack(
            (
                (rectified[:, 0] - rectified_matrix[0, 2])
                / rectified_matrix[0, 0],
                (rectified[:, 1] - rectified_matrix[1, 2])
                / rectified_matrix[1, 1],
                np.ones(len(rectified)),
            )
        ).reshape(-1, 1, 3)
        raw, _ = cv2.fisheye.projectPoints(
            rays,
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            camera_matrix,
            distortion,
        )
        paths.append(raw.reshape(-1, 2))
    return paths


def draw_forward_guidance(image, camera_info):
    """Draw only the two floor boundaries and centerline."""
    if camera_info is None:
        return image
    try:
        paths = forward_guidance_paths(
            camera_info, (image.shape[1], image.shape[0])
        )
    except (AttributeError, TypeError, ValueError, cv2.error):
        return image
    annotated = image.copy()
    for path, color in zip(
        paths, ((0, 0, 255), (0, 0, 255), (0, 255, 255))
    ):
        points = np.rint(path).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            annotated, [points], False, color, 2, cv2.LINE_AA
        )
    return annotated


def quaternion_matrix(quaternion):
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    scale = 2.0 / norm
    xx, yy, zz = x * x * scale, y * y * scale, z * z * scale
    xy, xz, yz = x * y * scale, x * z * scale, y * z * scale
    wx, wy, wz = w * x * scale, w * y * scale, w * z * scale
    return np.array(
        [
            [1.0 - yy - zz, xy - wz, xz + wy],
            [xy + wz, 1.0 - xx - zz, yz - wx],
            [xz - wy, yz + wx, 1.0 - xx - yy],
        ],
        dtype=np.float64,
    )
