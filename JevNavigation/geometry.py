"""LiDAR decoding and forward clearance geometry without ROS graph dependencies."""

import numpy as np


def pointcloud_xyz(message):
    if not message.width or not message.height:
        return None
    fields = {field.name: field for field in message.fields}
    if not {"x", "y", "z"} <= fields.keys():
        return None
    byte_order = ">" if message.is_bigendian else "<"
    datatype = {
        1: "i1",
        2: "u1",
        3: "i2",
        4: "u2",
        5: "i4",
        6: "u4",
        7: "f4",
        8: "f8",
    }
    row_width = message.row_step * message.height
    data = np.frombuffer(message.data, dtype=np.uint8, count=row_width)
    pixels = data.reshape(message.height, message.row_step)
    pixels = pixels[:, : message.width * message.point_step]
    pixels = pixels.reshape(
        message.height, message.width, message.point_step
    )
    coordinates = []
    for name in ("x", "y", "z"):
        field = fields[name]
        code = datatype.get(int(field.datatype))
        if code is None:
            return None
        item_size = np.dtype(code).itemsize
        if field.offset + item_size > message.point_step:
            return None
        values = pixels[
            :, :, field.offset : field.offset + item_size
        ].copy()
        coordinates.append(
            values.view(byte_order + code).reshape(-1)
        )
    points = np.column_stack(coordinates).astype(np.float64)
    return points[np.all(np.isfinite(points), axis=1)]


def ray_cylinder_clearance(origin, direction, points, radius, front_extent, max_distance):
    delta_xy = points[:, :2] - origin[:2]
    direction_xy = direction[:2]
    along = delta_xy @ direction_xy
    lateral = np.abs(
        delta_xy[:, 0] * direction_xy[1]
        - delta_xy[:, 1] * direction_xy[0]
    )
    radial_squared = (
        lateral * lateral
        + (points[:, 2] - origin[2]) ** 2
    )
    inside_cylinder = radial_squared <= radius * radius
    contact = (
        along
        - np.sqrt(np.maximum(0.0, radius * radius - radial_squared))
        - front_extent
    )
    relevant = (
        inside_cylinder
        & (along >= 0.0)
        & (contact <= max_distance)
    )
    if not np.any(relevant):
        return max_distance, False
    return max(0.0, float(np.min(contact[relevant]))), True


def ground_at_xy(normal, offset, x, y):
    normal = np.asarray(normal, dtype=np.float64)
    z = (
        -float(offset) - normal[0] * float(x) - normal[1] * float(y)
    ) / max(1e-6, float(normal[2]))
    return np.asarray([float(x), float(y), z], dtype=np.float64)
