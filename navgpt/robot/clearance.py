"""Forward clearance from metric depth rays on a level floor."""
from itertools import product
import math

import numpy as np


def forward_clearance(frame, dimensions, config, distance_m, *,
                      camera_to_body=None, padding_m=0.0):
    def result(status, reason):
        return dict(status=status, reason=reason, distance_m=distance_m)

    if frame is None:
        return result('unknown', 'no fresh depth frame')
    intr = frame.intrinsics
    model = str(intr.get('distortion_model', '')).lower().rsplit('.', 1)[-1]
    coefficients = intr.get('coefficients', ())
    if model not in ('', 'none') and (len(coefficients) != 5 or any(coefficients)):
        return result('unknown', 'depth requires rectified intrinsics')
    fx, fy, cx, cy = (intr.get(key, math.nan) for key in ('fx', 'fy', 'cx', 'cy'))
    if not all(math.isfinite(value) for value in (fx, fy, cx, cy)) or min(fx, fy) <= 0:
        return result('unknown', 'invalid depth intrinsics')

    # The body origin is the centre of the footprint. Check the space in front
    # of the current footprint, ignoring returns within 2 cm of the level floor.
    margin = config['margin_m'] + padding_m
    front = dimensions['length'] / 2
    half_width = dimensions['width'] / 2 + margin
    floor = config['floor_z_m']
    lower = (front - padding_m, -half_width, floor + 0.02)
    upper = (front + distance_m + margin, half_width, floor + dimensions['height'] + margin)
    if not all(math.isfinite(value) for value in (*lower, *upper)) or upper[2] <= lower[2]:
        return result('unknown', 'invalid clearance volume')

    transform = frame.camera_to_body if camera_to_body is None else camera_to_body
    # A front-mounted camera can lie on or ahead of the box's near face.
    # Inspect visible rays for hits, but preserve the near-camera blind region.
    rotation, origin = transform[:3, :3], transform[:3, 3]
    corners = np.array(list(product(*zip(lower, upper))))
    optical = (corners - origin) @ rotation
    height, width = frame.depth.shape
    if np.all(optical[:, 2] > 0):
        with np.errstate(over='ignore', invalid='ignore'):
            image = optical[:, :2] / optical[:, 2, None] * (fx, fy) + (cx, cy)
        if not np.all(np.isfinite(image)):
            return result('unknown', 'invalid projection of the forward volume')
        left, top = image.min(axis=0)
        right, bottom = image.max(axis=0)
        visible = 0 <= left <= right <= width - 1 and 0 <= top <= bottom <= height - 1
        x_start, x_end = max(0, math.floor(left)), min(width, math.ceil(right) + 1)
        y_start, y_end = max(0, math.floor(top)), min(height, math.ceil(bottom) + 1)
    else:
        visible = False
        x_start, x_end, y_start, y_end = 0, width, 0, height
    if x_start >= x_end or y_start >= y_end:
        return result('unknown', 'forward volume is outside the depth image')

    u = (np.arange(x_start, x_end)[None, :] - cx) / fx
    v = (np.arange(y_start, y_end)[:, None] - cy) / fy
    # A ray parameter is optical Z in metres. Intersect each pixel ray with
    # the box to distinguish an obstacle hit from an occluded or missing ray.
    entry = np.zeros((y_end - y_start, x_end - x_start))
    exit = np.full_like(entry, np.inf)
    for axis, (low, high) in enumerate(zip(lower, upper)):
        ray = rotation[axis, 0] * u + rotation[axis, 1] * v + rotation[axis, 2]
        parallel = np.abs(ray) < 1e-12
        divisor = np.where(parallel, 1, ray)
        a, b = (low - origin[axis]) / divisor, (high - origin[axis]) / divisor
        entry = np.maximum(entry, np.where(parallel, -np.inf, np.minimum(a, b)))
        far = np.inf if low <= origin[axis] <= high else -np.inf
        exit = np.minimum(exit, np.where(parallel, far, np.maximum(a, b)))

    intersects = (exit >= entry) & (exit > 0)
    depth = frame.depth[y_start:y_end, x_start:x_end]
    measured = np.isfinite(depth) & (depth > 0)
    if np.any(intersects & measured & (depth >= entry) & (depth <= exit)):
        return result('blocked', 'depth return inside the forward volume')
    if not visible or optical[:, 2].min() < config['min_depth_m']:
        return result('unknown', 'part of the forward volume is outside the usable depth range or view')
    if not np.any(intersects) or np.any(intersects & (~measured | (depth < entry))):
        return result('unknown', 'missing or occluded depth in the forward volume')
    return result('clear', 'measured depth beyond the forward volume')
