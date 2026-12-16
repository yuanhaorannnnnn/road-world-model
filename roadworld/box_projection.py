"""Metric oriented boxes projected onto OpenCV pixel coordinates (half-integer centres)."""

from itertools import product

import numpy as np

_SIGNS = np.array(list(product((-1, 1), repeat=3)))
_EDGES = [(a, b) for a in range(8) for b in range(a) if (a ^ b) in (1, 2, 4)]


def box(track_id, pose, half, center=(0, 0, 0)):
    transform = np.array(pose, float)
    transform[:3, 3] += transform[:3, :3] @ center
    corners = (_SIGNS * half) @ transform[:3, :3].T + transform[:3, 3]
    return dict(
        track_id=track_id,
        world_from_box=transform.tolist(),
        size_m=(np.asarray(half) * 2).tolist(),
        corners_world_m=corners.tolist(),
    )


def polygon(item, camera, K, near=0.05):
    import cv2

    points = (np.asarray(item["corners_world_m"]) - camera[:3, 3]) @ camera[:3, :3]
    inside = points[:, 2] >= near
    if not inside.any():
        return np.empty((0, 2))
    clipped = list(points[inside])
    for i, j in _EDGES:
        if inside[i] != inside[j]:
            a, b = points[i], points[j]
            clipped.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
    uv = np.asarray(clipped) @ K.T
    return cv2.convexHull((uv[:, :2] / uv[:, 2:]).astype(np.float32)).reshape(-1, 2)


def bounds(poly, w, h):
    if len(poly):
        x0, y0 = np.maximum(poly.min(axis=0), 0)
        x1, y1 = np.minimum(poly.max(axis=0), (w, h))
        if x1 > x0 and y1 > y0:
            return list(map(float, (x0, y0, x1, y1)))
    return None


def projection(item, camera, K, ids):
    key = item["track_id"]
    poly = polygon(item, camera, K)
    y, x = np.nonzero(ids == key)
    h, w = ids.shape
    visible = list(map(int, (x.min(), y.min(), x.max() + 1, y.max() + 1))) if len(x) else None
    return dict(
        track_id=key,
        projected_xyxy=bounds(poly, w, h),
        hull_px=poly.tolist(),
        visible_xyxy=visible,
        visible_pixels=len(x),
    )


def compound_box(track_id, pose, parts):
    """World AABB for broad-phase use only. Project each oriented part separately."""
    items = [box(track_id, pose, half, center) for center, half in parts]
    corners = np.concatenate([item["corners_world_m"] for item in items])
    return dict(track_id=track_id, collider_parts=items,
                bounds_world_m=[corners.min(axis=0).tolist(), corners.max(axis=0).tolist()])


def compound_polygons(item, camera, K, near=0.05):
    return [polygon(part, camera, K, near) for part in item["collider_parts"]]
