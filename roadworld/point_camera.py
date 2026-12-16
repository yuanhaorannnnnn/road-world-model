"""Depth-tested CPU point projection for road packages without learned imagery."""

import math

import numpy as np
from numba import njit

from .camera import _rigid_transform
from .protocol import CameraFrame


@njit(cache=True, nogil=True)
def _draw(points, normals, colors, radii, optical, k, height, width):
    """Rasterize finite oriented discs, retaining optical Z for each intersecting ray."""
    rgb = np.empty((height, width, 3), np.uint8)
    rgb[:, :, 0] = 22
    rgb[:, :, 1] = 31
    rgb[:, :, 2] = 44
    zbuf = np.full((height, width), np.inf, np.float32)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    x_rays = (np.arange(width) + 0.5 - cx) / fx
    y_rays = (np.arange(height) + 0.5 - cy) / fy
    near = 0.1
    for i in range(len(points)):
        a, b, c = points[i]
        r = radii[i]
        z = optical[2, 0] * a + optical[2, 1] * b + optical[2, 2] * c + optical[2, 3]
        if z + r <= near:
            continue
        x = optical[0, 0] * a + optical[0, 1] * b + optical[0, 2] * c + optical[0, 3]
        y = optical[1, 0] * a + optical[1, 1] * b + optical[1, 2] * c + optical[1, 3]
        a, b, c = normals[i]
        nx = optical[0, 0] * a + optical[0, 1] * b + optical[0, 2] * c
        ny = optical[1, 0] * a + optical[1, 1] * b + optical[1, 2] * c
        nz = optical[2, 0] * a + optical[2, 1] * b + optical[2, 2] * c
        # Extremal tangent-plane displacement in optical depth and in each
        # projected coordinate bounds the disc even for oblique views.
        dz = r * math.sqrt(max(0.0, 1.0 - nz * nz))
        if z + dz <= near:
            continue
        low = max(z - dz, near)
        high = z + dz
        if (
            x - r > max(x_rays[-1] * high, x_rays[-1] * low)
            or x + r < min(x_rays[0] * low, x_rays[0] * high)
            or y - r > max(y_rays[-1] * high, y_rays[-1] * low)
            or y + r < min(y_rays[0] * low, y_rays[0] * high)
        ):
            continue
        left, top, right, bottom = 0, 0, width, height
        if z > near:
            u, v = x / z, y / z
            ru = r * math.sqrt(max(0.0, 1.0 + u * u - (nx - u * nz) ** 2)) / low
            rv = r * math.sqrt(max(0.0, 1.0 + v * v - (ny - v * nz) ** 2)) / low
            left = max(0, math.floor(cx + fx * (u - ru)))
            right = min(width, math.ceil(cx + fx * (u + ru)))
            top = max(0, math.floor(cy + fy * (v - rv)))
            bottom = min(height, math.ceil(cy + fy * (v + rv)))
        plane = x * nx + y * ny + z * nz
        for row in range(top, bottom):
            dy = y_rays[row]
            intercept = ny * dy + nz
            for col in range(left, right):
                if zbuf[row, col] <= low:
                    continue
                dx = x_rays[col]
                denom = nx * dx + intercept
                if abs(denom) < 1e-12:
                    continue
                depth = plane / denom
                if depth <= near or depth >= zbuf[row, col]:
                    continue
                if (dx * depth - x) ** 2 + (dy * depth - y) ** 2 + (depth - z) ** 2 > r * r:
                    continue
                zbuf[row, col] = depth
                rgb[row, col, 0] = colors[i, 0]
                rgb[row, col, 1] = colors[i, 1]
                rgb[row, col, 2] = colors[i, 2]
    return rgb, zbuf


class PointCamera:
    def __init__(self, path, calibration):
        self.width, self.height = calibration["width"], calibration["height"]
        self.ego_from_camera = _rigid_transform(calibration["ego_from_camera"], "ego_from_camera")
        self.K = np.asarray(calibration["K"], dtype=float)
        if (
            self.K.shape != (3, 3)
            or not np.isfinite(self.K).all()
            or min(self.K[0, 0], self.K[1, 1]) <= 0
            or not np.allclose(self.K[2], [0, 0, 1])
            or self.K[0, 1]
            or self.K[1, 0]
        ):
            raise ValueError("invalid virtual pinhole")
        with np.load(path, allow_pickle=False) as a:
            self.points = a["points"]
            self.normals = np.asarray(a["normals"], dtype=np.float64)
            self.colors = a.get("rgb", np.full(self.points.shape, [129, 153, 179], dtype=np.uint8))
            self.radii = np.broadcast_to(a.get("radius_m", 0.15), (len(self.points),))
        if (
            self.points.shape != (len(self.points), 3)
            or not np.isfinite(self.points).all()
            or self.normals.shape != self.points.shape
            or not np.isfinite(self.normals).all()
            or np.any(np.linalg.norm(self.normals, axis=1) < 1e-8)
            or not np.isfinite(self.radii).all()
            or np.any(self.radii <= 0)
            or self.colors.shape != self.points.shape
            or self.colors.dtype != np.uint8
        ):
            raise ValueError("invalid static point data")

        self.normals /= np.linalg.norm(self.normals, axis=1)[:, None]

    def draw(self, ego_pose, sample_time_s, *, world_from_camera=None):
        pose = ego_pose @ self.ego_from_camera if world_from_camera is None else world_from_camera
        rgb, depth = _draw(
            self.points,
            self.normals,
            self.colors,
            self.radii,
            np.linalg.inv(pose),
            self.K,
            self.height,
            self.width,
        )
        valid = np.isfinite(depth)
        depth[~valid] = np.nan
        return CameraFrame(rgb, depth, valid.astype(np.float32), pose, sample_time_s)


def open_camera(package, manifest, calibration, *, checkpoint=None):
    if checkpoint is not None:
        raise ValueError("point projection does not consume a trained checkpoint")
    name = manifest["lidar"]["surface"]
    return PointCamera(package / name, calibration), {
        "backend": "CPU point projection",
        "coverage": "geometry preview only",
        "asset_format": "surfels",
        "asset_sha256": manifest["derived_sha256"][name],
    }
