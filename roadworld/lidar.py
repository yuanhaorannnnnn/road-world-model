"""Geometric spinning LiDAR in a right-handed, metres-based world.

An intersection is a geometry prediction. Empty space remains unknown unless
coverage has been verified. Optional intensities are surface attributes.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from numba import njit


@njit(cache=True)
def _box_interval(origin, direction, lower, upper, limit):
    entry = 0.0
    exit = limit
    for axis in range(lower.size):
        component = direction[axis]
        if abs(component) < 1e-12:
            if origin[axis] < lower[axis] or origin[axis] > upper[axis]:
                return np.inf, -np.inf
            continue
        t0 = (lower[axis] - origin[axis]) / component
        t1 = (upper[axis] - origin[axis]) / component
        entry = max(entry, min(t0, t1))
        exit = min(exit, max(t0, t1))
        if exit < entry:
            return np.inf, -np.inf
    return entry, exit


@njit(cache=True, inline="always")
def _dot(left, right):
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


@njit(cache=True, inline="always")
def _cross(left, right):
    return (left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0])


@njit(cache=True)
def _intersect(origin, direction, primitive, radius_sq):
    a, b, c = primitive
    if radius_sq > 0.0:
        denominator = _dot(direction, b)
        if abs(denominator) < 1e-12:
            return np.inf
        from_origin = (a[0] - origin[0], a[1] - origin[1], a[2] - origin[2])
        distance = _dot(from_origin, b) / denominator
        offset = (distance * direction[0] - from_origin[0],
                  distance * direction[1] - from_origin[1],
                  distance * direction[2] - from_origin[2])
        return distance if _dot(offset, offset) <= radius_sq else np.inf

    # Two-sided triangle, so an opaque face can occlude from either approach.
    p = _cross(direction, c)
    determinant = _dot(p, b)
    if abs(determinant) < 1e-12:
        return np.inf
    offset = (origin[0] - a[0], origin[1] - a[1], origin[2] - a[2])
    u = _dot(offset, p) / determinant
    if u < 0.0 or u > 1.0:
        return np.inf
    q = _cross(offset, b)
    v = _dot(direction, q) / determinant
    if v < 0.0 or u + v > 1.0:
        return np.inf
    return _dot(c, q) / determinant


@njit(cache=True, nogil=True)
def _raycast(origins, directions, limits, boxes, children, leaves, primitives, radius_sq):
    distances = np.full(len(origins), np.inf)
    indices = np.full(len(origins), -1, dtype=np.int64)
    stack = np.empty(64, dtype=np.int64)
    for ray in range(len(origins)):
        origin = origins[ray]
        direction = directions[ray]
        best = limits[ray]
        if best <= 0.0:
            continue
        stack[0] = 0
        stack_size = 1
        while stack_size:
            stack_size -= 1
            node = stack[stack_size]
            entry, _ = _box_interval(origin, direction, boxes[node, 0], boxes[node, 1], best)
            if entry == np.inf:
                continue
            start, stop = leaves[node]
            if start >= 0:
                for index in range(start, stop):
                    distance = _intersect(origin, direction, primitives[index], radius_sq[index])
                    if 1e-8 < distance <= best:
                        best = distance
                        indices[ray] = index
                continue
            left, right = children[node]
            # Traverse the child with the nearer bounding volume first.
            left_entry, _ = _box_interval(origin, direction, boxes[left, 0], boxes[left, 1], best)
            right_entry, _ = _box_interval(origin, direction, boxes[right, 0], boxes[right, 1], best)
            far, near = (right, left) if left_entry <= right_entry else (left, right)
            stack[stack_size] = far
            stack[stack_size + 1] = near
            stack_size += 2
        if indices[ray] >= 0:
            distances[ray] = best
    return distances, indices


class _SurfaceIndex:
    def __init__(self, primitives, radius_sq, lower, upper, intensity):
        centers = (lower + upper) * 0.5
        boxes, children, leaves, order = [], [], [], []
        epsilon = 1e-7

        def make_node(indices):
            index = len(boxes)
            boxes.append([lower[indices].min(axis=0) - epsilon,
                          upper[indices].max(axis=0) + epsilon])
            children.append([-1, -1])
            leaves.append([-1, -1])
            if len(indices) <= 12:
                start = len(order)
                order.extend(indices)
                leaves[index] = [start, len(order)]
                return index

            axis = int(np.argmax(np.ptp(centers[indices], axis=0)))
            midpoint = len(indices) // 2
            indices = indices[np.argpartition(centers[indices, axis], midpoint)]
            children[index] = [make_node(indices[:midpoint]), make_node(indices[midpoint:])]
            return index

        make_node(np.arange(len(primitives)))
        self.boxes = np.asarray(boxes)
        self.children = np.asarray(children)
        self.leaves = np.asarray(leaves)
        self.primitives = np.ascontiguousarray(primitives[order])
        self.radius_sq = np.ascontiguousarray(radius_sq[order])
        self.intensity = np.ascontiguousarray(intensity[order])

    def raycast(self, origins, directions, limits):
        return _raycast(origins, directions, limits, self.boxes, self.children, self.leaves,
                        self.primitives, self.radius_sq)


def _mesh_data(vertices, faces, intensity):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("triangle mesh requires finite Nx3 vertices and valid Mx3 face indices")
    triangles = vertices[faces]
    base = triangles[:, 0]
    edges = triangles[:, 1:] - base[:, None]
    primitives = np.concatenate((base[:, None], edges), axis=1)
    return (primitives, np.zeros(len(faces)), triangles.min(axis=1), triangles.max(axis=1),
            _intensities(intensity, len(faces)))


def _intensities(values, count):
    values = np.broadcast_to(np.asarray(np.nan if values is None else values, dtype=float), (count,))
    if np.isinf(values).any():
        raise ValueError("intensity must be a finite value or NaN")
    return values


def _bounds(value, *, xy_allowed=False):
    bounds = np.asarray(value, dtype=float)
    if xy_allowed and bounds.shape == (2, 2):
        bounds = np.column_stack((bounds, [-np.inf, np.inf]))
    if (bounds.shape != (2, 3) or np.isnan(bounds).any()
            or np.any(bounds[0] >= bounds[1])):
        raise ValueError("bounds require lower and upper world XYZ corners")
    return bounds


class VisibleGeometry:
    """Immutable surfels and optionally supported visible triangles in world coordinates."""

    def __init__(self, points=None, normals=None, radius_m=None, *, intensity=None,
                 vertices=None, faces=None, triangle_intensity=None, bounds=None,
                 unknown_boxes=None, coverage_complete=False):
        parts = []
        if points is not None:
            points = np.asarray(points, dtype=np.float64)
            normals = np.asarray(normals, dtype=np.float64)
            radii = np.broadcast_to(np.asarray(radius_m, dtype=float), (len(points),))
            if (points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape
                    or not np.isfinite(points).all() or not np.isfinite(normals).all()
                    or not np.isfinite(radii).all() or np.any(radii <= 0)):
                raise ValueError("surfels require finite Nx3 points and normals, and positive radii")
            if len(points):
                normal_lengths = np.linalg.norm(normals, axis=1)
                if np.any(normal_lengths < 1e-12):
                    raise ValueError("surfel normals must be nonzero")
                normals = normals / normal_lengths[:, None]
                primitives = np.stack((points, normals, np.zeros_like(points)), axis=1)
                extent = radii[:, None] * np.sqrt(np.maximum(0.0, 1.0 - normals**2))
                parts.append((primitives, radii**2, points - extent, points + extent,
                              _intensities(intensity, len(points))))
        if vertices is not None or faces is not None:
            parts.append(_mesh_data(vertices, faces, triangle_intensity))
        if not parts:
            raise ValueError("visible geometry contains no supported surfaces")
        surface_data = parts[0] if len(parts) == 1 else tuple(
            np.concatenate(fields) for fields in zip(*parts))
        self._surface = _SurfaceIndex(*surface_data)
        self.bounds = (_bounds(bounds, xy_allowed=True)
                       if bounds is not None else np.asarray([[-np.inf] * 3, [np.inf] * 3]))
        self.unknown_boxes = np.asarray([_bounds(box) for box in
                                        ([] if unknown_boxes is None else unknown_boxes)]
                                       ).reshape(-1, 2, 3)
        self.coverage_complete = bool(coverage_complete)

    @classmethod
    def from_npz(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as arrays:
            # Compact source bundles may omit fitted radii. Their support remains
            # a 15 cm geometry-preview assumption, never hardware calibration.
            return cls(
                arrays.get("points"), arrays.get("normals"), arrays.get("radius_m", 0.15),
                intensity=arrays.get("intensity"), vertices=arrays.get("vertices"),
                faces=arrays.get("faces"), triangle_intensity=arrays.get("triangle_intensity"),
                bounds=arrays.get("lidar_valid_bounds"), unknown_boxes=arrays.get("unknown_boxes"),
                coverage_complete=arrays.get("coverage_complete", False),
            )


def _default_extrinsic():
    transform = np.eye(4)
    transform[2, 3] = 1.95
    return transform


@dataclass(frozen=True)
class LidarConfig:
    """Per-beam schedule over one scan, with phase in [0, 1) and angles in radians."""

    beam_phase: np.ndarray
    ring: np.ndarray
    azimuth_rad: np.ndarray
    elevation_rad: np.ndarray
    T_body_sensor: np.ndarray = field(default_factory=_default_extrinsic)
    device_id: str = "geometry-preview"
    device_profile: str = "declared geometry preview; uncalibrated"
    max_range_m: float = 60.0
    min_range_m: float = 0.1

    def __post_init__(self):
        fields = ("beam_phase", "ring", "azimuth_rad", "elevation_rad")
        values = [np.array(getattr(self, name), copy=True) for name in fields]
        phase, ring, azimuth, elevation = values
        if (phase.ndim != 1 or not len(phase) or any(v.shape != phase.shape for v in values)
                or not all(np.isfinite(v).all() for v in values)
                or np.any(np.diff(phase) < 0) or np.any(phase < 0) or np.any(phase >= 1)
                or ring.dtype.kind not in "iu" or np.any(ring < 0)
                or np.any(np.abs(elevation) > np.pi / 2)):
            raise ValueError("beam fields must be equally sized, with sorted phases and valid rings/angles")
        if not 0 <= self.min_range_m < self.max_range_m < np.inf:
            raise ValueError("LiDAR ranges must satisfy 0 <= min < max < infinity")
        for name, array in zip(fields, values):
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        transform = np.array(self.T_body_sensor, dtype=float, copy=True)
        _validate_poses(transform[None])
        transform.setflags(write=False)
        object.__setattr__(self, "T_body_sensor", transform)

    @classmethod
    def preview(cls, azimuth_steps=120, **kwargs):
        if not isinstance(azimuth_steps, int) or azimuth_steps <= 0:
            raise ValueError("azimuth_steps must be a positive integer")
        elevation = np.deg2rad([-22, -16, -12, -8, -5, -2, 0, 3])
        rings = len(elevation)
        columns = np.arange(azimuth_steps)
        phase = np.arange(azimuth_steps * rings) / (azimuth_steps * rings)
        return cls(phase, np.tile(np.arange(rings), azimuth_steps),
                   np.repeat(2 * np.pi * columns / azimuth_steps, rings),
                   np.tile(elevation, azimuth_steps), **kwargs)


PoseAt = Callable[[float], np.ndarray]


class LidarActor:
    """Opaque actor-local proxy mesh read at each beam's emission time."""

    def __init__(self, actor_id: str, vertices, faces, pose_at: PoseAt, intensity=None):
        if not isinstance(actor_id, str) or not actor_id:
            raise ValueError("actor_id must be a nonempty string")
        self.actor_id = actor_id
        self.pose_at = pose_at
        self._surface = _SurfaceIndex(*_mesh_data(vertices, faces, intensity))


def _validate_poses(poses):
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-7)):
        raise ValueError("pose_at and extrinsics must provide finite world-from-local 4x4 transforms")
    rotations = poses[:, :3, :3]
    transpose = rotations.transpose(0, 2, 1)
    if (not np.allclose(rotations @ transpose, np.eye(3), atol=1e-5)
            or np.any(np.linalg.det(rotations) <= 0.0)):
        raise ValueError("pose rotations must be proper orthonormal matrices")


def _beam_poses(pose_at, times):
    # Rings from one firing instant share the same immutable pose sample.
    unique, index = np.unique(times, return_inverse=True)
    poses = np.stack([pose_at(float(time)) for time in unique])
    _validate_poses(poses)
    return poses[index]


@njit(cache=True, nogil=True)
def _scene_limits(origins, directions, lower, upper, unknown_boxes, max_range):
    limits = np.empty(len(origins))
    unknown_at = np.full(len(origins), np.inf)
    in_bounds = np.zeros(len(origins), dtype=np.bool_)
    for index in range(len(origins)):
        origin, direction = origins[index], directions[index]
        if np.any(origin < lower) or np.any(origin > upper):
            limits[index] = 0.0
            continue
        in_bounds[index] = True
        _, limits[index] = _box_interval(origin, direction, lower, upper, max_range)
        for box in unknown_boxes:
            entry, _ = _box_interval(origin, direction, box[0], box[1], max_range)
            unknown_at[index] = min(unknown_at[index], entry)
    return limits, unknown_at, in_bounds


@dataclass(frozen=True)
class LidarScan:
    device_id: str
    device_profile: str
    sample_start_s: float
    sample_end_s: float
    beam_times_s: np.ndarray
    ring: np.ndarray
    azimuth_rad: np.ndarray
    elevation_rad: np.ndarray
    status: np.ndarray
    ranges_m: np.ndarray
    intensities: np.ndarray
    hit_actor_ids: np.ndarray
    origins_world_m: np.ndarray
    directions_world: np.ndarray
    points_world_m: np.ndarray

    def as_dict(self):
        hit = self.status == "hit"
        intensity_valid = np.isfinite(self.intensities)
        return {
            "device_id": self.device_id,
            "device_profile": self.device_profile,
            "sample_start_s": self.sample_start_s,
            "sample_end_s": self.sample_end_s,
            "frame_id": "road_world",
            "coordinate_units": "m",
            "beam_times_s": self.beam_times_s.tolist(),
            "ring": self.ring.tolist(),
            "azimuth_rad": self.azimuth_rad.tolist(),
            "elevation_rad": self.elevation_rad.tolist(),
            "status": self.status.tolist(),
            "ranges_m": [float(value) if valid else None for value, valid in zip(self.ranges_m, hit)],
            "intensities": [float(value) if valid else None
                            for value, valid in zip(self.intensities, intensity_valid)],
            "intensity_valid": intensity_valid.tolist(),
            "intensity_model": "surface_attribute_only" if intensity_valid.any() else "unavailable",
            "hit_actor_ids": self.hit_actor_ids.tolist(),
            "origins_world_m": self.origins_world_m.tolist(),
            "directions_world": self.directions_world.tolist(),
            "points_world_m": [point.tolist() if valid else None
                               for point, valid in zip(self.points_world_m, hit)],
            "return_model": "nearest_opaque_geometry",
        }


class LidarRenderer:
    def __init__(self, scene: VisibleGeometry, config: LidarConfig):
        self.scene = scene
        self.config = config
        azimuth, elevation = config.azimuth_rad, config.elevation_rad
        self._directions = np.column_stack((
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ))

    def render(self, start_s: float, end_s: float, body_pose_at: PoseAt,
               actors: Iterable[LidarActor] = ()) -> LidarScan:
        if not np.isfinite([start_s, end_s]).all() or end_s <= start_s:
            raise ValueError("scan acquisition interval must be finite and increasing")
        config, scene = self.config, self.scene
        times = start_s + config.beam_phase * (end_s - start_s)
        sensor_poses = _beam_poses(body_pose_at, times) @ config.T_body_sensor
        origins = np.ascontiguousarray(sensor_poses[:, :3, 3])
        directions = np.ascontiguousarray(np.einsum("nij,nj->ni",
                                                     sensor_poses[:, :3, :3], self._directions))
        limits, unknown_at, in_bounds = _scene_limits(origins, directions, scene.bounds[0],
                                                        scene.bounds[1], scene.unknown_boxes,
                                                        config.max_range_m)
        distances, surface_ids = scene._surface.raycast(origins, directions, np.minimum(limits, unknown_at))
        intensity = np.full(len(times), np.nan)
        hit = surface_ids >= 0
        intensity[hit] = scene._surface.intensity[surface_ids[hit]]
        actor_ids = np.full(len(times), None, dtype=object)
        for actor in actors:
            poses = _beam_poses(actor.pose_at, times)
            local_from_world = poses[:, :3, :3].transpose(0, 2, 1)
            local_origins = np.ascontiguousarray(np.einsum(
                "nij,nj->ni", local_from_world, origins - poses[:, :3, 3]))
            local_directions = np.ascontiguousarray(np.einsum("nij,nj->ni", local_from_world, directions))
            actor_ranges, face_ids = actor._surface.raycast(
                local_origins, local_directions, np.minimum.reduce([distances, limits, unknown_at]))
            nearer = np.isfinite(actor_ranges) & (actor_ranges <= distances)
            distances[nearer] = actor_ranges[nearer]
            intensity[nearer] = actor._surface.intensity[face_ids[nearer]]
            actor_ids[nearer] = actor.actor_id

        status = np.full(len(times), "unknown_coverage", dtype="<U24")
        status[~in_bounds] = "outside_valid_domain"
        known_open = in_bounds & (limits >= config.max_range_m) & (unknown_at > config.max_range_m)
        if scene.coverage_complete:
            status[known_open] = "no_return"
        hit = in_bounds & np.isfinite(distances) & (distances < unknown_at)
        valid = hit & (distances >= config.min_range_m)
        status[hit & ~valid] = "below_min_range"
        status[valid] = "hit"
        distances[~valid] = np.nan
        intensity[~valid] = np.nan
        actor_ids[~valid] = None
        points = origins + distances[:, None] * directions
        return LidarScan(config.device_id, config.device_profile, float(start_s), float(end_s),
                         times, config.ring, config.azimuth_rad, config.elevation_rad,
                         status, distances, intensity, actor_ids, origins, directions, points)
