"""Insert physical vehicles in a calibrated RGB and optical-depth image."""

from dataclasses import dataclass
from math import ceil, cos, floor, sin, sqrt

import numpy as np

from numba import njit

from .composite_mesh import PALETTE, body_geometry, wheel_geometry


@dataclass
class VehicleInstance:
    """Box-centred world pose, in metres, with +X forward/+Y left/+Z up.

    Explicit wheel poses are world transforms ordered front left, front right,
    rear left, rear right. A wheel uses +Y for its cylinder axle.
    """

    pose: np.ndarray
    half_extents: tuple[float, float, float]
    actor_id: int
    color: tuple[int, int, int] = (55, 96, 120)
    steering: float = 0.0
    wheel_rotation: float = 0.0
    wheelbase: float | None = None
    track_width: float | None = None
    wheel_radius: float | None = None
    wheel_half_width: float | None = None
    axle_midpoint_x: float = 0.0
    wheel_center_z: float | None = None
    wheel_poses: np.ndarray | None = None
    model: str = "saloon"


def driving_vehicles(ego_pose, actor_pose, front_size, *, include_ego, wheel_poses=None):
    """Shared vehicle geometry for driving, recorded replays and matched views."""
    from .runtime import EGO_VEHICLE_ID, EGO_VISUAL_HALF_EXTENTS
    from .scenarios import FRONT_VEHICLE_ID

    instances = []
    if actor_pose is not None:
        instances.append(VehicleInstance(actor_pose, front_size, FRONT_VEHICLE_ID, color=(70, 107, 127)))
    if include_ego:
        body_pose = ego_pose.copy()
        body_pose[:3, 3] += body_pose[:3, 2] * 0.24
        instances.append(
            VehicleInstance(
                body_pose,
                EGO_VISUAL_HALF_EXTENTS,
                EGO_VEHICLE_ID,
                color=(180, 194, 212),
                wheelbase=2.86,
                track_width=1.59,
                wheel_radius=0.343,
                wheel_half_width=0.158,
                axle_midpoint_x=-0.16,
                wheel_center_z=-0.48,
                wheel_poses=wheel_poses,
            )
        )
    return instances


def _wheel_support(instance):
    height = instance.half_extents[2]
    radius = instance.wheel_radius if instance.wheel_radius is not None else height * 0.50
    if instance.model != "saloon" and instance.wheel_radius is None:
        radius = min(radius, 0.405, 0.17 * instance.half_extents[0])
    z = instance.wheel_center_z if instance.wheel_center_z is not None else radius - height
    return radius, z


@njit(cache=True, nogil=True)
def _rotate(points, m):
    """Fixed three-term products for the contiguous vehicle vertex buffers."""
    result = np.empty_like(points)
    for i in range(len(points)):
        x, y, z = points[i, 0], points[i, 1], points[i, 2]
        for j in range(3):
            result[i, j] = x * m[0, j] + y * m[1, j] + z * m[2, j]
    return result


def _transform(values, matrix):
    """Order three terms explicitly, independent of the installed BLAS backend.

    Fusing multiply-add differently can change a rasterized channel by one,
    change the compressed image and feed a different command back to physics.
    """
    if matrix.ndim == 1:
        return np.sum(values * matrix)
    if (
        values.size >= 256
        and values.shape[-1] == 3
        and matrix.shape == (3, 3)
        and values.flags.c_contiguous
        and values.dtype == matrix.dtype == np.float32
    ):
        return _rotate(values.reshape(-1, 3), matrix).reshape(values.shape)
    return np.einsum("...i,ij->...j", values, matrix, optimize=False)


def wheel_layout(instance):
    """Shared axle and tyre dimensions for camera geometry and LiDAR."""

    extents = tuple(instance.half_extents)
    length, width, _ = extents
    wheelbase = instance.wheelbase if instance.wheelbase is not None else length * 1.28
    radius, z = _wheel_support(instance)
    half_width = (
        instance.wheel_half_width if instance.wheel_half_width is not None else min(0.14, width * 0.18)
    )
    track = instance.track_width if instance.track_width is not None else 2 * (width - half_width)
    axles = (instance.axle_midpoint_x + wheelbase / 2, instance.axle_midpoint_x - wheelbase / 2)
    return axles, radius, half_width, z, track


def _surfaces(instance, apply=_transform):
    extents = tuple(instance.half_extents)
    axles, radius, half_width, z, track = wheel_layout(instance)
    body, body_normals, body_materials = body_geometry(extents, axles, radius, z, instance.model)
    wheel, wheel_materials = wheel_geometry(radius, half_width)

    pose = np.asarray(instance.pose, dtype=np.float32)
    body = (apply(body.reshape(-1, 3), pose[:3, :3].T) + pose[:3, 3]).reshape(body.shape)
    surfaces = [body]
    if instance.wheel_poses is None:
        roll = instance.wheel_rotation
        c, s = cos(roll), sin(roll)
        spin = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        for axle_index, axle_x in enumerate(axles):
            steering = instance.steering if axle_index == 0 else 0.0
            c, s = cos(steering), sin(steering)
            steer = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            for side in (1, -1):
                local = apply(wheel, apply(steer, spin).T) + np.float32([axle_x, side * track / 2, z])
                surfaces.append(apply(local, pose[:3, :3].T) + pose[:3, 3])
    else:
        for wheel_pose in np.asarray(instance.wheel_poses, dtype=np.float32):
            surfaces.append(apply(wheel, wheel_pose[:3, :3].T) + wheel_pose[:3, 3])

    body_normals = apply(body_normals.reshape(-1, 3), pose[:3, :3].T).reshape(body_normals.shape)
    if len(surfaces) == 1:
        return body, body_normals, body_materials
    wheels = np.concatenate(surfaces[1:])
    normals = np.cross(wheels[:, 1] - wheels[:, 0], wheels[:, 2] - wheels[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    normals = np.concatenate((body_normals, np.repeat(normals[:, None, :], 3, axis=1)))
    tire = np.where(wheel_materials[:, 0] > 83, 6, 7).astype(np.int8)
    kinds = np.concatenate([body_materials] + [tire] * (len(surfaces) - 1))
    return np.concatenate(surfaces), normals, kinds


def vehicle_triangles(instance: VehicleInstance) -> tuple[np.ndarray, np.ndarray]:
    """Metric geometry shared by the RGB and LiDAR passes."""
    world, _, kinds = _surfaces(instance)
    colors = PALETTE[kinds]
    colors[kinds == 0] = instance.color
    return world, colors


_NEAR = 0.08


@njit(cache=True, inline="always")
def _shade(face, normals, kind, eye, reference, paint, result):
    # Only the original pixels serve as a reflection proxy. Overlapping
    # surfaces cannot alter the light reflected by a later triangle.
    h, w = reference.shape[:2]
    for j in range(3):
        vx, vy, vz = eye[0] - face[j, 0], eye[1] - face[j, 1], eye[2] - face[j, 2]
        length = max(sqrt(vx * vx + vy * vy + vz * vz), 1e-8)
        vx, vy, vz = vx / length, vy / length, vz / length
        nx, ny, nz = normals[j]
        dot = nx * vx + ny * vy + nz * vz
        rx, ry, rz = 2 * dot * nx - vx, 2 * dot * ny - vy, 2 * dot * nz - vz
        if dot < 0:
            nx, ny, nz = -nx, -ny, -nz
        u = int(min(0.995, max(0.005, 0.5 + ry * 0.63 + 0.13 * sin(rx * 6))) * w)
        v = int(min(0.99, max(0.01, 0.385 - rz * 0.48)) * h)
        diffuse = max(0.0, 0.14 * nx - 0.38 * ny + 0.91 * nz)
        shine = max(0.0, 0.14 * rx - 0.38 * ry + 0.91 * rz) ** 60
        fresnel = (1 - abs(dot)) ** 2
        for ch in range(3):
            env = reference[v, u, ch]
            color = float(PALETTE[kind, ch])
            if kind == 0:
                color = (
                    paint[ch] * (0.58 + 0.265 * diffuse + 0.1 * nz)
                    + env * (0.12 + 0.36 * fresnel + 0.08 * diffuse)
                    + 125 * shine
                )
            elif kind == 1:
                color = env * (0.23 + 0.28 * fresnel) + (3, 10, 17)[ch] + 85 * shine
            elif kind == 2:
                color = (9, 10, 15)[ch] + env * (0.085 + 0.22 * fresnel) + 16 * diffuse
            elif kind == 6:
                color = 45 + env * 0.86
            result[j, ch] = min(255.0, max(0.0, color))


@njit(cache=True)
def _vertices(triangles, normals, kinds, eye, reference, paint):
    result = np.empty_like(triangles)
    for i, face in enumerate(triangles):
        _shade(face, normals[i], kinds[i], eye, reference, paint, result[i])
    return result


@njit(cache=True, nogil=True)
def _rasterize(triangles, k, actor_id, image, depth, actor_ids, surface=None):
    h, w = depth.shape
    colors = np.empty((3, 3), np.float32)
    for index, face in enumerate(triangles):
        shaded = False
        a, b, c = face
        ax, ay = k[0, 0] * a[0] / a[2] + k[0, 2], k[1, 1] * a[1] / a[2] + k[1, 2]
        bx, by = k[0, 0] * b[0] / b[2] + k[0, 2], k[1, 1] * b[1] / b[2] + k[1, 2]
        cx, cy = k[0, 0] * c[0] / c[2] + k[0, 2], k[1, 1] * c[1] / c[2] + k[1, 2]
        x0 = max(0, floor(min(ax, bx, cx)))
        x1 = min(w, ceil(max(ax, bx, cx)))
        y0 = max(0, floor(min(ay, by, cy)))
        y1 = min(h, ceil(max(ay, by, cy)))
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-8 or x1 <= x0 or y1 <= y0:
            continue
        for y in range(y0, y1):
            for x in range(x0, x1):
                dx, dy = x + 0.5 - cx, y + 0.5 - cy
                wa = ((by - cy) * dx + (cx - bx) * dy) / det
                wb = ((cy - ay) * dx + (ax - cx) * dy) / det
                n = 1 - wa - wb
                if min(wa, wb, n) < -1e-7:
                    continue
                wa /= a[2]
                wb /= b[2]
                n /= c[2]
                if wa + wb + n <= 0:
                    continue
                z = 1 / (wa + wb + n)
                if z < _NEAR - 1e-7 or z >= depth[y, x]:
                    continue
                # A distant vehicle may have many more triangles than
                # pixels. Evaluate its material once on the first visible
                # fragment, preserving the original order of depth tests.
                if not shaded:
                    if surface is None:
                        colors[:] = face[:, 3:]
                    else:
                        world, normals, kinds, eye, reference, paint = surface
                        _shade(world[index], normals[index], kinds[index], eye, reference, paint, colors)
                    shaded = True
                depth[y, x] = z
                actor_ids[y, x] = actor_id
                for j in range(3):
                    image[y, x, j] = min(
                        255.0, max(0.0, 0.5 + z * (wa * colors[0, j] + wb * colors[1, j] + n * colors[2, j]))
                    )


def _clip_near(triangle_with_colors):
    corners = []
    for a, b in zip(np.roll(triangle_with_colors, 1, axis=0), triangle_with_colors, strict=True):
        a_visible = a[2] >= _NEAR
        b_visible = b[2] >= _NEAR
        if a_visible != b_visible:
            corners.append(a + (b - a) * ((_NEAR - a[2]) / (b[2] - a[2])))
        if b_visible:
            corners.append(b)
    return [np.stack((corners[0], corners[i], corners[i + 1])) for i in range(1, len(corners) - 1)]


def _project(optical, intrinsics, apply=_transform):
    screen = apply(optical, intrinsics.T)
    return screen[..., :2] / screen[..., 2:3]


def _ground_shadow(image, depth, camera, intrinsics, vehicle, apply=_transform):
    pose = np.asarray(vehicle.pose, dtype=np.float32)
    radius, wheel_z = _wheel_support(vehicle)
    if vehicle.wheel_poses is not None and len(vehicle.wheel_poses):
        centers = np.asarray(vehicle.wheel_poses, dtype=np.float32)[:, :3, 3]
        wheel_z = float(apply(centers.mean(axis=0) - pose[:3, 3], pose[:3, 2]))
    ground_z = wheel_z - radius
    span_x, span_y = np.asarray(vehicle.half_extents[:2]) + [0.28, 0.31]
    offset_x, offset_y = 0.16, 0.18
    corners = np.array(
        [
            [offset_x + sx * span_x * 1.16, offset_y + sy * span_y * 1.16, ground_z]
            for sx in (-1, 1)
            for sy in (-1, 1)
        ]
    )
    world = apply(corners, pose[:3, :3].T) + pose[:3, 3]
    local = apply(world - camera[:3, 3], camera[:3, :3])
    if np.any(local[:, 2] <= _NEAR):
        return
    xy = _project(local, intrinsics, apply)
    height, width = depth.shape
    left, right = max(0, floor(xy[:, 0].min())), min(width, ceil(xy[:, 0].max()))
    top, bottom = max(0, floor(xy[:, 1].min())), min(height, ceil(xy[:, 1].max()))
    if left >= right or top >= bottom:
        return
    ray_to_local = apply(apply(np.linalg.inv(intrinsics).T, camera[:3, :3].T), pose[:3, :3])
    eye = apply(camera[:3, 3] - pose[:3, 3], pose[:3, :3])
    _shade_ground(
        image,
        depth,
        left,
        right,
        top,
        bottom,
        ground_z,
        span_x,
        span_y,
        offset_x,
        offset_y,
        ray_to_local,
        eye,
    )


@njit(cache=True)
def _shade_ground(image, depth, left, right, top, bottom, ground_z, span_x, span_y, ox, oy, rays, eye):
    # Shadows only fall on measured depths near the support plane.
    for j in range(top, bottom):
        for i in range(left, right):
            d = depth[j, i]
            if not np.isfinite(d) or d <= _NEAR:
                continue
            x, y = i + 0.5, j + 0.5
            z = (x * rays[0, 2] + y * rays[1, 2] + rays[2, 2]) * d + eye[2]
            close = 1.0 - abs(z - ground_z) / 0.24
            if close <= 0:
                continue
            dx = (x * rays[0, 0] + y * rays[1, 0] + rays[2, 0]) * d + eye[0] - ox
            dy = (x * rays[0, 1] + y * rays[1, 1] + rays[2, 1]) * d + eye[1] - oy
            footprint = (dx / span_x) ** 4 + (dy / span_y) ** 4
            shade = 1.0 - 0.56 * close * min(1.0, max(0.0, (1.16 - footprint) / 0.7))
            for c in range(3):
                image[j, i, c] = round(image[j, i, c] * shade)


def render_vehicles(rgb, depth, camera_to_world, intrinsics, vehicles, *, legacy_projection=False):
    """Return copies of RGB, optical-axis Z and visible int32 actor IDs.

    Camera is OpenCV (+X right, +Y down, +Z forward). RGB is uint8 RGB, K is
    3x3 with pixel centres at half-integers, and depth is metric Z at the same
    pixels. NaN represents unobserved scene
    depth. The actor map is 0 on pixels with no visible vehicle.
    """
    image = np.array(rgb, copy=True)
    zbuffer = np.array(depth, dtype=np.float32, copy=True)
    if zbuffer.shape != image.shape[:2] or image.shape != (*zbuffer.shape, 3):
        raise ValueError("RGB and depth must share an H x W pixel grid")
    actor_ids = np.zeros(zbuffer.shape, dtype=np.int32)
    camera = np.asarray(camera_to_world, dtype=np.float32)
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    position = camera[:3, 3]
    rotation = camera[:3, :3]
    vehicles = tuple(vehicles)
    apply = np.matmul if legacy_projection else _transform
    zbuffer[~np.isfinite(zbuffer)] = np.inf

    for vehicle in vehicles:
        _ground_shadow(image, zbuffer, camera, intrinsics, vehicle, apply)
    for vehicle in vehicles:
        world, normals, kinds = _surfaces(vehicle, apply)
        local = apply(world.reshape(-1, 3) - position, rotation).reshape(world.shape)
        if local[:, :, 2].max() < _NEAR:
            continue
        surface = world, normals, kinds, position, rgb, np.asarray(vehicle.color, np.float32)
        if local[:, :, 2].min() >= _NEAR:
            _rasterize(local, intrinsics, vehicle.actor_id, image, zbuffer, actor_ids, surface)
            continue

        # Intersections with the near plane interpolate the original shaded
        # vertices. Computing the light on a clipped edge would change it.
        visible = local[:, :, 2] >= _NEAR
        complete = visible.all(axis=1)
        vertices = np.concatenate((local, _vertices(*surface)), axis=2)
        triangles = vertices[complete]
        clipped = [
            tri for partial in vertices[visible.any(axis=1) & ~complete] for tri in _clip_near(partial)
        ]
        if clipped:
            triangles = np.concatenate((triangles, clipped))
        _rasterize(triangles, intrinsics, vehicle.actor_id, image, zbuffer, actor_ids)
    zbuffer[~np.isfinite(zbuffer)] = np.nan
    return image, zbuffer, actor_ids
