"""Insert physical vehicles in a calibrated RGB and optical-depth image."""

from dataclasses import dataclass
from math import ceil, cos, floor, sin

import numpy as np

from .composite_mesh import GLASS, PAINT, body_geometry, wheel_geometry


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


def vehicle_triangles(instance: VehicleInstance) -> tuple[np.ndarray, np.ndarray]:
    """Return metric world triangles and their RGB face materials for one body."""
    length, width, height = extents = tuple(instance.half_extents)
    wheelbase = instance.wheelbase if instance.wheelbase is not None else length * 1.28
    radius = instance.wheel_radius if instance.wheel_radius is not None else height * .50
    half_width = instance.wheel_half_width if instance.wheel_half_width is not None else min(.14, width * .18)
    track = instance.track_width if instance.track_width is not None else 2 * (width - half_width)
    z = instance.wheel_center_z if instance.wheel_center_z is not None else radius - height
    axles = (instance.axle_midpoint_x + wheelbase / 2, instance.axle_midpoint_x - wheelbase / 2)
    body, body_materials = body_geometry(extents, axles, radius, z)
    wheel, wheel_materials = wheel_geometry(radius, half_width)

    pose = np.asarray(instance.pose, dtype=np.float32)
    body = body @ pose[:3, :3].T + pose[:3, 3]
    surfaces = [body]
    materials = [body_materials]
    if instance.wheel_poses is None:
        roll = instance.wheel_rotation
        c, s = cos(roll), sin(roll)
        spin = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        for axle_index, axle_x in enumerate(axles):
            steering = instance.steering if axle_index == 0 else 0.0
            c, s = cos(steering), sin(steering)
            steer = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            for side in (1, -1):
                local = wheel @ (steer @ spin).T + np.float32([axle_x, side * track / 2, z])
                surfaces.append(local @ pose[:3, :3].T + pose[:3, 3])
                materials.append(wheel_materials)
    else:
        for wheel_pose in np.asarray(instance.wheel_poses, dtype=np.float32):
            surfaces.append(wheel @ wheel_pose[:3, :3].T + wheel_pose[:3, 3])
            materials.append(wheel_materials)
    colors = np.concatenate(materials)
    colors[np.all(colors == PAINT, axis=1)] = instance.color
    return np.concatenate(surfaces), colors


_NEAR = 0.08
_LIGHT = np.float32([-.33, -.24, .915])


def _shade(triangles, colors, camera_origin, sky):
    if not len(triangles):
        return np.empty_like(triangles)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    view = camera_origin - triangles
    view /= np.maximum(np.linalg.norm(view, axis=2, keepdims=True), 1e-6)
    incidence = np.maximum((normal[:, None, :] * view).sum(axis=2), 0.0)
    diffuse = np.maximum(normal @ _LIGHT, 0.0)[:, None]
    elevation = triangles[:, :, 2] - triangles[:, :, 2].min()
    elevation /= max(float(elevation.max()), .1)
    intensity = .59 + .27 * diffuse + .115 * elevation
    fresnel = (1 - incidence)**2
    tint = (0.025 + 0.135 * fresnel)[:, :, None] * sky
    reflection = 2 * incidence[:, :, None] * normal[:, None, :] - view
    sky_amount = np.clip(.18 + .54 * reflection[:, :, 2] + .18 * elevation, .06, .90)
    painted = colors[:, None, :] * intensity[:, :, None] + tint
    glass = np.all(colors == GLASS, axis=1)
    painted[glass] = (colors[glass, None, :] * .51
                      + sky_amount[glass, :, None] * sky * .62
                      + (10 * fresnel[glass])[:, :, None])
    return np.clip(painted, 0, 255).astype(np.float32)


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


def _rasterize(projected, z, color, actor_id, rgb, depth, actor_ids):
    u, v = projected.T - 0.5
    h, w = depth.shape
    left, right = max(0, ceil(min(u))), min(w - 1, floor(max(u)))
    top, bottom = max(0, ceil(min(v))), min(h - 1, floor(max(v)))
    if left > right or top > bottom:
        return
    denominator = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
    if abs(denominator) < 1e-6:
        return
    x = np.arange(left, right + 1, dtype=np.float32)[None, :] - u[2]
    y = np.arange(top, bottom + 1, dtype=np.float32)[:, None] - v[2]
    a = ((v[1] - v[2]) * x + (u[2] - u[1]) * y) / denominator
    b = ((v[2] - v[0]) * x + (u[0] - u[2]) * y) / denominator
    c = 1.0 - a - b
    inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
    if not inside.any():
        return
    weights = np.column_stack((a[inside] / z[0], b[inside] / z[1], c[inside] / z[2]))
    fragment = 1.0 / weights.sum(axis=1)
    region = np.s_[top:bottom + 1, left:right + 1]
    prior_depth = depth[region][inside]
    passes = (~np.isfinite(prior_depth)) | (prior_depth <= 0) | (fragment < prior_depth)
    if not passes.any():
        return
    inside[inside] = passes
    depth[region][inside] = fragment[passes]
    rgb[region][inside] = np.round((weights[passes] @ color) * fragment[passes, None])
    actor_ids[region][inside] = actor_id


def _ground_shadow(image, depth, camera, intrinsics, vehicle):
    pose = np.asarray(vehicle.pose, dtype=np.float32)
    _, _, h = vehicle.half_extents
    radius = vehicle.wheel_radius if vehicle.wheel_radius is not None else h * .50
    wheel_z = vehicle.wheel_center_z if vehicle.wheel_center_z is not None else radius - h
    if vehicle.wheel_poses is not None:
        centers = np.asarray(vehicle.wheel_poses, dtype=np.float32)[:, :3, 3]
        wheel_z = float((centers.mean(axis=0) - pose[:3, 3]) @ pose[:3, 2])
    ground_z = wheel_z - radius
    span_x, span_y = np.asarray(vehicle.half_extents[:2]) + [.28, .31]
    offset_x, offset_y = .16, .18
    corners = np.array([
        [offset_x + sx * span_x * 1.16, offset_y + sy * span_y * 1.16, ground_z]
        for sx in (-1, 1) for sy in (-1, 1)
    ])
    world = corners @ pose[:3, :3].T + pose[:3, 3]
    local = (world - camera[:3, 3]) @ camera[:3, :3]
    if np.any(local[:, 2] <= _NEAR):
        return
    screen = local @ intrinsics.T
    xy = screen[:, :2] / screen[:, 2:3]
    height, width = depth.shape
    left, right = max(0, floor(xy[:, 0].min())), min(width, ceil(xy[:, 0].max()))
    top, bottom = max(0, floor(xy[:, 1].min())), min(height, ceil(xy[:, 1].max()))
    if left >= right or top >= bottom:
        return
    z = depth[top:bottom, left:right]
    ys, xs = np.nonzero(np.isfinite(z) & (z > _NEAR))
    if not ys.size:
        return
    pixels = np.column_stack((xs + left + 0.5, ys + top + 0.5, np.ones_like(xs))).astype(np.float32)
    optical = (pixels @ np.linalg.inv(intrinsics).T) * z[ys, xs, None]
    local_to_box = camera[:3, :3].T @ pose[:3, :3]
    local = optical @ local_to_box + (camera[:3, 3] - pose[:3, 3]) @ pose[:3, :3]
    # Only measured scene depths near the tire support plane receive the shadow.
    close = np.clip(1 - np.abs(local[:, 2] - ground_z) / .24, 0, 1)
    footprint = ((local[:, 0] - offset_x) / span_x)**4 + ((local[:, 1] - offset_y) / span_y)**4
    shade = 1.0 - .43 * close * np.clip((1.16 - footprint) / .70, 0, 1)
    image[top + ys, left + xs] = np.round(image[top + ys, left + xs] * shade[:, None])


def render_vehicles(rgb, depth, camera_to_world, intrinsics, vehicles):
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
    sky_band = image[:max(1, image.shape[0] // 6), :]
    sky = np.maximum(np.mean(sky_band, axis=(0, 1)), (110, 127, 145)).astype(np.float32)
    for vehicle in vehicles:
        _ground_shadow(image, zbuffer, camera, intrinsics, vehicle)
    for vehicle in vehicles:
        world, materials = vehicle_triangles(vehicle)
        local = (world - position) @ rotation
        survives = (local[:, :, 2] >= _NEAR).any(axis=1)
        normal = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
        # Also retain geometric silhouettes whose first vertex is behind the near plane.
        survives &= (normal * local[:, 0]).sum(axis=1) <= 0
        local = local[survives]
        colors = _shade(world[survives], materials[survives], position, sky)
        wholly_visible = (local[:, :, 2] >= _NEAR).all(axis=1)
        whole = local[wholly_visible]
        pixels = whole @ intrinsics.T
        pixels = pixels[:, :, :2] / pixels[:, :, 2:3]
        for projected, triangle, color in zip(pixels, whole, colors[wholly_visible], strict=True):
            _rasterize(projected, triangle[:, 2], color, vehicle.actor_id, image, zbuffer, actor_ids)
        for partially_clipped, color in zip(local[~wholly_visible], colors[~wholly_visible], strict=True):
            for triangle in _clip_near(np.column_stack((partially_clipped, color))):
                projected = triangle[:, :3] @ intrinsics.T
                projected = projected[:, :2] / projected[:, 2:3]
                _rasterize(projected, triangle[:, 2], triangle[:, 3:], vehicle.actor_id, image, zbuffer, actor_ids)
    return image, zbuffer, actor_ids
