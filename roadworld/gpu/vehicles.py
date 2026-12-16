"""Bind the same body and wheel geometry used by LiDAR, once per design."""

from collections import OrderedDict
import math

import numpy as np

from ..composite import wheel_layout
from ..composite_mesh import body_geometry, wheel_geometry
from . import driver

# Accessed only from inside the shared camera transaction.
_parts = OrderedDict()
_EMPTY = np.empty(0, np.int32)


def _part(device, key):
    if key in _parts:
        _parts.move_to_end(key)
        return _parts[key]
    if key[0] == "body":
        v, normals, kinds = body_geometry(*key[1:])
    else:
        v, paint = wheel_geometry(*key[1:])
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        normals = np.repeat(n[:, None, :], 3, axis=1)
        kinds = np.where(paint[:, 0] > 83, 6, 7)
    packed = np.empty((len(v), 3, 7), np.float32)
    packed[:, :, :3] = v
    packed[:, :, 3:6] = normals
    packed[:, :, 6] = kinds[:, None]
    code = device.upload(packed.reshape(-1, 7), _EMPTY)
    _parts[key] = code
    return code


def _wheels(vehicle, pose, axles, track, z):
    if vehicle.wheel_poses is not None:
        return np.asarray(vehicle.wheel_poses, dtype=float)
    r = vehicle.wheel_rotation
    c, s = math.cos(r), math.sin(r)
    spin = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    matrices = np.repeat(pose[None], 4, axis=0)
    for axis, x in enumerate(axles):
        steering = vehicle.steering if axis == 0 else 0.0
        c, s = math.cos(steering), math.sin(steering)
        rot = pose[:3, :3] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ spin
        for i, side in enumerate((1, -1)):
            transform = matrices[2 * axis + i]
            transform[:3, :3] = rot
            transform[:3, 3] += pose[:3, :3] @ [x, side * track / 2, z]
    return matrices


@driver.on_device
def overlay(background, occlusion, pose, k, items):
    """Recompose a lossless common-camera archive using the task's render pass."""
    h, w = occlusion.shape
    with driver.transaction() as (device, _):
        device.begin(w, h, k, pose, np.linalg.inv(pose))
        device.provided(background, occlusion, np.isfinite(occlusion).astype(np.float32))
        draw(device, items, pose, k)
        return device.diagnostic(True)


def draw(device, items, view, K):
    """Hardware visibility followed by device-local shading and occlusion."""
    ids = np.empty(len(items), np.int32)
    shading = np.empty((len(items), 18), np.float32)
    inv = np.linalg.inv(K)
    camera_rays = inv.T @ view[:3, :3].T
    meshes = []
    frames = []
    for i, item in enumerate(items):
        pose = np.asarray(item.pose, dtype=float)
        extents = tuple(item.half_extents)
        axles, radius, half, z, track = wheel_layout(item)
        wheels = _wheels(item, pose, axles, track, z)
        body = _part(device, ("body", extents, axles, radius, z, item.model))
        meshes.append((body, i))
        frames.append(pose)
        if len(wheels):
            wheel = _part(device, ("wheel", radius, half))
            meshes.extend([(wheel, i)] * len(wheels))
            frames.extend(wheels)
        ids[i] = item.actor_id
        data = shading[i]
        data[:3] = item.color
        data[3:6] = (view[:3, 3] - pose[:3, 3]) @ pose[:3, :3]
        data[6:15] = (camera_rays @ pose[:3, :3]).ravel()
        if item.wheel_poses is not None and len(wheels):
            z = float((wheels[:, :3, 3].mean(axis=0) - pose[:3, 3]) @ pose[:3, 2])
        data[15:] = z - radius, extents[0] + 0.28, extents[1] + 0.31
    device.actors(
        ids,
        shading,
        np.asarray(meshes, np.int32).reshape(-1, 2),
        np.asarray(frames, np.float32).reshape(-1, 4, 4),
    )
    # Only evict after the entire draw, including repeated models.
    while len(_parts) > 96:
        _, key = _parts.popitem(last=False)
        device.drop(key)
