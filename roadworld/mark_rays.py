"""Reproject saved lane pixels onto the actual contact triangles.

This checks a calibration + pixel + mesh tuple, not the annotation in the
photograph or the absolute position of the camera. The registered axle
experiment used the first supported downward crossing of a height grid.
Its exported vertices are float32. Compare that result with the mesh ray
using the same numeric allowance as the contact-height serialization check.
"""

import json
import math

import numpy as np

from .alignment import intersect


def registered_cameras(world, registration):
    rig = json.loads(world.read_asset(world.manifest["calibration"]).read())
    sensor = world.manifest["rgb"]["source_camera_id"]
    candidates = [camera for camera in rig["cameras"] if camera["id"] == sensor]
    if len(candidates) != 1:
        raise ValueError("expected one registered optical camera")
    camera = candidates[0]
    frames = {}
    for key, digest in registration["frames_sha256"].items():
        i = int(key)
        if str(i) != key or not 0 <= i < len(camera["world_from_camera"]):
            raise ValueError("invalid registered camera frame")
        frames[key] = dict(
            image_sha256=digest,
            K=camera["K"],
            distortion_k1_k2_p1_p2_k3=camera["distortion_k1_k2_p1_p2_k3"],
            size=[camera["width"], camera["height"]],
            world_from_camera=camera["world_from_camera"][i],
        )
    return frames


def reproduce(vertices, faces, frames, samples, *, grid=False):
    differences = []
    seen = set()
    for sample in samples:
        frame = str(sample["frame"])
        camera = frames[frame]
        if "group" in camera and sample["group"] != camera["group"]:
            raise ValueError("pixel and exposure group differ")
        size = camera["size"]
        if len(size) != 2 or any(type(k) is not int or k <= 0 for k in size):
            raise ValueError("invalid native image size")
        point = intersect(vertices, faces, camera, sample["uv"])
        key = frame, tuple(sample["uv"])
        if key in seen:
            raise ValueError("repeated lane pixel in one exposure")
        seen.add(key)
        expected = sample["xyz_m"]
        if (point is None) != (expected is None):
            raise ValueError("pixel support disagrees with contact triangles")
        if point is not None:
            error = math.dist(point, expected)
            if not error <= (1e-4 if grid else 1e-7):
                raise ValueError("lane pixel ray does not reproduce the saved position")
            differences.append(error)
    return dict(
        rows=len(samples),
        supported=len(differences),
        unsupported=len(samples) - len(differences),
        max_numeric_difference_m=max(differences, default=None),
    )


def check_world_pixels(world, frames, samples, *, grid=False):
    with np.load(world.read_asset(world.manifest["contact"]["mesh"]), allow_pickle=False) as mesh:
        return reproduce(mesh["vertices"], mesh["triangles"], frames, samples, grid=grid)
