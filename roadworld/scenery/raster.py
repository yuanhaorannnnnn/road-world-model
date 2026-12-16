"""Two-sided, CPU triangle coverage for the optional RGB backdrop.

All depths here are transient render buffers. The published optical depth and
vehicle masks always come from the reference road, never from this pass.
"""

import math

import numpy as np
from numba import njit

from ..render_worker import allow_parallel, helper


@njit(cache=True, inline="always")
def _span(a, b, c, y, x0, x1):
    # A tall building or a stay cable projects to a very thin, oblique
    # triangle. Bound each scanline before computing fragment coverage.
    low, high = 1.0e18, -1.0e18
    for p, q in ((a, b), (b, c), (c, a)):
        dy = q[1] - p[1]
        if abs(dy) > 1.0e-9 and min(p[1], q[1]) <= y <= max(p[1], q[1]):
            x = p[0] + (y - p[1]) * (q[0] - p[0]) / dy
            low, high = min(low, x), max(high, x)
    if low > high:
        return x0, x1
    return max(x0, math.floor(low - 0.01)), min(x1, math.ceil(high + 0.01))


@njit(cache=True)
def _triangle(a, b, c, zbuffer, ids, uvs, index, clip_plane):
    # xy in pixels, z reciprocal camera depth. UV is already divided by z.
    h, w = zbuffer.shape
    ax, ay = a[0], a[1]
    bx, by = b[0], b[1]
    cx, cy = c[0], c[1]
    x0 = max(0, math.floor(min(ax, bx, cx)))
    x1 = min(w, math.ceil(max(ax, bx, cx)))
    y0 = max(0, math.floor(min(ay, by, cy)))
    y1 = min(h, math.ceil(max(ay, by, cy)))
    area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(area) < 1.0e-9 or x1 <= x0 or y1 <= y0:
        return
    inverse = 1.0 / area
    for y in range(y0, y1):
        left, right = x0, x1
        if x1 - x0 > 22:
            left, right = _span(a, b, c, y + 0.5, x0, x1)
        for x in range(left, right):
            u, v = (x + 0.5) - cx, (y + 0.5) - cy
            p = ((by - cy) * u + (cx - bx) * v) * inverse
            q = ((cy - ay) * u + (ax - cx) * v) * inverse
            r = 1.0 - p - q
            if min(p, q, r) < -1.0e-8:
                continue
            iz = p * a[2] + q * b[2] + r * c[2]
            if iz <= zbuffer[y, x]:
                continue
            if clip_plane[3] > 0:
                # For the reflected view, reject fragments on or below the
                # water plane. The clip test is per fragment, including piers.
                limit = clip_plane[0] * (x + 0.5) + clip_plane[1] * (y + 0.5) + clip_plane[2]
                if iz >= limit - 1.0e-7:
                    continue
            zbuffer[y, x] = iz
            ids[y, x] = index
            uvs[y, x, 0] = (p * a[3] + q * b[3] + r * c[3]) / iz
            uvs[y, x, 1] = (p * a[4] + q * b[4] + r * c[4]) / iz


@njit(cache=True, nogil=True)
def project(vertices, faces, pose, k, w, h, clip_plane):
    camera = np.empty_like(vertices)
    projected = np.empty_like(vertices)
    near = 0.09
    for i in range(len(vertices)):
        a = vertices[i]
        x, y, z = a[0] - pose[0, 3], a[1] - pose[1, 3], a[2] - pose[2, 3]
        for j in range(3):
            camera[i, j] = x * pose[0, j] + y * pose[1, j] + z * pose[2, j]
        camera[i, 3] = a[3]
        camera[i, 4] = a[4]
        if camera[i, 2] >= near:
            iz = 1.0 / camera[i, 2]
            projected[i, 0] = camera[i, 0] * k[0, 0] * iz + k[0, 2]
            projected[i, 1] = camera[i, 1] * k[1, 1] * iz + k[1, 2]
            projected[i, 2] = iz
            projected[i, 3] = iz * a[3]
            projected[i, 4] = iz * a[4]
    zbuffer = np.zeros((h, w), np.float32)
    ids = np.full((h, w), -1, np.int32)
    tex = np.empty((h, w, 2), np.float32)
    clip = np.empty((4, 5), np.float32)
    for i in range(len(faces)):
        face = faces[i]
        ia, ib, ic = face[0], face[1], face[2]
        za, zb, zc = camera[ia, 2], camera[ib, 2], camera[ic, 2]
        if max(za, zb, zc) < near:
            continue
        if min(za, zb, zc) >= near:
            _triangle(projected[ia], projected[ib], projected[ic], zbuffer, ids, tex, i, clip_plane)
            continue
        # Clip in optical coordinates before perspective division.
        size = 0
        for j in range(3):
            a, b = camera[face[(j + 2) % 3]], camera[face[j]]
            if (a[2] >= near) != (b[2] >= near):
                u = (near - a[2]) / (b[2] - a[2])
                for l in range(5):
                    clip[size, l] = a[l] + (b[l] - a[l]) * u
                size += 1
            if b[2] >= near:
                for l in range(5):
                    clip[size, l] = b[l]
                size += 1
        for j in range(size):
            a = clip[j]
            iz = 1.0 / a[2]
            a[0] = a[0] * k[0, 0] * iz + k[0, 2]
            a[1] = a[1] * k[1, 1] * iz + k[1, 2]
            a[2] = iz
            a[3] *= iz
            a[4] *= iz
        for j in range(2, size):
            _triangle(clip[0], clip[j - 1], clip[j], zbuffer, ids, tex, i, clip_plane)
    return ids, zbuffer, tex


@njit(cache=True, nogil=True)
def blockers(vertices, faces, material, transform, size):
    """Maximum height on an oblique plane along the sun direction."""
    projection = np.empty((len(vertices), 3), np.float32)
    for i in range(len(vertices)):
        x, y, z = vertices[i, 0], vertices[i, 1], vertices[i, 2]
        projection[i, 0] = (x + transform[0] * z) * transform[2] + transform[3]
        projection[i, 1] = (y + transform[1] * z) * transform[2] + transform[4]
        projection[i, 2] = z
    heights = np.full((size, size), -100.0, np.float32)
    for i in range(len(faces)):
        a, b, c = projection[faces[i, 0]], projection[faces[i, 1]], projection[faces[i, 2]]
        ax, ay = a[0], a[1]
        bx, by = b[0], b[1]
        cx, cy = c[0], c[1]
        x0 = max(0, math.floor(min(ax, bx, cx)))
        x1 = min(size, math.ceil(max(ax, bx, cx)))
        y0 = max(0, math.floor(min(ay, by, cy)))
        y1 = min(size, math.ceil(max(ay, by, cy)))
        area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(area) < 1.0e-8 or x1 <= x0 or y1 <= y0:
            continue
        inverse = 1.0 / area
        for y in range(y0, y1):
            left, right = x0, x1
            if x1 - x0 > 22:
                left, right = _span(a, b, c, y + 0.5, x0, x1)
            for x in range(left, right):
                u, v = (x + 0.5) - cx, (y + 0.5) - cy
                p = ((by - cy) * u + (cx - bx) * v) * inverse
                q = ((cy - ay) * u + (ax - cx) * v) * inverse
                r = 1.0 - p - q
                if min(p, q, r) >= -1.0e-8:
                    heights[y, x] = max(heights[y, x], p * a[2] + q * b[2] + r * c[2])
    return heights


def shadow_map(mesh, sun, centre, length):
    size = 2048
    scale = size / (length + 74.0)
    transform = np.array(
        [
            -sun[0] / sun[2],
            -sun[1] / sun[2],
            scale,
            size * 0.5 - centre[0] * scale,
            size * 0.5 - centre[1] * scale,
        ]
    )
    depths = blockers(mesh.vertices, mesh.faces, mesh.material, transform, size)
    return transform, depths


def _pass(scene, pose, k, width, height, mirror, *, reflected=False):
    from .light import radiance

    mesh = scene.mesh
    rays = pose[:3, :3] @ np.linalg.inv(k)
    clip = np.zeros(4)
    if reflected:
        clip[:3] = rays[2] / (scene.sea_level - pose[2, 3])
        clip[3] = 1.0
    ids, reciprocal, uv = project(mesh.vertices, mesh.faces, pose, k, width, height, clip)
    if not reflected and scene.sea_level is not None and pose[2, 3] > scene.sea_level + 0.02:
        a, b = scene.sea_faces
        if np.any((ids >= a) & (ids <= b)):
            virtual = pose.copy()
            virtual[2, :] *= -1
            virtual[2, 3] += 2 * scene.sea_level
            w, h = (width + 1) // 2, (height + 1) // 2
            small = np.diag([w / width, h / height, 1.0]) @ k
            mirror = _pass(scene, virtual, small, w, h, mirror, reflected=True)
    rgb = np.empty((height, width, 3), np.uint8)
    args = (
        ids,
        reciprocal,
        uv,
        mesh.material,
        scene.normals,
        scene.sun,
        scene.half_width,
        scene.chart,
        scene.depths,
        scene.sky,
        scene.noise,
        pose[:3, 3],
        rays,
        mirror,
        rgb,
    )
    if allow_parallel():
        future = helper.submit(radiance, *args, 1, 2)
        radiance(*args, 0, 2)
        future.result()
    else:
        radiance(*args, 0, 1)
    return rgb


def render(scene, pose, k, width, height, *, quality=1):
    """Rasterize an optical camera, optionally supersampling the poster."""
    if type(quality) is not int or not 1 <= quality <= 3:
        raise ValueError("unsupported scenery sample count")
    if quality > 1:
        k = np.diag([quality, quality, 1.0]) @ k
    rgb = _pass(
        scene,
        np.asarray(pose, dtype=float),
        k,
        width * quality,
        height * quality,
        np.empty((0, 0, 3), np.uint8),
    )
    if quality == 1:
        return rgb
    import cv2

    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
