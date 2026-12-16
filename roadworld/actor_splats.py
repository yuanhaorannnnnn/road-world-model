"""Rigid 3D Gaussian objects. Object pose is supplied independently for every time sample.

The fixed tangent ellipses live in a box-centred metric frame. Perspective
projection and front-to-back compositing run on the CPU. Only the colour and
opacity of each measured anchor are learned, not motion or object geometry.
"""

from dataclasses import dataclass
import math
from numba import njit
import numpy as np
from .actor_projection import Colours

MAX_POINTS = 24000
METHOD = "roadworld.rigid-splat.v1"


@dataclass(frozen=True)
class ObjectModel:
    size: np.ndarray
    xyz: np.ndarray
    covariance: np.ndarray
    rgba: np.ndarray
    guide: Colours | None = None

    def validate(self):
        count = len(self.xyz)
        if not 1 <= count <= MAX_POINTS:
            raise ValueError("invalid object Gaussian count")
        for array, shape in (
            (self.size, (3,)),
            (self.xyz, (count, 3)),
            (self.covariance, (count, 3, 3)),
            (self.rgba, (count, 4)),
        ):
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("invalid Gaussian array")
        if (self.size < 0.5).any() or (self.size > 12).any() or (np.abs(self.xyz) > self.size * 0.8).any():
            raise ValueError("object geometry outside local metric box")
        if (self.rgba < 0).any() or (self.rgba > 1).any():
            raise ValueError("invalid opacity or colour")
        cov = self.covariance
        if not np.allclose(cov, cov.transpose(0, 2, 1), atol=1.0e-8):
            raise ValueError("expected symmetric covariance")
        values = np.linalg.eigvalsh(cov)
        if (values < 1.0e-8).any() or (values > 0.3).any():
            raise ValueError("invalid object scales")
        return self

    def save(self, path):
        self.validate()
        with open(path, "xb") as stream:
            numeric = {k: v for k, v in vars(self).items() if k != "guide"}
            if self.guide:
                numeric.update({"source_" + k: v for k, v in vars(self.guide.validate()).items()})
            np.savez_compressed(stream, **numeric)

    @classmethod
    def read(cls, source):
        with np.load(source, allow_pickle=False) as d:
            expected = set(cls.__annotations__) - {"guide"}
            atlas = {"source_" + k for k in Colours.__annotations__}
            keys = set(d.files)
            if keys not in (expected, expected | atlas) or len(keys) != len(d.files):
                raise ValueError("unknown object data")
            guide = (
                Colours(**{k: d["source_" + k] for k in Colours.__annotations__}).validate()
                if keys & atlas
                else None
            )
            return cls(**{key: d[key] for key in expected}, guide=guide).validate()


def initialise(size, xyz, normals=None, *, budget=6000, seed=17):
    from scipy.spatial import cKDTree

    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("expected finite object points")
    if not 16 <= budget <= MAX_POINTS:
        raise ValueError("object budget outside supported range")
    # Merge coincident returns before estimating tangent frames and spacings.
    _, rows = np.unique(np.round(points / 0.01).astype(np.int64), axis=0, return_index=True)
    if len(rows) < 16:
        raise ValueError("not enough distinct object returns")
    if len(rows) > budget:
        rows = np.random.default_rng(seed).choice(rows, size=budget, replace=False)
    p = points[rows]
    distance, indices = cKDTree(p).query(p, k=12, workers=1)
    if normals is None:
        local = p[indices]
        local = local - local.mean(axis=1, keepdims=True)
        normal = np.linalg.eigh(local.transpose(0, 2, 1) @ local)[1][:, :, 0]
    else:
        normal = np.asarray(normals, dtype=np.float64)[rows]
    norm = np.linalg.norm(normal, axis=1)
    if normal.shape != p.shape or np.any(norm < 1e-8):
        raise ValueError("invalid local normals")
    unit = normal / norm[:, None]
    sigma = np.clip(distance[:, 5] * 0.54, 0.012, 0.18)
    cov = (np.eye(3)[None] - (1 - 0.26**2) * unit[:, :, None] * unit[:, None, :]) * sigma[:, None, None] ** 2
    rgba = np.full((len(p), 4), 0.5, dtype=np.float32)
    rgba[:, 3] = 0.64
    return ObjectModel(
        np.array(size, dtype=np.float32), p.astype(np.float32), cov.astype(np.float32), rgba
    ).validate()


@dataclass(frozen=True)
class Projection:
    height: int
    width: int
    capacity: int
    pixels: np.ndarray
    indices: np.ndarray
    kernel: np.ndarray

    def draw(self, rgba):
        out, _ = _blend(self.height * self.width, self.pixels, self.indices, self.kernel, rgba, False)
        return out.reshape(self.height, self.width, 4)

    def loss(self, rgba, target):
        n = self.width * self.height
        image, before = _blend(n, self.pixels, self.indices, self.kernel, rgba, True)
        return _loss(self.pixels, self.indices, self.kernel, rgba, image, before, target.reshape(n, 5))


@njit(cache=True)
def _fragments(means, conic, bounds, order, width, capacity):
    # A monotonically increasing depth order per footprint is also an
    # increasing depth order for every pixel. No dense N x H x W volume.
    ids = np.empty(capacity, np.int32)
    positions = np.empty(capacity, np.int32)
    weights = np.empty(capacity, np.float32)
    at = 0
    for i in order:
        a, b, c = conic[i]
        u, v = means[i]
        x0, y0, x1, y1 = bounds[i]
        for y in range(y0, y1):
            dy = y + 0.5 - v
            for x in range(x0, x1):
                dx = x + 0.5 - u
                d = a * dx * dx + 2 * b * dx * dy + c * dy * dy
                if d > 9.0:
                    continue
                ids[at] = i
                positions[at] = y * width + x
                weights[at] = math.exp(-0.5 * d)
                at += 1
    return positions[:at], ids[:at], weights[:at]


def project(model, camera_from_object, K, shape, *, size=None, max_samples=6_000_000):
    height, width = shape
    if not 1 <= height <= 4096 or not 1 <= width <= 4096:
        raise ValueError("invalid object image size")
    affine = np.asarray(camera_from_object, dtype=np.float64)
    intrinsic = np.asarray(K, dtype=np.float64)
    basis = affine[:3, :3]
    if size is not None:
        basis = basis * (np.asarray(size) / model.size)[None, :]
    xyz = model.xyz @ basis.T + affine[:3, 3]
    depth = xyz[:, 2]
    uvw = xyz @ intrinsic.T
    z = np.maximum(depth, 0.05)
    uv = uvw[:, :2] / z[:, None]
    jac = (intrinsic[:2][None] - uv[:, :, None] * intrinsic[2][None, None, :]) / z[:, None, None]
    j = jac @ basis
    cov = (j @ model.covariance @ j.transpose(0, 2, 1)) + 0.25 * np.eye(2)[None]
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2
    inverse = np.column_stack((cov[:, 1, 1], -cov[:, 0, 1], cov[:, 0, 0])) / det[:, None]
    radius = 3 * np.sqrt(cov.diagonal(axis1=1, axis2=2))
    rect = np.array([width, height])
    low = np.floor(np.clip(uv - radius, 0, rect)).astype(np.int32)
    high = np.ceil(np.clip(uv + radius, 0, rect)).astype(np.int32)
    area = np.prod(high - low, axis=1, dtype=np.int64)
    order = np.argsort(depth, kind="stable")
    order = order[(area[order] > 0) & (depth[order] > 0.05)]
    capacity = int(area[order].sum())
    if capacity > max_samples:
        raise ValueError("object projection exceeds the fragment budget")
    return Projection(
        height,
        width,
        capacity,
        *_fragments(uv, inverse, np.column_stack((low, high)), order, width, capacity),
    )


@njit(cache=True)
def _blend(pixels, position, ids, kernel, rgba, record):
    out = np.zeros((pixels, 4), np.float32)
    transmittance = np.empty(len(ids) if record else 0, np.float32)
    for i in range(len(ids)):
        p = position[i]
        g = ids[i]
        alpha = kernel[i] * rgba[g, 3]
        t = 1.0 - out[p, 3]
        if record:
            transmittance[i] = t
        w = t * alpha
        for channel in range(3):
            out[p, channel] += w * rgba[g, channel]
        out[p, 3] += w
    return out, transmittance


@njit(cache=True)
def _loss(position, ids, kernel, rgba, image, before, target):
    # In reverse depth order the accumulated suffix is the colour/opacity
    # that would be revealed by reducing this layer's opacity.
    grad = np.zeros_like(rgba)
    suffix = np.zeros_like(image)
    error = 0.0
    weight = 0.0
    for p in range(len(image)):
        valid = target[p, 4]
        if not valid:
            continue
        weight += valid * target[p, 3]
        for c in range(4):
            difference = image[p, c] - target[p, c]
            error += 0.5 * valid * difference * difference
    weight = max(weight, 1.0)
    for i in range(len(ids) - 1, -1, -1):
        p = position[i]
        if not target[p, 4]:
            continue
        g = ids[i]
        alpha = kernel[i] * rgba[g, 3]
        t = before[i] * target[p, 4] / weight
        for c in range(4):
            d = t * (image[p, c] - target[p, c])
            color = 1.0 if c == 3 else rgba[g, c]
            if c < 3:
                grad[g, c] += d * alpha
            grad[g, 3] += d * kernel[i] * (color - suffix[p, c])
            suffix[p, c] = alpha * color + (1.0 - alpha) * suffix[p, c]
    return error / weight, grad


def skin(image, ids, camera, K, actor, model):
    """Apply a measured surface *within* the existing visible shell only."""
    rows, cols = np.nonzero(ids == actor.actor_id)
    count = len(rows)
    stats = dict(visible_pixels=count, appearance_weight=0.0, status="occluded")
    if not count:
        return stats
    # Retain the original camera rays with a translated principal point.
    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(cols.min()), int(cols.max()) + 1
    intrinsics = np.array(K, dtype=np.float64, copy=True)
    intrinsics[:2, 2] -= [left, top]
    transform = np.linalg.inv(camera) @ actor.pose
    try:
        footprint = project(
            model,
            transform,
            intrinsics,
            (bottom - top, right - left),
            size=np.asarray(actor.half_extents) * 2,
        )
    except ValueError:
        stats["status"] = "shell_only_budget"
        return stats
    projected = footprint.draw(model.rgba)
    if model.guide:
        affine = transform.copy()
        affine[:3, :3] *= np.asarray(actor.half_extents)[None, :] * 2 / model.size[None, :]
        projected, coverage = model.guide.apply(model, footprint, affine, intrinsics, projected)
        stats.update(coverage)
        projected = projected * coverage["bearing_weight"]
    field = projected[rows - top, cols - left]
    alpha = np.clip(field[:, 3:], 0, 1)
    out = image[rows, cols].astype(np.float32) * (1 - alpha) + 255 * field[:, :3]
    image[rows, cols] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    stats.update(appearance_weight=float(alpha.mean()), status="layered" if alpha.max() > 0 else "shell_only")
    return stats
