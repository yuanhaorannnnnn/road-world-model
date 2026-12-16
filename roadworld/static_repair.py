"""Offline colour repair on immutable primary optical depths, with per-pixel audit.

No target image or target semantic label enters the predictor. All pixel fields
are sparse in row-major mask order. The original projective blend is reconstructed
independently so callers can reject any change to support, visibility or weighting.
"""

from dataclasses import dataclass
import re

import numpy as np

from .appearance import STATIC, select_views
from .camera import _rigid_transform
from .parallax import MAX_COST

REASONS = {0: "repaired", 1: "no_primary_depth", 2: "no_visible_static_sample"}
RISKS = {
    1: "single_capture",
    2: "colour_disagreement",
    4: "nearest_fallback",
    8: "alternate_camera",
    16: "mesh_support",
}


def probe_mask(height, width):
    """Two fixed rectangles, independent of scene texture and visibility."""
    mask = np.zeros((height, width), bool)
    mask[height // 2 : 3 * height // 4, 3 * width // 8 : 5 * width // 8] = True
    mask[height // 8 : height // 4, width // 8 : width // 4] = True
    return mask


@dataclass(frozen=True)
class Repair:
    flat: np.ndarray
    reason: np.ndarray
    rgb: np.ndarray
    projected: np.ndarray
    nearest: np.ndarray
    indices: np.ndarray
    contributors: np.ndarray
    interpolated: np.ndarray
    uv: np.ndarray
    weights: np.ndarray
    dz_m: np.ndarray
    spread: np.ndarray
    confidence: np.ndarray
    risk: np.ndarray

    @property
    def supported(self):
        return self.reason == 0


def _empty(flat, indices):
    n, slots = len(flat), len(indices)
    return Repair(
        flat,
        np.ones(n, np.uint8),
        np.zeros((n, 3), np.uint8),
        np.zeros((n, 3), np.uint8),
        np.zeros((n, 3), np.uint8),
        indices,
        np.zeros(n, np.uint8),
        np.zeros(n, np.uint8),
        np.full((n, slots, 2), np.nan),
        np.zeros((n, slots)),
        np.full((n, slots), np.nan, np.float32),
        np.zeros(n, np.float32),
        np.zeros(n, np.float32),
        np.zeros(n, np.uint8),
    )


def _capture(value):
    value = str(value)
    return str(int(value)) if value.isascii() and value.isdigit() else value


def _check_views(camera, capture_id, image_sha256):
    """A different sensor at the target time is also held out."""
    if not capture_id or not re.fullmatch("[0-9a-f]{64}", image_sha256):
        raise ValueError("missing target capture or image digest")
    groups, images, exposures = {}, set(), set()
    for i, view in enumerate(camera.views):
        capture = _capture(view.get("capture_id", view["frame"]))
        digest = view["source_sha256"]["image"]
        if not capture or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("missing source capture or image digest")
        if capture == _capture(capture_id) or digest == image_sha256:
            raise ValueError("target capture or image reused in appearance")
        key = capture, camera.groups[i]
        if key in exposures or digest in images:
            raise ValueError("duplicate source exposure or duplicate image")
        exposures.add(key)
        images.add(digest)
        groups[i] = capture
    return groups


def _sample(camera, i, uv, projected_z):
    """Bilinear colour only when *all four* texels pass the original visibility gate."""
    height, width = camera.views[i]["height"], camera.layers.shape[2]
    if type(height) is not int or not 0 < height <= camera.layers.shape[1]:
        raise ValueError("source height exceeds calibrated storage")
    u, v = uv.T
    inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
    x, y = np.where(inside[:, None], uv, 0).astype(int).T

    def test(x, y):
        z = camera.depths[i, y, x].astype(float)
        delta = abs(z - projected_z)
        # Same tolerance as appearance._project (0.24 m support + two-pixel footprint).
        tol = 0.24 + z * (2.0 / width)
        ok = (camera.layers[i, y, x] == STATIC) & np.isfinite(z) & (z > 0) & (delta <= tol)
        return ok, delta, tol

    valid, delta, tol = test(x, y)
    valid &= inside
    nearest = np.zeros((len(u), 3), float)
    nearest[valid] = camera.pixels[i, y[valid], x[valid]]
    x0, y0 = np.floor(np.where(valid[:, None], uv - 0.5, 0)).astype(int).T
    good = valid & (x0 + 1 < width) & (y0 + 1 < height) & (x0 >= 0) & (y0 >= 0)
    tx, ty = u - x0 - 0.5, v - y0 - 0.5
    blend = np.zeros_like(nearest)
    for dx, wx in ((0, 1 - tx), (1, tx)):
        for dy, wy in ((0, 1 - ty), (1, ty)):
            cx, cy = np.where(good, x0 + dx, 0), np.where(good, y0 + dy, 0)
            good &= test(cx, cy)[0]
            blend[good] += (wx[good] * wy[good])[:, None] * camera.pixels[i, cy[good], cx[good]]
    blend[~good] = nearest[~good]
    return valid, good, nearest, blend, delta, tol


def _chunk(camera, result, rows, depth, mesh, captures, main, transforms, base_weights):
    """Reproduce the ordered native projection before changing the sample kernel."""
    y, x = np.divmod(result.flat[rows], camera.width)
    x, y = x + 0.5, y + 0.5
    z = depth[rows].astype(float)
    raw = np.zeros((len(rows), 3))
    smooth = np.zeros_like(raw)
    lo, hi = np.full_like(raw, 255), np.zeros_like(raw)
    total, base = np.zeros(len(rows)), np.zeros(len(rows))
    capture_masks = {}
    primary = np.zeros(len(rows), bool)
    for slot, i in enumerate(result.indices):
        if slot == main:
            primary = total > 0
        u, v, d = [a * x + b * y + c + (1 / z) * t for a, b, c, t in transforms[slot]]
        uv = np.divide(
            np.column_stack((u, v)), d[:, None], out=np.full((len(rows), 2), -1.0), where=d[:, None] >= 1e-6
        )
        valid, good, nearest, blend, dz, tol = _sample(camera, i, uv, z * d)
        valid &= ~primary
        good &= valid
        if not valid.any():
            continue
        dest = rows[valid]
        bit = np.uint8(1 << slot)
        result.contributors[dest] |= bit
        result.interpolated[rows[good]] |= bit
        result.uv[dest, slot] = uv[valid]
        result.dz_m[dest, slot] = dz[valid]
        capture_masks.setdefault(captures[i], np.zeros(len(rows), bool))[valid] = True
        if slot >= main:
            result.risk[dest] |= 8
        first = valid & (total == 0)
        result.nearest[rows[first]] = nearest[first]
        w = base_weights[slot] / (1 + 4 * (dz[valid] / tol[valid]) ** 2)
        result.weights[dest, slot] = w
        total[valid] += w
        base[valid] += base_weights[slot]
        raw[valid] += w[:, None] * nearest[valid]
        smooth[valid] += w[:, None] * blend[valid]
        lo[valid] = np.minimum(lo[valid], nearest[valid])
        hi[valid] = np.maximum(hi[valid], nearest[valid])

    result.reason[rows] = 2
    ok = total > 0
    if not ok.any():
        return
    dest = rows[ok]
    result.reason[dest] = 0
    result.projected[dest] = np.rint(raw[ok] / total[ok, None]).astype(np.uint8)
    result.rgb[dest] = np.rint(smooth[ok] / total[ok, None]).astype(np.uint8)
    n = np.sum(list(capture_masks.values()), axis=0)[ok]
    gap = (hi[ok] - lo[ok]).mean(axis=1)
    result.spread[dest] = gap
    # A review heuristic, never an accuracy estimate or a probability.
    result.confidence[dest] = (n / (n + 1)) * (total[ok] / base[ok]) / (1 + (gap / MAX_COST) ** 2)
    result.risk[dest[n == 1]] |= 1
    result.risk[dest[gap > MAX_COST]] |= 2
    result.risk[dest[result.contributors[dest] != result.interpolated[dest]]] |= 4
    result.risk[dest[mesh[dest]]] |= 16


def repair_static(
    camera, pose, depth_z_m, mask, *, capture_id, image_sha256, mesh_mask=None, shift_left_m=0.0
):
    """Repair a rectified mask from calibrated sources and primary optical Z only.

    The caller owns the geometry split and must exclude visual-only depth.
    Shift changes lookup only, with identical target Z, view order and distance weights.
    """
    shape = (camera.height, camera.width)
    if (
        mask.shape != shape
        or mask.dtype != bool
        or not mask.any()
        or depth_z_m.shape != shape
        or depth_z_m.dtype.kind != "f"
    ):
        raise ValueError("expected a nonempty boolean mask and aligned optical depth")
    if mesh_mask is not None and (mesh_mask.shape != shape or mesh_mask.dtype != bool):
        raise ValueError("expected an aligned boolean mesh mask")
    pose = _rigid_transform(pose, "target pose")
    captures = _check_views(camera, capture_id, image_sha256)
    offset = pose[:3, 3] - camera.poses[:, :3, 3]
    d2 = np.sum(offset**2, axis=1)
    indices, main = select_views(d2, camera.poses[:, :3, 2] @ pose[:3, 2], camera.groups)
    if not np.isfinite(shift_left_m):
        raise ValueError("invalid displacement")
    if shift_left_m:
        left = np.cross([0, 0, 1], pose[:3, 2])
        if np.linalg.norm(left) < 1e-8:
            raise ValueError("vertical camera has no horizontal left direction")
        offset += shift_left_m * left / np.linalg.norm(left)
    optical = camera.source_optical[indices]
    transforms = np.empty((len(indices), 3, 4))
    transforms[:, :, :3] = optical @ pose[:3, :3] @ np.linalg.inv(camera.K)
    transforms[:, :, 3] = np.einsum("nij,nj->ni", optical, offset[indices])
    weights = 1.0 / (1.0 + d2[indices])
    result = _empty(np.flatnonzero(mask), indices)
    depth = depth_z_m.ravel()[result.flat]
    mesh = np.zeros(len(depth), bool) if mesh_mask is None else mesh_mask.ravel()[result.flat]
    valid = np.flatnonzero(np.isfinite(depth) & (depth > 0))
    for start in range(0, len(valid), 16384):
        _chunk(camera, result, valid[start : start + 16384], depth, mesh, captures, main, transforms, weights)
    return result


def check_native(repair, native):
    """Reject any change of native visibility, accepted texels or native RGB."""
    i = repair.flat
    supported = np.isin(native.ray_source.ravel()[i], (2, 5))
    j = i[supported]
    if (
        not np.array_equal(supported, repair.supported)
        or not np.array_equal(native.contributors.ravel()[j], repair.contributors[supported])
        or not np.array_equal(native.rgb.reshape(-1, 3)[j], repair.projected[supported])
    ):
        raise ValueError("native projection and repair provenance disagree")


def source_context(camera, repair, cache):
    """Flag contributors that sample any source texel whose Z was context-only.

    The appearance package stores a merged Z. Re-render the primary geometry
    in the *source* view without changing the camera or its depth buffer. Cache
    only the primary support bitmap, scoped to this immutable package.
    """
    from copy import copy

    from .appearance import with_contact

    bits = np.zeros(len(repair.flat), np.uint8)
    if camera.context is None:
        return bits
    for slot, i in enumerate(repair.indices):
        bit = np.uint8(1 << slot)
        rows = np.flatnonzero(repair.contributors & bit)
        if not len(rows):
            continue
        if i not in cache:
            base = copy(camera.base)
            base.K, base.height = camera.source_k[i], camera.views[i]["height"]
            raw = base.draw(None, 0.0, world_from_camera=camera.poses[i])
            z, _ = with_contact(raw, camera.mesh, base.K)
            valid = np.isfinite(z)
            if not np.array_equal(z[valid], camera.depths[i, : base.height][valid]):
                raise ValueError("cannot verify primary source depth against the baked calibration")
            cache[i] = valid
        primary = cache[i]
        uv = repair.uv[rows, slot]
        x, y = uv.astype(int).T
        bits[rows[~primary[y, x]]] |= bit
        smooth = (repair.interpolated[rows] & bit) != 0
        x, y = np.floor(uv[smooth] - 0.5).astype(int).T
        for dx in (0, 1):
            for dy in (0, 1):
                bits[rows[smooth][~primary[y + dy, x + dx]]] |= bit
    return bits
