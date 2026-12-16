"""Calibrated multi-view appearance samples for pixels without measured depth.

Plane numbers are hypotheses for transporting colour, not an output geometry
or an occlusion buffer. Witness images support the match, not its RGB value.
"""

import math
import numpy as np
from numba import njit

INV_Z = np.linspace(1.0 / 160.0, 1.0 / 5.0, 64)
MAX_COST = 20.0


def reduced_image(rgb, layers, k):
    import cv2

    h, w = layers.shape
    shape = (w // 2, h // 2)
    small = np.concatenate([rgb.astype(np.float32), (layers == 1).astype(np.float32)[:, :, None]], axis=2)
    small = cv2.resize(small, shape, interpolation=cv2.INTER_AREA)
    small[:, :, 3] = small[:, :, 3] > 0.99999
    intrinsic = np.diag([shape[0] / w, shape[1] / h, 1.0]) @ k
    intrinsic[:2, 2] -= 0.5
    return small, intrinsic


def witnesses(centers, forward, groups, anchor):
    diff = centers - centers[anchor]
    d2 = np.einsum("ij,ij->i", diff, diff)
    return [
        int(j)
        for j in np.argsort(d2, kind="stable")
        if groups[anchor] == groups[j] and forward[j] @ forward[anchor] > 0 and d2[j] > 1e-8
    ][:2]


def sweep(reference, others):
    """Plane sweep with per-sample coverage. A patch touching an invalid mask is excluded."""
    import cv2

    ref, k, pose = reference
    h, w = ref.shape[:2]
    y, x = np.ogrid[:h, :w]
    valid = ref[:, :, 3] == 1
    best = np.full((h, w), MAX_COST, np.float32)
    code = np.zeros((h, w), np.uint8)
    rays = pose[:3, :3] @ np.linalg.inv(k)
    for witness, (image, K, transform) in enumerate(others):
        P = K @ transform[:3, :3].T
        direction = P @ rays
        offset = P @ (pose[:3, 3] - transform[:3, 3])
        for j, inv in enumerate(INV_Z):
            warp = direction.copy()
            warp[:, 2] += offset * inv
            # Projective warps alone also map behind-camera points. Only
            # compare a patch that is entirely in front of the witness.
            optical = warp[2, 0] * x + warp[2, 1] * y + warp[2, 2]
            if optical.max() <= 0:
                continue
            moved = cv2.warpPerspective(image, warp, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
            err = cv2.absdiff(moved, ref)
            cost = (err[:, :, 0] + err[:, :, 1] + err[:, :, 2]) * (1.0 / 3)
            cost[(~valid) | (moved[:, :, 3] < 0.99999) | (optical <= 0)] = 10000.0
            cost = cv2.boxFilter(cost, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE)
            better = cost < best
            best[better] = cost[better]
            code[better] = (j + 1) | (witness << 7)
    return code


def plane_samples(rgb, layers, depth, ref, others):
    """RGB of the static source plus a one-byte plane and witness index."""
    import cv2

    result = np.zeros((*layers.shape, 4), np.uint8)
    hypothesis = sweep(ref, others)
    full = cv2.resize(hypothesis, (layers.shape[1], layers.shape[0]), interpolation=cv2.INTER_NEAREST)
    take = (layers == 1) & ~np.isfinite(depth) & (full > 0)
    result[take, :3] = rgb[take]
    result[take, 3] = full[take]
    return result


@njit(cache=True, nogil=True)
def _splat(rgb, source, contributors, fields, ids, mats, weights, scales, inv_z):
    h, w = source.shape
    accumulator = np.zeros((h, w, 4), np.float32)
    donors = np.zeros((h, w), np.uint8)
    for i in range(len(ids)):
        index = ids[i]
        samples = fields[index]
        m = mats[i]
        for row in range(samples.shape[0]):
            y = row + 0.5
            for col in range(samples.shape[1]):
                encoded = samples[row, col, 3] & 127
                if encoded == 0 or encoded > len(inv_z):
                    continue
                inv = inv_z[encoded - 1]
                x = col + 0.5
                d = m[2, 0] * x + m[2, 1] * y + m[2, 2] + m[2, 3] * inv
                if d <= 1.0e-6:
                    continue
                u = (m[0, 0] * x + m[0, 1] * y + m[0, 2] + m[0, 3] * inv) / d
                v = (m[1, 0] * x + m[1, 1] * y + m[1, 2] + m[1, 3] * inv) / d
                if u < -2 or u > w + 2 or v < -2 or v > h + 2:
                    continue
                radius = max(1.0, min(2.0, scales[i] / d))
                for b in range(max(0, math.floor(v - radius + 0.5)), min(h, math.ceil(v + radius - 0.5))):
                    dy = 1.0 - abs(v - (b + 0.5)) / radius
                    if dy <= 0:
                        continue
                    for a in range(max(0, math.floor(u - radius + 0.5)), min(w, math.ceil(u + radius - 0.5))):
                        if source[b, a] != 0:
                            continue
                        dx = 1.0 - abs(u - (a + 0.5)) / radius
                        if dx <= 0:
                            continue
                        wt = weights[i] * dx * dy
                        if wt <= 1e-12:
                            continue
                        for ch in range(3):
                            accumulator[b, a, ch] += wt * samples[row, col, ch]
                        accumulator[b, a, 3] += wt
                        donors[b, a] |= 1 << i
    count = 0
    for y in range(h):
        for x in range(w):
            total = accumulator[y, x, 3]
            if total > 0:
                for ch in range(3):
                    rgb[y, x, ch] = round(accumulator[y, x, ch] / total)
                contributors[y, x] = donors[y, x]
                source[y, x] = 8
                count += 1
    return count


def transport(
    rgb, source, contributors, fields, poses, source_k, ids, weights, k, pose, *, rotation_only=False
):
    target = k @ pose[:3, :3].T
    mats = np.zeros((len(ids), 3, 4))
    mats[:, :, :3] = target @ poses[ids, :3, :3] @ np.linalg.inv(source_k[ids])
    if not rotation_only:
        mats[:, :, 3] = (poses[ids, :3, 3] - pose[:3, 3]) @ target.T
    scales = k[0, 0] / source_k[ids, 0, 0]
    return _splat(rgb, source, contributors, fields, ids, mats, weights, scales, INV_Z)
