"""Use additional registered static image observations for otherwise unpainted finite rays."""

from dataclasses import dataclass, fields
from hashlib import sha256
from pathlib import Path

import numpy as np
from numba import njit

from .appearance import ProjectedFrame, STATIC, select_views
from .protocol import RequestError

CODE_SHA = sha256(Path(__file__).read_bytes()).hexdigest()


@njit(nogil=True, cache=True)
def _additional_donors(rgb, source, depth, transforms, ids, pixels, layers, depths):
    h, w = depth.shape
    rows, cols = layers.shape[1:]
    used = np.zeros((h, w), np.uint16)
    for y in range(h):
        for x in range(w):
            if source[y, x] != 1 and source[y, x] != 4 and source[y, x] != 6:
                continue
            distance = depth[y, x]
            if not np.isfinite(distance) or distance <= 0:
                continue
            inv = 1.0 / distance
            for i in ids:
                m = transforms[i]
                d = m[2, 0] * (x + 0.5) + m[2, 1] * (y + 0.5) + m[2, 2] + inv * m[2, 3]
                if d < 1.0e-6:
                    continue
                u = (m[0, 0] * (x + 0.5) + m[0, 1] * (y + 0.5) + m[0, 2] + inv * m[0, 3]) / d
                v = (m[1, 0] * (x + 0.5) + m[1, 1] * (y + 0.5) + m[1, 2] + inv * m[1, 3]) / d
                if u < 0 or v < 0 or u >= cols or v >= rows:
                    continue
                a, b = int(v), int(u)
                if layers[i, a, b] != STATIC:
                    continue
                z = depths[i, a, b]
                if not np.isfinite(z) or abs(z - distance * d) > 0.24 + z * (2.0 / cols):
                    continue
                for c in range(3):
                    rgb[y, x, c] = pixels[i, a, b, c]
                used[y, x] = i + 1
                break
    return used


@dataclass(frozen=True)
class ExtendedFrame(ProjectedFrame):
    # Zero is the absence of a donor. Otherwise the index refers to the
    # explicit ordered frame table, not to a bit in the primary mask.
    extra_ids: np.ndarray | None = None
    extra_names: tuple[str, ...] = ()


def extended_frame(cam, frame, *, shift_left_m=0.0):
    """Find a single additional static texel behind each unpainted ray.

    Do not colour unobserved geometry or relax the depth tolerance. The
    nonzero shift is an offline negative control on donor lookup alone.
    """
    if not isinstance(frame, ProjectedFrame) or not frame.reprojection:
        raise RequestError("扩展取色需要标定图像。", 422)
    if len(cam.views) > 65535:
        raise RequestError("扩展取色最多支持 65535 帧图像。", 422)
    if not np.isfinite(shift_left_m):
        raise ValueError("invalid lateral displacement")
    pose = frame.world_from_camera
    offset = pose[:3, 3] - cam.poses[:, :3, 3]
    cosines = cam.poses[:, :3, 2] @ pose[:3, 2]
    d2 = (offset**2).sum(axis=1)
    main = set(select_views(d2, cosines, cam.groups)[0])
    rest = np.array([i for i in np.argsort(d2, kind="stable") if i not in main and cosines[i] > 0], np.int64)
    transforms = np.empty((len(offset), 3, 4))
    transforms[:, :, :3] = cam.source_optical @ pose[:3, :3] @ np.linalg.inv(cam.K)
    if shift_left_m:
        left = np.cross([0, 0, 1], pose[:3, 2])
        if np.linalg.norm(left) < 1e-8:
            raise ValueError("vertical camera has no horizontal left direction")
        offset = offset + shift_left_m * left / np.linalg.norm(left)
    transforms[:, :, 3] = np.einsum("nij,nj->ni", cam.source_optical, offset)
    img = frame.rgb.copy()
    used = _additional_donors(
        img, frame.ray_source, frame.depth_z_m, transforms, rest, cam.pixels, cam.layers, cam.depths
    )
    mask = used != 0
    support = frame.ray_source.copy()
    support[mask] += 1  # 1/4/6 -> 2/5/7, preserving the exact depth source
    data = {f.name: getattr(frame, f.name) for f in fields(ProjectedFrame)}
    stats = dict(frame.reprojection)
    fraction = float(mask.mean())
    stats.update(
        supported_rgb_fraction=stats["supported_rgb_fraction"] + fraction,
        additional_rgb_fraction=fraction,
        additional_candidates=len(rest),
        additional_policy="nearest_visible_static_v1",
        additional_code_sha256=CODE_SHA,
    )
    data.update(rgb=img, ray_source=support, reprojection=stats)
    return ExtendedFrame(**data, extra_ids=used, extra_names=tuple(v["frame"] for v in cam.views))
