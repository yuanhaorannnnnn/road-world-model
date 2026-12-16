"""Calibrated image observations and metric, surface-aligned seeds for fitting.

This layer only reads the immutable point-world and appearance contracts. The
new Gaussians are visual primitives. No fitted position enters a physics mesh.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .appearance import ProjectiveCamera, SKY, STATIC
from .engines import _check_road_files, _check_world_metadata
from .scene import file_sha256

# A secondary visual sample at a hypothesized plane. Never a z supervision target.
COLOR_ONLY = 3


@dataclass(frozen=True)
class Recipe:
    steps: int = 960
    primitives: int = 320_000
    width: int = 640
    seed: int = 17
    degree: int = 1

    def __post_init__(self):
        for field, lo, hi in (
            ("steps", 1, 100_000),
            ("primitives", 1024, 2_000_000),
            ("width", 96, 1920),
            ("seed", 0, 2**32 - 1),
            ("degree", 0, 2),
        ):
            if type(getattr(self, field)) is not int or not lo <= getattr(self, field) <= hi:
                raise ValueError(f"{field} must be an integer in [{lo}, {hi}]")


def inspect_source(package, directory):
    """Validate all arrays including the optional visual layers, independent of CUDA."""
    package = Path(package)
    raw = (package / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    _check_world_metadata(manifest)
    _check_road_files(package, manifest)
    if manifest["schema_version"] != 1 or manifest["rgb"].get("renderer") != "points":
        raise ValueError("training requires a v1 point road and its calibrated observations")
    config = dict(width=1, height=1, K=np.eye(3), ego_from_camera=np.eye(4))
    camera = ProjectiveCamera(package, manifest, config, directory)
    counts = {}
    exposures = set()
    fit = sky = pixels = visual = 0
    if camera.parallax is not None:
        from .parallax import INV_Z

        doc = json.loads((camera.directory / "index.json").read_bytes())
        if not np.array_equal(np.asarray(doc["parallax"]["hypotheses_inverse_m"]), INV_Z):
            raise ValueError("unexpected appearance plane sampling")
    for i, view in enumerate(camera.views):
        height = view["height"]
        if type(height) is not int or not 0 < height <= camera.layers.shape[1]:
            raise ValueError("invalid exposure height")
        exposure = (str(view.get("capture_id", view["frame"])), camera.groups[i])
        if exposure in exposures:
            raise ValueError("duplicate calibrated exposure")
        exposures.add(exposure)
        layers = camera.layers[i, :height]
        zs = camera.depths[i, :height][layers == STATIC]
        if (layers > SKY).any() or not np.isfinite(zs).all() or (zs <= 0).any():
            raise ValueError("invalid training mask or optical depth")
        fit += len(zs)
        pixels += layers.size
        sky += int((layers == SKY).sum())
        if camera.parallax is not None:
            code = camera.parallax[i, :height, :, 3] & 127
            if (code > len(INV_Z)).any() or ((code != 0) & (layers != 0)).any():
                raise ValueError("invalid supplementary colour sample")
            visual += int((code != 0).sum())
        counts[camera.groups[i]] = counts.get(camera.groups[i], 0) + 1
    if not fit:
        raise ValueError("no static image measurements with depth")
    positions = camera.poses[:, :3, 3]
    if len(camera.views) < 2 or np.max(np.ptp(positions, axis=0)) < 1e-5:
        raise ValueError("two or more distinct calibrated camera centres are required")
    info = dict(
        world=manifest["id"],
        version=sha256(raw).hexdigest(),
        appearance=camera.appearance_sha256,
        views=len(camera.views),
        width=camera.layers.shape[2],
        cameras=counts,
        captures=len({key[0] for key in exposures}),
        static=fit,
        sky=sky,
        color_only=visual,
        excluded=pixels - fit - sky - visual,
        bounds_m=[positions.min(0).tolist(), positions.max(0).tolist()],
    )
    return camera, info


def verify_source(package, camera, info):
    package = Path(package)
    if (
        file_sha256(package / "manifest.json") != info["version"]
        or file_sha256(camera.directory / "index.json") != info["appearance"]
    ):
        raise ValueError("source version changed during fit")
    _check_road_files(package, json.loads((package / "manifest.json").read_bytes()))
    doc = json.loads((camera.directory / "index.json").read_bytes())
    for name, digest in doc["sha256"].items():
        path = (camera.directory / name).resolve()
        if not path.is_relative_to(camera.directory) or file_sha256(path) != digest:
            raise ValueError("photographs changed during fit")


def _colors(camera, index, h):
    rgb = camera.pixels[index, :h]
    layers = camera.layers[index, :h]
    if camera.parallax is not None:
        samples = camera.parallax[index, :h]
        take = (samples[:, :, 3] & 127) > 0
        rgb = rgb.copy()
        layers = layers.copy()
        rgb[take] = samples[take, :3]
        layers[take] = COLOR_ONLY
    return rgb, layers


def exposure(camera, index, width):
    """Scale pinhole rays about the image edges. Never blend an excluded pixel into a label."""
    import cv2

    h = camera.views[index]["height"]
    rgb, layers = _colors(camera, index, h)
    depth = camera.depths[index, :h]
    k = camera.source_k[index]
    w = rgb.shape[1]
    if width >= w:
        return rgb, layers, depth, k
    shape = (width, max(1, round(h * width / w)))
    k = np.diag([width / w, shape[1] / h, 1.0]) @ k

    def area(a):
        return cv2.resize(a, shape, interpolation=cv2.INTER_AREA)

    # Keep the mask conservative even on the last subpixel at the border.
    small = np.zeros(shape[::-1], np.uint8)
    for tag in [STATIC, SKY, COLOR_ONLY]:
        small[area((layers != tag).astype(np.float32)) == 0] = tag
    z = area(np.where(layers == STATIC, depth, 0))
    return area(rgb), small, z, k


def _sample_frame(camera, i, quota, rng):
    """Depth-guided screen sampling preserves detail near the trajectory."""
    h = camera.views[i]["height"]
    pixels, mask = camera.pixels[i, :h], camera.layers[i, :h]
    keep = np.flatnonzero(mask == STATIC)
    if len(keep) > quota:
        keep = rng.choice(keep, quota, replace=False)
    y, x = np.divmod(keep, mask.shape[1])
    z = camera.depths[i, y, x]
    k = camera.source_k[i]
    pose = camera.poses[i]
    xy = np.stack((x + 0.5, y + 0.5, np.ones(len(x))), axis=1).astype(np.float32)
    rays = xy @ (pose[:3, :3] @ np.linalg.inv(k)).astype(np.float32).T
    xyz = rays * z[:, None] + pose[:3, 3].astype(np.float32)
    colors = pixels[y, x].astype(np.float32) / 255.0
    # Estimate local image structure without sampling a masked neighbour.
    edge = np.zeros_like(z)
    for yy, xx in ((np.minimum(y + 1, h - 1), x), (y, np.minimum(x + 1, mask.shape[1] - 1))):
        other = pixels[yy, xx].astype(np.float32) / 255.0
        value = np.mean(np.abs(other - colors), axis=1)
        edge = np.maximum(edge, np.where(mask[yy, xx] == STATIC, value, 0.0))
    return np.column_stack([xyz, colors, z / float(np.sqrt(k[0, 0] * k[1, 1])), edge])


def _thin(data, limit, rng):
    # Cluster observations in metric space at the finest observed angular scale.
    # Keep a reserve for silhouettes and texture, independent of scene labels.
    if len(data) <= limit:
        return data
    xyz = data[:, :3]
    extent = np.maximum(np.ptp(xyz, axis=0), 0.01)
    lo, hi = 0.0, float(np.sqrt(np.sort(extent)[-2:].prod() / limit) * 1.5)
    score = data[:, 6] / (1.0 + np.minimum(2.0, data[:, 7] * 6))
    order = np.argsort(score, kind="stable")
    xyz = xyz[order]
    origin = xyz.min(0)
    importance = np.sqrt(np.clip(np.median(score) / np.maximum(score[order], 1.0e-6), 0.12, 6.0))
    # Use a fine lattice, then a single coarser scale for low-frequency
    # distant observations. Quantize scales to avoid one grid per ray.
    level = np.clip(np.rint(np.log2(importance)), -1, 1).astype(np.int32)
    weights = np.exp2(level).astype(np.float32)
    best = None
    for _ in range(8):
        step = max(0.0001, (lo + hi) * 0.5)
        v = np.floor((xyz - origin) * (weights / step)[:, None]).astype(np.int64)
        if v.max() >= 2**20:
            lo = step
            continue
        key = (v[:, 0] << 42) | (v[:, 1] << 22) | (v[:, 2] << 2) | (level + 1)
        unique = np.unique(key, return_index=True)[1]
        if len(unique) >= limit:
            best = unique
            lo = step
            if len(unique) < limit * 1.03:
                break
        else:
            hi = step
    if best is None:
        # Extremely sparse or duplicated geometry. Keep a single observation
        # per location instead of introducing coincident copies.
        best = np.unique(xyz, axis=0, return_index=True)[1]
    ids = rng.choice(best, min(limit, len(best)), replace=False)
    return data[order[ids]]


def _orient(xyz):
    """Local principal axes (xy tangent plane) and robust neighbour scale, wxyz rotation."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    if len(xyz) < 8:
        raise ValueError("insufficient support for Gaussian initialization")
    tree = cKDTree(xyz)
    alignment = []
    for start in range(0, len(xyz), 32768):
        patch = xyz[start : start + 32768]
        distance, neighbors = tree.query(patch, k=8, workers=1)
        local = xyz[neighbors]
        local -= local.mean(1, keepdims=True)
        values, axes = np.linalg.eigh(local.transpose(0, 2, 1) @ local)
        columns = axes[:, :, [2, 1, 0]].copy()
        columns[:, :, 2] = np.cross(columns[:, :, 0], columns[:, :, 1])
        rotation = Rotation.from_matrix(columns).as_quat()[:, [3, 0, 1, 2]]
        size = np.clip(distance[:, 4] * 0.70, 0.002, 0.55)
        ratio = np.sqrt(np.maximum(values[:, 0], 0) / np.maximum(values[:, 2], 1.0e-10))
        thickness = size * np.clip(ratio, 0.10, 0.75)
        alignment.append(np.column_stack((size, size, thickness, rotation)))
    return np.concatenate(alignment).astype(np.float32)


def seeds(camera, recipe, notify=lambda *args: None):
    rng = np.random.default_rng(recipe.seed)
    quota = max(64, min(7 * recipe.primitives, 3_000_000) // len(camera.views))
    observations = []
    for i in range(len(camera.views)):
        observations.append(_sample_frame(camera, i, quota, rng))
        notify("rays", i + 1, len(camera.views))
    data = _thin(np.concatenate(observations), recipe.primitives, rng)
    notify("surface", 0, 1)
    axes = _orient(data[:, :3])
    notify("surface", 1, 1)
    return dict(
        xyz=data[:, :3].copy(),
        color=data[:, 3:6].copy(),
        scale=axes[:, :3].copy(),
        rotation=axes[:, 3:].copy(),
    )
