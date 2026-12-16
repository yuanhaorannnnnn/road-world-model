"""Combine learned appearance with calibrated colour on an unchanged road.

Only the projective camera supplies depth and actor occlusion. The visual
Gaussian layer, including inferred colour at parallax hypotheses, never does.
"""

from dataclasses import dataclass
import os
import re

import numpy as np
from numba import njit

from .appearance import ProjectiveCamera, ProjectedFrame
from .camera import open_streetcrafter


@dataclass(frozen=True)
class LayeredFrame(ProjectedFrame):
    blend: np.ndarray | None = None
    fill: np.ndarray | None = None


@njit(cache=True, nogil=True)
def _pull(level, up):
    for y in range(level.shape[0]):
        for x in range(level.shape[1]):
            gap = np.float32(1.0) - level[y, x, 3]
            for k in range(3):
                up[y, x, k] = level[y, x, k] + gap * up[y, x, k]


def _extend(rgb, known):
    """Pull-push interpolation for the display only, with no change to geometry."""
    import cv2

    level = np.empty((*known.shape, 4), np.float32)
    level[:, :, 3] = known
    np.multiply(rgb, level[:, :, 3:], out=level[:, :, :3])
    levels = []
    while min(level.shape[:2]) > 1 and len(levels) < 8:
        levels.append(level)
        level = cv2.pyrDown(level)
    estimate = level[:, :, :3] / np.maximum(level[:, :, 3:], 1.0e-6)
    for layer in reversed(levels):
        estimate = cv2.resize(estimate, layer.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        _pull(layer, estimate)
    return np.rint(estimate).clip(0, 255).astype(np.uint8)


@njit(cache=True, nogil=True)
def _mix(guide, source, learned, alpha):
    """Round the weight to a byte before applying it, as in recorded frames."""
    blend = np.empty(source.shape, np.uint8)
    image = np.empty(guide.shape, np.uint8)
    observed = np.empty(source.shape, np.bool_)
    holes = False
    for y in range(source.shape[0]):
        for x in range(source.shape[1]):
            code = source[y, x]
            strength = min(np.float32(1), max(np.float32(0), np.float32(alpha[y, x])))
            texture = code == 2 or code == 5 or code == 7
            observed[y, x] = texture or code == 3 or code == 8
            weight = np.float32(0.88) * strength
            if code == 0:
                weight = strength * strength
            elif texture:
                weight *= np.float32(0.22)
            elif code == 3:
                weight = np.float32(0.16) * (np.float32(1) - strength)
            elif code == 8:
                weight = np.float32(0.32) * strength
            byte = np.rint(np.float32(255.0) * weight)
            blend[y, x] = byte
            w = byte / np.float32(255.0)
            if code == 0 and byte < 252:
                holes = True
            for ch in range(3):
                g = np.float32(guide[y, x, ch])
                image[y, x, ch] = np.rint(g + (np.float32(learned[y, x, ch]) - g) * w)
    return image, blend, observed, holes


def blend_rgb(guide, source, learned, alpha):
    """Mix supported appearance, preferring real high-frequency observations.

    The returned byte map records the actual learned-colour weight. The
    categorical support map still refers to the geometry before blending.
    """
    if (
        source.ndim != 2
        or alpha.shape != source.shape
        or guide.shape != (*source.shape, 3)
        or learned.shape != guide.shape
    ):
        raise ValueError("calibrated and learned images must share a pixel grid")
    image, blend, observed, holes = _mix(guide, source, learned, alpha)
    fill = np.zeros(source.shape, np.uint8)
    # Do not carry a border colour beyond the neighbouring survey support.
    if holes and observed.any():
        import cv2

        d = cv2.distanceTransform((~observed).astype(np.uint8), cv2.DIST_L2, 3)
        use = (source == 0) & (blend < 252) & (d < 0.12 * source.shape[1])
        if use.any():
            estimate = _extend(guide, observed)[use]
            fill[use] = 255 - blend[use]
            w = blend[use, None].astype(np.float32) / 255.0
            image[use] = np.rint(estimate + (learned[use].astype(np.float32) - estimate) * w)
    return image, blend, fill


class LayeredCamera:
    def __init__(self, photo, gaussian):
        self.photo = photo
        self.gaussian = gaussian
        self.width, self.height, self.K = photo.width, photo.height, photo.K
        self.ego_from_camera = photo.ego_from_camera
        if (
            (self.width, self.height) != (gaussian.width, gaussian.height)
            or not np.allclose(self.K, gaussian.K)
            or not np.allclose(self.ego_from_camera, gaussian.ego_from_camera)
        ):
            raise ValueError("guide and fitted pinhole differ")

    def draw(self, ego_pose, sample_time_s, *, world_from_camera=None):
        guide = self.photo.draw(ego_pose, sample_time_s, world_from_camera=world_from_camera)
        raw = self.gaussian.draw(ego_pose, sample_time_s, world_from_camera=guide.world_from_camera)
        rgb, blend, fill = blend_rgb(guide.rgb, guide.ray_source, raw.rgb, raw.alpha)
        stats = dict(
            guide.reprojection,
            learned_weight_mean=float(blend.mean() / 255),
            interpolated_fraction=float((fill > 0).mean()),
            model_over_missing_depth_fraction=float(((blend > 0) & ~np.isfinite(guide.depth_z_m)).mean()),
            geometry="calibrated_guide_only",
        )
        return LayeredFrame(
            rgb,
            guide.depth_z_m,
            guide.alpha,
            guide.world_from_camera,
            sample_time_s,
            reprojection=stats,
            ray_source=guide.ray_source,
            contributors=guide.contributors,
            blend=blend,
            fill=fill,
        )


def visual_runtime(manifest):
    runtime = manifest["rgb"].get("runtime", "streetcrafter")
    if (
        runtime in ("portable", "streetcrafter")
        and manifest.get("splat_preview")
        and os.environ.get("ROADWORLD_PORTABLE_SPLATS") == "cuda"
    ):
        return "gsplat"
    if (
        runtime == "streetcrafter"
        and manifest.get("splat_preview")
        and os.environ.get("ROADWORLD_PORTABLE_SPLATS") == "1"
    ):
        return "portable"
    return runtime


def task_runtime(manifest):
    """Choose inference from available assets, not the authoring machine."""
    kind = manifest["rgb"].get("runtime", "streetcrafter")
    if kind not in ("streetcrafter", "portable", "gsplat"):
        raise ValueError("unknown fitted background runtime")
    if manifest.get("splat_preview"):
        return "gsplat"
    if kind != "streetcrafter":
        raise ValueError("missing GPU Gaussian field")
    return "streetcrafter"


def open_camera(package, manifest, config, *, checkpoint=None, root, task=False):
    from pathlib import Path

    guide = manifest["rgb"]["guide"]
    origin = manifest["gaussian_binding"]
    version = origin["parent_version"]
    root = Path(root).resolve()
    folder = (root / version).resolve()
    if (
        not re.fullmatch(r"[0-9a-f]{64}", version)
        or not folder.is_relative_to(root)
        or not (folder / "index.json").resolve().is_relative_to(folder)
    ):
        raise ValueError("expected a versioned guide in the appearance directory")
    photo = ProjectiveCamera(package, manifest, config, folder, origin=(origin["parent"], version))
    if (
        photo.appearance_sha256 != guide["appearance"]
        or not np.allclose(config["model_from_world"], np.eye(4))
        or checkpoint is not None
    ):
        raise ValueError("the fitted layer requires the original calibrated metric frame and checkpoint")
    runtime = task_runtime(manifest) if task else visual_runtime(manifest)
    if runtime == "portable":
        from .cpu_gaussian import open_camera as portable

        gauss, status = portable(package, manifest, config)
    elif runtime == "gsplat":
        from .gsplat_camera import open_camera as direct

        gauss, status = direct(package, manifest, config)
    elif runtime == "streetcrafter":
        gauss, status = open_streetcrafter(package, manifest, config, task=task)
    else:
        raise ValueError("unknown fitted background runtime")
    return LayeredCamera(photo, gauss), dict(
        status,
        appearance_sha256=photo.appearance_sha256,
        background_count=gauss.background_count,
        coverage="Learned colour with calibrated image guides. Only road geometry occludes actors.",
        asset_format="layered",
        guide_version=version,
    )
