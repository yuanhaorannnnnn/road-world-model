"""Paired optical-Z residuals on measured returns in the visual-only extension."""

from copy import copy
from hashlib import sha256
from io import BytesIO
import json

import numpy as np

from .photo_checks import check_split

COLUMNS = (
    "frame_index",
    "u",
    "v",
    "reference_z_m",
    "extended_z_m",
    "nearest_z_m",
    "pixel_distance",
    "sensitivity",
)
RADIUS_CHECK = {
    "radius_scale": 0.5,
    "difference_m": 0.42,  # geometric support of the largest 0.35 m context surfel
    "labels": ["outside_context", "within_support", "missing_core", "changed_surface"],
}


def context_sensitivity(context, frame):
    """A diagnostic perturbation only. Never change live or reported depth."""
    if context is None:
        return None
    mask = (frame.ray_source == 6) | (frame.ray_source == 7)
    result = np.zeros(mask.shape, dtype=np.uint8)
    if not mask.any():
        return result
    core = copy(context)
    core.radii = context.radii * RADIUS_CHECK["radius_scale"]
    z = core.draw(None, 0, world_from_camera=frame.world_from_camera).depth_z_m
    result[mask] = 1
    result[mask & ~np.isfinite(z)] = 2
    result[mask & np.isfinite(z) & (np.abs(z - frame.depth_z_m) > RADIUS_CHECK["difference_m"])] = 3
    return result


def distribution(a):
    if not a.size:
        return {"count": 0}
    return dict(
        count=int(a.size), median=float(np.median(a)), p95=float(np.percentile(a, 95)), mean=float(a.mean())
    )


def depth_stats(samples):
    z, estimate, nearest, distance, sensitivity = samples[:, 3:].T
    if (
        not np.isfinite(samples).all()
        or np.any(samples[:, 3:] <= 0)
        or not np.isin(sensitivity, [1, 2, 3]).all()
    ):
        raise ValueError("expected finite positive depths and distances")
    residual = abs(estimate - z) / z
    return dict(
        measured=distribution(residual),
        nearest=distribution(abs(nearest - z) / z),
        pixel_distance=distribution(distance),
        sensitive=distribution(residual[sensitivity > 1]),
        other=distribution(residual[sensitivity == 1]),
    )


def sample_bytes(path, doc):
    archive = path.with_suffix(".npz")
    if not archive.resolve().is_relative_to(path.parent.resolve()):
        raise ValueError("unexpected depth sample location")
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != doc["sample_sha256"]:
        raise ValueError("depth samples changed")
    return raw


def validate_depth_check(path, doc, world):
    if (
        not world.appearance
        or not world.photo_info.get("context")
        or doc["appearance_sha256"] != world.appearance_digest
        or tuple(doc["columns"]) != COLUMNS
        or doc["perturbation"] != RADIUS_CHECK
    ):
        raise ValueError("depth report and active renderer differ")
    inputs = (world.appearance / "index.json").read_bytes()
    if sha256(inputs).hexdigest() != world.appearance_digest:
        raise ValueError("appearance changed since activation")
    inputs = json.loads(inputs)
    rows = doc["rows"]
    if (
        not rows
        or check_split({r["capture_id"] for r in rows}, inputs, world.manifest["source"])
        != doc["geometry_holdout"]
    ):
        raise ValueError("inconsistent check frames")
    from zipfile import BadZipFile

    try:
        with np.load(BytesIO(sample_bytes(path, doc)), allow_pickle=False) as archive:
            samples = archive["samples"]
    except (BadZipFile, EOFError) as error:
        raise ValueError("could not read depth samples") from error
    if (
        samples.ndim != 2
        or samples.shape[1] != len(COLUMNS)
        or not np.issubdtype(samples.dtype, np.floating)
        or not np.array_equal(samples[:, :3], np.floor(samples[:, :3]))
        or np.any(samples[:, :3] < 0)
        or np.any(samples[:, 0] >= len(rows))
        or len(np.unique(samples[:, :3], axis=0)) != len(samples)
    ):
        raise ValueError("expected unique frame and pixel triples")
    seen = {(v.get("capture_id", v["frame"]), v.get("camera_id", "0")) for v in inputs["views"]}
    seen_images = {v["source_sha256"]["image"] for v in inputs["views"]}
    for i, r in enumerate(rows):
        exposure = (r["capture_id"], r["camera_id"])
        digest = r["source_sha256"]["image"]
        if exposure in seen or digest in seen_images:
            raise ValueError("duplicate check exposure")
        seen.add(exposure)
        seen_images.add(digest)
        part = samples[samples[:, 0] == i]
        if (
            len(part) != r["paired"]
            or np.any(part[:, 1] >= r["width"])
            or np.any(part[:, 2] >= r["height"])
            or not len(part) <= r["supported"] <= r["extended"] <= r["width"] * r["height"]
        ):
            raise ValueError("invalid depth pixel or sample count")
    if doc["stats"] != depth_stats(samples):
        raise ValueError("depth samples disagree with the reported statistics")
    return doc
