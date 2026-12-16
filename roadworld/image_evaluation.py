"""Paired optical evaluation, with explicit missing observations for every metric.

Compute differences before display encoding. Store the exact uint8 samples and
float32 depths alongside derived metrics so that no GPU is needed to audit them.
"""

from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from .appearance import SKY, STATIC

ROLES = ("points", "texture", "gaussian", "shifted")


def _color_scores(count, absolute, squared):
    n = int(count)
    return dict(
        pixels=n,
        abs_sum=int(absolute),
        sq_sum=int(squared),
        mae=absolute / (3 * n) if n else None,
        psnr_db=10 * math.log10((255.0**2) * 3 * n / squared) if squared and n else None,
        perfect=bool(n and squared == 0),
    )


def _color(diff, mask):
    d = diff[mask].astype(np.int32)
    return _color_scores(int(len(d)), int(np.abs(d).sum(dtype=np.int64)), int((d * d).sum(dtype=np.int64)))


def _depth(z, ref, mask):
    errors = z[mask].astype(np.float64) - ref[mask]
    if len(errors):
        a, b = np.percentile(abs(errors), [50, 95])
        return dict(
            pixels=len(errors), signed_median_m=float(np.median(errors)), median_m=float(a), p95_m=float(b)
        )
    return dict(pixels=0, signed_median_m=None, median_m=None, p95_m=None)


def compare(samples):
    """A common-domain result may look better just because an area vanished.
    Always keep the entire static domain, per-renderer support and missing count.
    """
    ref = samples["reference"]
    layers = samples["mask"]
    if (
        ref.dtype != np.uint8
        or layers.dtype != np.uint8
        or ref.shape != (*layers.shape, 3)
        or layers.ndim != 2
        or np.any(layers > SKY)
    ):
        raise ValueError("expected RGB8 observations and a calibrated mask")
    static = layers == STATIC
    sky = layers == SKY
    valid = {}
    roles = (*ROLES, "layered") if "layered" in samples else ROLES
    if "layered" in samples:
        from .layered_camera import blend_rgb

        rgb, blend, fill = blend_rgb(
            samples["texture"], samples["texture_source"], samples["gaussian"], samples["alpha"]
        )
        if (
            not np.array_equal(rgb, samples["layered"])
            or not np.array_equal(blend, samples["blend"])
            or not np.array_equal(fill, samples["fill"])
            or not np.array_equal(samples["texture_z"], samples["layered_z"], equal_nan=True)
        ):
            raise ValueError("the guide and fitted comparison do not match")
    for key in roles:
        image, z = samples[key], samples[key + "_z"]
        if (
            image.dtype != np.uint8
            or image.shape != ref.shape
            or z.shape != static.shape
            or z.dtype.kind != "f"
        ):
            raise ValueError("incompatible camera samples")
        valid[key] = np.isfinite(z) & (z > 0)
    common = static & valid["points"] & valid["texture"] & valid["gaussian"]
    pair = static & valid["gaussian"] & valid["shifted"]
    reference = samples.get("reference_z")
    if reference is not None and (reference.shape != static.shape or reference.dtype.kind != "f"):
        raise ValueError("expected metric optical reference")
    result = dict(
        total=static.size,
        static=int(static.sum()),
        sky=int(sky.sum()),
        masked=int((~(static | sky)).sum()),
        common=int(common.sum()),
        pair=int(pair.sum()),
        common_sha256=sha256(np.packbits(common).tobytes()).hexdigest(),
        scores={},
    )
    if reference is not None:
        known = (reference > 0) & np.isfinite(reference) & static
        result["z_static"] = int(known.sum())
    for key in roles:
        d = samples[key].astype(np.int16) - ref
        support = static & valid[key]
        values = dict(
            visible=int(support.sum()),
            missing=int((static & ~valid[key]).sum()),
            static=_color(d, static),
            sky=_color(d, sky),
            visible_color=_color(d, support),
        )
        if key != "shifted":
            values["common"] = _color(d, common)
        if key in ("shifted", "gaussian"):
            values["pair"] = _color(d, pair)
        if reference is not None:
            z = samples[key + "_z"]
            values["depth"] = _depth(z, reference, support & known)
            if key != "shifted":
                values["common_depth"] = _depth(z, reference, common & known)
            if key in ("gaussian", "shifted"):
                values["pair_depth"] = _depth(z, reference, pair & known)
        result["scores"][key] = values
    return result


def pool(rows):
    total = {k: sum(row[k] for row in rows) for k in ("total", "static", "sky", "masked", "common", "pair")}
    total["views"] = len(rows)
    scores = {}
    for key in (*ROLES, "layered") if "layered" in rows[0]["scores"] else ROLES:
        parts = [row["scores"][key] for row in rows]
        stats = {k: sum(part[k] for part in parts) for k in ("visible", "missing")}
        for name in ("static", "common", "pair", "sky", "visible_color"):
            values = [part[name] for part in parts if name in part]
            if values:
                stats[name] = _color_scores(
                    *(sum(r[k] for r in values) for k in ("pixels", "abs_sum", "sq_sum"))
                )
        scores[key] = stats
    total["scores"] = scores
    return total


def check_files(directory, report):
    """Recompute every score directly from the saved arrays."""
    from .scene import file_sha256

    if report.get("schema") != "roadworld.reconstruction-check.v1" or not report.get("views"):
        raise ValueError("missing calibrated checks")
    for index, row in enumerate(report["views"]):
        path = Path(directory) / f"{index:04d}.npz"
        if file_sha256(path) != row["archive_sha256"]:
            raise ValueError("evaluation sample changed")
        with np.load(path, allow_pickle=False) as archive:
            exact = compare(dict(archive))
        if any(row[k] != v for k, v in exact.items()):
            raise ValueError("evaluation scores do not match the measured pixels")
    if pool(report["views"]) != report["total"]:
        raise ValueError("aggregate does not match the views")
    return True
