"""One deliberately displaced camera, always compared on the same pixels.

A displacement is a negative control on registration, not a different
driving policy. The source pose, reference image and reference Z stay fixed.
"""

from hashlib import sha256
from io import BytesIO
import math
from zipfile import BadZipFile

import numpy as np

COLUMNS = [
    "pixel_index",
    "reference_z_m",
    "original_z_m",
    "displaced_z_m",
    "original_rgb_sum",
    "displaced_rgb_sum",
]


def pair(reference, z, valid, original, displaced):
    if z.shape != valid.shape or not np.issubdtype(z.dtype, np.floating):
        raise ValueError("expected rectified optical Z at the baked resolution")
    a = original.depth_z_m
    b = displaced.depth_z_m
    eligible = valid & np.isfinite(z) & (z > 0)
    shared = eligible & np.isfinite(a) & np.isfinite(b)

    def error(frame):
        return abs(frame.rgb[shared].astype(np.int16) - reference[shared]).sum(1)

    data = np.column_stack(
        (np.flatnonzero(shared), z[shared], a[shared], b[shared], error(original), error(displaced))
    ).astype("<f4")
    return data, shared, int(eligible.sum())


def summarize(data):
    """Report error on exactly the measured rays, never the average of image scores."""
    n = len(data)
    summary = {"count": n}
    for i, name in enumerate(("original", "displaced")):
        ref = data[:, 1].astype(np.float64)
        rel = np.abs(data[:, 2 + i] - ref) / ref
        summary[name] = dict(
            rgb_mae=float(data[:, 4 + i].sum(dtype=np.int64) / (3 * n)) if n else None,
            absrel=float(rel.mean()) if n else None,
            median=float(np.median(rel)) if n else None,
            p95=float(np.percentile(rel, 95)) if n else None,
        )
    return summary


def summary(rows, arrays):
    groups = {}
    for row, data in zip(rows, arrays):
        groups.setdefault(row["camera_group"], []).append(data)
    return dict(
        pooled=summarize(np.vstack(arrays)),
        groups={name: summarize(np.vstack(items)) for name, items in groups.items()},
    )


def pose_bytes(path, doc):
    archive = path.with_suffix(".pose.npz")
    if not archive.resolve().is_relative_to(path.parent.resolve()):
        raise ValueError("unexpected pose archive location")
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != doc["camera_shift"]["samples_sha256"]:
        raise ValueError("pose samples changed")
    return raw


def validate_pose(path, doc):
    check = doc["camera_shift"]
    shift = check["left_m"]
    if (
        type(shift) not in (int, float)
        or not math.isfinite(shift)
        or not shift
        or check["columns"] != COLUMNS
    ):
        raise ValueError("invalid displacement control")
    rows = doc["rows"]
    try:
        with np.load(BytesIO(pose_bytes(path, doc)), allow_pickle=False) as archive:
            arrays = [archive[f"view_{i}"] for i in range(len(rows))]
    except (BadZipFile, EOFError) as error:
        raise ValueError("invalid pose samples") from error
    for row, data in zip(rows, arrays):
        if (
            data.shape != (row["visible_pair"], len(COLUMNS))
            or data.dtype != np.dtype("<f4")
            or not np.isfinite(data).all()
            or not len(data) <= row["reference_pixels"] <= row["static"]
            or np.any(data[:, 0] < 0)
            or np.any(data[:, 0] >= row["pixels"])
            or np.any(np.diff(data[:, 0]) <= 0)
            or np.any(data[:, 1:4] <= 0)
            or np.any(data[:, 4:] < 0)
            or np.any(data[:, 4:] > 765)
            or not np.array_equal(data[:, [0, 4, 5]], np.floor(data[:, [0, 4, 5]]))
        ):
            raise ValueError("invalid support in camera displacement test")
        stats = summarize(data)
        if (
            stats != row["pose_errors"]
            or row["registered_rgb"] != stats["original"]["rgb_mae"]
            or row["shifted_rgb"] != stats["displaced"]["rgb_mae"]
        ):
            raise ValueError("camera errors differ from pixel samples")
    if summary(rows, arrays) != check["stats"]:
        raise ValueError("pooled camera errors differ from pixel samples")
    return doc
