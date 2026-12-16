"""Per-axis samples of distinct street layers, without driving assumptions."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import numpy as np

from roadworld.district.axis import SCHEMA, COLUMNS, STEP, counts, unpack
from roadworld.district.geometry import primitives
from roadworld.scene import RoadSurface
from .diagnostics import _height_query


def vertical(points, blocks, read, *, asphalt_only):
    """Highest intersection with the given layer. Keep empty cells as NaN."""
    height = np.full(len(points), -np.inf)
    order = np.argsort(points[:, 0])
    east = points[order, 0]
    # Keep the surface below the rail overlays, just as for road paint.
    # "Ballast" is the cadastre's ground parcel. "Shingle" is the raised bed.
    skip = {"Paint", "Metal", "Iron", "Bright", "Rubber", "Timber",
            "Railhead", "Railweb", "Crosstie", "Shingle"}
    for block in blocks:
        a, b = np.asarray(block["bounds"])[:, :2]
        left = np.searchsorted(east, a[0] - 0.01)
        right = np.searchsorted(east, b[0] + 0.01, side="right")
        group = order[left:right]
        if not len(group):
            continue
        y = points[group, 1]
        where = group[(y >= a[1] - 0.01) & (y <= b[1] + 0.01)]
        if not len(where):
            continue
        for part in primitives(read(block)):
            if (asphalt_only and part.label != "Asphalt") or part.label in skip:
                continue
            probe = _height_query(points[where], part.xyz.astype(float), part.indices.astype("i4"))
            height[where] = np.maximum(height[where], probe)
    height[~np.isfinite(height)] = np.nan
    return height


def geometry(points, layers, read):
    return np.column_stack(
        [
            vertical(points, layers[k], read, asphalt_only=k != "ground")
            for k in ("ground", "fringe", "buildings")
        ]
    )


def write(samples, branches, dest):
    """One local binary asset. This is not a fifth trajectory."""
    raw = np.ascontiguousarray(samples, dtype="<f8").tobytes()
    name = "survey/axis-sections.bin"
    header = dict(
        schema=SCHEMA,
        columns=COLUMNS,
        rows=len(samples),
        encoding="float64-le",
        step_m=STEP,
        key=name,
        bytes=len(raw),
        sha256=sha256(raw).hexdigest(),
    )
    unpack(header, branches, raw)
    path = Path(dest) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
    return header


def attach(city, diagnostics, doc):
    points = Path(diagnostics) / "axis-sections.npy"
    expected = any("supplement_hits" in r for r in doc["proof"]["branches"])
    if not points.exists() and not expected:
        return
    if points.is_symlink() or not points.is_file():
        raise ValueError("Missing survey sections")
    header = write(np.load(points, allow_pickle=False), doc["proof"]["branches"], city)
    doc["proof"]["axis_sections"] = header
    return header


def audit(doc, read, coverage):
    proof = doc["proof"]
    header = proof["axis_sections"]
    a = unpack(header, proof["branches"], read(header))
    xy = np.ascontiguousarray(a[:, 1:3])
    surface = geometry(xy, doc["layers"], read)
    contact, _ = RoadSurface(coverage).heights(xy)
    if not np.array_equal(contact, a[:, 7], equal_nan=True):
        raise ValueError("Contact coverage differs from sampled survey")
    if not np.array_equal(surface, a[:, 3:6], equal_nan=True):
        raise ValueError("Rendered layer differs from sampled survey")
    # The aerial strip is read from preprocessed source tiles offline.
    # Packaged LOD selection is different. Report its stored counts only.
    extra = ~np.isfinite(surface[:, 0]) & np.isfinite(surface[:, 1:]).any(axis=1)
    return dict(
        branches=len(proof["branches"]),
        samples=len(xy),
        **counts(a),
        distinct_xy=len(np.unique(xy, axis=0)),
        supplemental_xy=len(np.unique(xy[extra], axis=0)),
        aerial_resampled=False,
    )
