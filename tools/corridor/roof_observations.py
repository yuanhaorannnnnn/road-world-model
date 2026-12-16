"""All vertical intersections and paired orthographic views of a mesh.

The ray list, highest view and lowest view depend only on geographic bounds
and the raw L14 mesh. Neither the authored model nor a height prior is used
to decide which observed surface to display.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numba import njit

from roadworld.district.roofline import ACCURACY, SIZE


@njit(cache=True)
def intersections(xy, xyz, faces):
    """Return the same intersections as _height_query, including lower layers."""
    index = []
    heights = []
    order = np.argsort(xy[:, 0])
    east = xy[order, 0]
    for ia, ib, ic in faces:
        a, b, c = xyz[ia], xyz[ib], xyz[ic]
        ux, uy = b[0] - a[0], b[1] - a[1]
        vx, vy = c[0] - a[0], c[1] - a[1]
        det = ux * vy - uy * vx
        if abs(det) < 1.0e-9:
            continue
        xmin, xmax = min(a[0], b[0], c[0]), max(a[0], b[0], c[0])
        ymin, ymax = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
        for j in range(np.searchsorted(east, xmin), np.searchsorted(east, xmax, side="right")):
            i = order[j]
            x, y = xy[i, 0], xy[i, 1]
            if y < ymin or y > ymax:
                continue
            u = ((x - a[0]) * vy - (y - a[1]) * vx) / det
            v = (ux * (y - a[1]) - uy * (x - a[0])) / det
            if u >= 0 and v >= 0 and u + v <= 1.0:
                index.append(i)
                heights.append(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))
    return np.asarray(index, dtype=np.int64), np.asarray(heights, dtype=np.float64)


def group_hits(index, values, size):
    """Descending order. Suppress coincident edges; never discard a silhouette."""
    order = np.lexsort((-values, index))
    r, z = index[order], values[order]
    keep = np.ones(len(order), dtype=bool)
    if len(order):
        keep[1:] = (r[1:] != r[:-1]) | (np.diff(z) < -ACCURACY)
    rows = np.bincount(r[keep], minlength=size)
    return rows, z[keep]


def along(tiles, xy):
    import shapely

    keys = sorted(k for k in tiles.selected if k.level == 14)
    spatial = shapely.STRtree(shapely.points(xy))
    ids = [np.empty(0, dtype=np.int64)]
    z = [np.empty(0, dtype=np.float64)]
    for key in keys:
        block = spatial.query(shapely.box(*tiles.selected[key].bbox).buffer(0.2))
        if not len(block):
            continue
        for p in tiles.read(key):
            rows, heights = intersections(xy[block], p.enu.astype(float), p.faces)
            ids.append(block[rows])
            z.append(heights)
    return group_hits(np.concatenate(ids), np.concatenate(z), len(xy))


def views(projector, west, south, span, pixels=SIZE):
    """North-up image pair in a common raster. The code never inpaints a hole."""
    import shapely
    from .reproject import _draw

    cell = span / pixels
    extent = shapely.box(west, south, west + span, south + span)
    corner = np.array([west + cell / 2, south + span - cell / 2, 0.0])
    high, low = np.full((2, pixels, pixels), -np.inf, np.float32)
    frame = np.zeros((2, pixels, pixels, 3), dtype=np.uint8)
    for key in projector.tiles.near(extent, 14):
        for j, patch in enumerate(projector.tiles.read(key)):
            v = (patch.enu.astype(float) - corner) * np.array([1.0 / cell, -1.0 / cell, 1.0])
            source = projector.photos(key)[j]
            for z, out in ((high, frame[0]), (low, frame[1])):
                _draw(v, patch.uv, patch.faces, source, out, z, -np.inf, np.inf)
                v[:, 2] *= -1
    missing = ~np.isfinite(high)
    if not np.array_equal(missing, ~np.isfinite(low)):
        raise ValueError("A ray cannot hit only one of the two projections")
    if missing.any():
        y, x = np.where(missing)
        stripes = np.where(((x + y) % 14 < 3)[:, None], [56, 69, 81], [26, 36, 47])
        frame[:, missing] = stripes
    high[missing] = low[missing] = np.nan
    return frame, high, -low


def plates(tiles, buildings, dest, progress):
    from .reproject import OrthoProjector
    from .buildings import _jpeg

    # Reduce churn in the image cache by visiting adjacent parcels together.
    proj = OrthoProjector(tiles)
    folder = Path(dest) / "roof-views"
    folder.mkdir()
    order = sorted(buildings, key=lambda b: tuple(np.floor(b.footprint.bounds[:2] / np.array([92, 81]))))
    for i, b in enumerate(order):
        bounds = np.array(b.footprint.bounds).reshape(2, 2)
        span = round(max(SIZE * 0.075, (bounds[1] - bounds[0]).max() * 1.32 + 6.2), 6)
        a, d = np.round(bounds.mean(0) - 0.5 * span, 6)
        record = folder / (b.key + ".json")
        file = folder / (b.key + ".jpg")
        pair, high, low = views(proj, a, d, span)
        raw = _jpeg(np.concatenate(pair, axis=1))
        row = dict(
            id=b.key,
            key="buildings/sky-" + b.key + ".jpg",
            region=[a, d, span],
            valid=int(np.isfinite(high).sum()),
            bytes=len(raw),
            sha256=sha256(raw).hexdigest(),
        )
        file.write_bytes(raw)
        record.write_text(json.dumps(row, separators=(",", ":")))
        if (i + 1) % 100 == 0:
            progress(("roof views", i + 1, len(order)))
    progress(("roof views", len(order), len(order)))
