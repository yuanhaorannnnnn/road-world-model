"""Prepare a classified survey inventory for the district builder.

Use native integer source coordinates until subtracting the local origin.
Do not project metre-scale features in float32 at national eastings.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
import shapely


POINT = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("class", "u1"),
    ("intensity", "<u2"), ("strip", "<u2"), ("echo", "u1"),
])


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_tile(folder, row, key):
    if Path(key).name != key:
        raise ValueError("Invalid survey tile name")
    path = Path(folder) / key
    digest = row["asset"].get("file:checksum") or row["asset"]["checksum:multihash"]
    if not digest.startswith("1220") or sha256(path) != digest[4:].lower():
        raise ValueError(f"Official tile checksum mismatch for {key}")
    return path


@contextmanager
def _lidar(path):
    import laspy

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            info, = [i for i in z.infolist() if i.filename.lower().endswith(".las")]
            if info.file_size > 750_000_000:
                raise ValueError("Unexpected LAS size")
            with laspy.open(io.BytesIO(z.read(info))) as data:
                yield data
    else:
        # Single-threaded LAZ processing keeps resource use predictable.
        with laspy.open(path, laz_backend=laspy.LazBackend.Lazrs, read_evlrs=False) as data:
            yield data


def crop_source(path, area, origin):
    shapely.prepare(area)
    chunks = []
    with _lidar(path) as data:
        total = data.header.point_count
        minimum, maximum = data.header.mins[:2], data.header.maxs[:2]
        if not area.intersects(shapely.box(*minimum, *maximum)):
            return np.empty(0, dtype=POINT), total
        for rows in data.chunk_iterator(800_000):
            east = np.asarray(rows.x)
            north = np.asarray(rows.y)
            keep = (np.asarray(rows.withheld) == 0) & shapely.intersects_xy(area, east, north)
            if not np.any(keep):
                continue
            a = np.empty(keep.sum(), dtype=POINT)
            a["x"] = east[keep] - origin[0]
            a["y"] = north[keep] - origin[1]
            a["z"] = np.asarray(rows.z)[keep] - origin[2]
            a["class"] = np.asarray(rows.classification)[keep]
            a["strip"] = np.asarray(rows.point_source_id)[keep]
            a["intensity"] = np.asarray(rows.intensity)[keep]
            a["echo"] = np.asarray(rows.return_number)[keep]
            chunks.append(a)
    return (np.concatenate(chunks) if chunks else np.empty(0, dtype=POINT)), total


def cache_survey(site, origin, out, *, radius=130., allow_missing=False):
    """Per-tile cache, with explicit source hash and region to avoid silent reuse."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    area = site.region.buffer(radius)
    fingerprint = hashlib.sha256(area.wkb + np.asarray(origin, dtype="<f8").tobytes()).hexdigest()
    files = []
    for key, row in sorted(site.tiles.items()):
        if row["group"] != "swisssurface3d":
            continue
        if allow_missing and not (site.data / key).is_file():
            continue
        src = verified_tile(site.data, row, key)
        data = out / (row["id"] + ".npy")
        doc = data.with_suffix(".json")
        record = dict(schema="roadworld.point-crop.v1", region=fingerprint,
                      source=key, sha256=row["asset"]["file:checksum"][4:].lower())
        if doc.exists() and data.exists():
            saved = json.loads(doc.read_bytes())
            if (all(saved.get(k) == v for k, v in record.items())
                    and sha256(data) == saved.get("output_sha256")):
                files.append(data)
                continue
        cloud, n = crop_source(src, area, origin)
        np.save(data, cloud)
        classes, counts = np.unique(cloud["class"], return_counts=True)
        stats = dict(record, output_sha256=sha256(data), total_points=n, retained=len(cloud),
                     classes=dict(zip(classes.tolist(), counts.tolist())))
        doc.write_text(json.dumps(stats, indent=2, sort_keys=True))
        files.append(data)
        print("Cropped", row["id"], n, len(cloud), flush=True)
    if not files:
        raise ValueError("No measured data in this district")
    return files


def flight_split(points, origin):
    """Make a same-campaign check set before any height estimation.

    Prefer a different flight line within each 100 m grid square. Where a
    5 m patch lacks either this flight line or alternatives, keep 1/7 of
    planimetric centimetre cells by a stable hash. Report these checks
    separately. Identical horizontal locations share the same hash.
    """
    # Coordinates before recentering, clamped to millimetres just for binning.
    x = np.rint((np.asarray(points["x"], float) + origin[0]) * 1000).astype(np.int64)
    y = np.rint((np.asarray(points["y"], float) + origin[1]) * 1000).astype(np.int64)
    if np.any(x < 0) or np.any(y < 0) or np.any(x >= 4_000_000_000) or np.any(y >= 4_000_000_000):
        raise ValueError("Expected national projected coordinates")
    block = (x // 100_000) * 40001 + y // 100_000
    tile = (x // 5000) * 800001 + y // 5000
    code = block * 65536 + points["strip"].astype(np.int64)
    keys, counts = np.unique(code, return_counts=True)
    # Sort by block, larger population first, smaller strip id as tie-break.
    ordered = keys[np.lexsort((keys, -counts, keys // 65536))]
    _, start, n_strips = np.unique(ordered // 65536, return_index=True, return_counts=True)
    reserved = ordered[start[n_strips >= 2] + 1]
    val = np.isin(code, reserved, kind="sort")
    _, cells = np.unique(tile, return_inverse=True)
    total = np.bincount(cells)
    test = np.bincount(cells[val], minlength=len(total))
    paired = ((test > 0) & (test < total))[cells]
    fallback = (((x // 10) * 73856093 ^ (y // 10) * 19349663) % 7 == 0)
    group = np.where(paired, val, 2 * fallback).astype("u1")
    return group
