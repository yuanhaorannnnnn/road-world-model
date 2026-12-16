"""Choose a survey orbit for every indexed building with Blender's CPU BVH.

    python -m tools.corridor.parcel_views GEOMETRY DESTINATION

Read face-level identities from the very same objects that the user can
pick. A sparse screen-space sample ranks camera proposals; it does not
measure survey coverage, and no object is hidden for a better score.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from .visit_views import Blocks, STREET_LAYERS

UP = np.array([0.0, 0.0, 1.0])
SHAPE = (15, 9)
GRID = np.stack(
    np.meshgrid(np.linspace(-0.82, 0.82, SHAPE[0]), np.linspace(-0.462, 0.462, SHAPE[1])), axis=2
).reshape(-1, 2)


def fingerprint(folder):
    labels = (*STREET_LAYERS, "architecture", "trees", "avenues", "capture")
    state = sha256(b"roadworld.parcel-views.scenery.v2")
    for tag in labels:
        file = folder / (tag + ".json")
        if file.is_file():
            state.update(tag.encode())
            state.update(sha256(file.read_bytes()).digest())
    return state.hexdigest()


def _orient(row):
    record = row["parcel"]
    lo, hi = np.asarray(record["bounds_m"])
    hull = np.asarray(record["hull_m"])
    foot = np.array(record["anchor_m"])
    span = hi - lo
    # Use a central point for thin or concave solids, and reserve less
    # space for the measured basement than the visible roof and façade.
    focus = (lo + hi) * 0.5
    focus[:2] = 0.66 * focus[:2] + 0.34 * foot
    focus[2] += min(4.0, max(0.25, span[2] * 0.119))
    preferred = np.array(record["approach_m"]) - foot
    az = math.atan2(preferred[1], preferred[0])
    angles = az + np.radians(np.array([0, -28, 28, -59, 59, 88, -88, 132, -132, 180, 14, -14]))
    base = lo[2] + min(3.4, span[2] * 0.19)
    body = np.vstack([np.c_[hull, np.full(len(hull), z)] for z in (base, hi[2])]) - focus
    for elevation in (19, 36, 55, 69, 81, 88):
        a = math.radians(elevation)
        for k, angle in enumerate(angles):
            toward = np.array([math.cos(angle) * math.cos(a), math.sin(angle) * math.cos(a), math.sin(a)])
            right = np.cross(UP, toward)
            right /= np.linalg.norm(right)
            vertical = np.cross(toward, right)
            lens = 33.0
            needed = np.maximum(abs(body @ right) / 0.759, abs(body @ vertical) / 0.441)
            depth = needed * lens / 18.0 + body @ toward
            length = np.clip(max(9.0, np.max(depth)), 9.0, 124.0)
            eye = focus + length * toward
            lens = min(lens, max(19.0, 18.0 * np.min((length - body @ toward) / np.maximum(0.01, needed))))
            dirs = -toward + (GRID[:, 0, None] * right + GRID[:, 1, None] * vertical) * 18.0 / lens
            dirs /= np.linalg.norm(dirs, axis=1)[:, None]
            affinity = 0.5 + 0.5 * math.cos(angle - az)
            bias = (
                0.046 * affinity
                + 0.014 * max(0.0, math.cos(angle - 3.68))
                - 0.043 * (elevation - 19) / 36.0
            )
            yield eye, focus, lens, dirs, bias


def frame(bvh, owners, key, row):
    from mathutils import Vector

    best = -999.0
    initial = None
    total = 0
    count = 0
    for eye, target, lens, dirs, prior in _orient(row):
        # A nearly vertical second pass is for difficult occlusion only.
        # Favour a readable street front over the larger projected roof.
        if total == 36 and count >= 13:
            break
        total += 1
        position = Vector(eye)
        hits = walls = 0
        if bvh.find_nearest(position, 0.524)[-1] is not None:
            prior -= 0.65
        if bvh.ray_cast(position, Vector((0, 0, 1)), 147.0)[-1] is not None:
            prior -= 0.34
        for direction in dirs:
            _, normal, index, d = bvh.ray_cast(position, Vector(direction), 183.0)
            if index is not None and owners[index] == key:
                hits += 1
                if abs(normal.z) < 0.52:
                    walls += 1
        if initial is None:
            initial = hits
        score = (0.87 * hits + 0.47 * walls) / len(dirs) + prior
        if hits == 0:
            score -= 1.1
        if score > best:
            best = score
            choice = dict(eye=eye.round(5).tolist(), target=target.round(5).tolist(), lens=round(lens, 4))
            count = hits
            upright = walls
    return dict(pose=choice, samples=len(GRID), first=initial, visible=count, upright=upright, trials=total)


def grouping(records):
    bins = defaultdict(list)
    for row in records:
        xy = np.asarray(row["parcel"]["anchor_m"])
        bins[tuple(np.rint(xy / 129.0).astype(int))].append(row)
    return list(bins.items())


def read_parcels(folder):
    return [r for r in json.loads((folder / "architecture.json").read_bytes()) if "parcel" in r]


def combine(folder, destination, parts):
    """Merge disjoint, complete camera shards in source order, or reject them."""
    signature = fingerprint(folder)
    records = read_parcels(folder)
    bins = grouping(records)
    views = {}
    for index, path in enumerate(parts):
        doc = json.loads(path.read_bytes())
        if doc.get("inputs_sha256") != signature or doc.get("partition") != [index, len(parts)]:
            raise ValueError("Camera shards are out of order or based on a different district")
        keys = {r["id"] for _, rows in bins[index :: len(parts)] for r in rows}
        if set(doc["items"]) != keys or keys.intersection(views):
            raise ValueError("Missing or duplicated parcel camera")
        views.update(doc["items"])
    ordered = {r["id"]: views[r["id"]] for _, rows in bins for r in rows}
    if len(records) != len(ordered):
        raise ValueError("Duplicate building label")
    with destination.open("x") as f:
        json.dump(dict(inputs_sha256=signature, items=ordered), f, separators=(",", ":"), allow_nan=False)


def prepare(folder, destination, limit=None, partition=None):
    import bpy  # noqa: F401  (initialise mathutils in the Blender Python wheel)

    start = time.monotonic()
    signature = fingerprint(folder)
    blocks = Blocks(folder)
    records = read_parcels(folder)
    places = json.loads((folder / "places.json").read_bytes())
    labels = {v["id"]: i for i, v in enumerate(records)}
    for row in records:
        if row.get("interpreted_landmark"):
            labels[places[row["interpreted_landmark"]]["key"]] = labels[row["id"]]
    bins = grouping(records)
    if partition is not None:
        index, count = partition
        if not 0 <= index < count or limit is not None:
            raise ValueError("Use complete, zero-indexed camera partitions")
        bins = bins[index::count]
    views = {}
    for i, (key, items) in enumerate(bins):
        if limit is not None and i >= limit:
            break
        centre = np.array(key) * 129.0
        radius = max(np.linalg.norm(centre - np.array(r["parcel"]["anchor_m"])) for r in items) + 138.0
        bvh, owners = blocks.index(centre, radius, labels=labels)
        for row in items:
            k = row["id"]
            views[k] = frame(bvh, owners, labels[k], row)
        del bvh, owners
        print(i + 1, len(bins), len(views), round(time.monotonic() - start, 1), flush=True)
    if fingerprint(folder) != signature:
        raise ValueError("District changed during the camera build")
    result = dict(inputs_sha256=signature, items=views)
    if partition is not None:
        result["partition"] = partition
    with destination.open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int)
    mode.add_argument("--partition", type=int, nargs=2, metavar=("INDEX", "COUNT"))
    mode.add_argument("--combine", type=Path, nargs="+")
    opts = parser.parse_args()
    if opts.combine:
        combine(opts.geometry, opts.out, opts.combine)
    else:
        prepare(opts.geometry, opts.out, opts.limit, opts.partition)
