"""Sample roof transects for the building drawer, independently of cameras.

The source columns are made from local GIS files during reconstruction.
The display column is made from the delivered GLBs and can be regenerated
on a second machine without access to GIS data, Blender or a GPU.
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from roadworld.district import roofline
from roadworld.district.geometry import primitives, verified
from roadworld.district.structures import spans
from .diagnostics import _height_query


def long_section(footprint):
    """Longest axis of the minimum rectangle, through an interior point.

    Keep disconnected parts and inner holes in their true positions. A
    gap in the *footprint* can have a continuous roof above it, and vice versa.
    """
    import shapely

    box = footprint.minimum_rotated_rectangle
    steps = np.diff(np.asarray(box.exterior.coords)[:, :2], axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    dirs = steps / lengths[:, None]
    dirs[(dirs[:, 0] < -1e-10) | ((abs(dirs[:, 0]) <= 1e-10) & (dirs[:, 1] < 0))] *= -1
    choices = np.flatnonzero(lengths >= lengths.max() - 1e-7)
    u = dirs[max(choices, key=lambda i: tuple(dirs[i].round(8)))]
    centre = np.array(footprint.representative_point().coords[0])[:2]
    segment = shapely.LineString([centre - u * lengths.max() * 2, centre + u * lengths.max() * 2])
    along = (shapely.get_coordinates(segment.intersection(footprint)) - centre) @ u
    if len(along) < 2 or np.ptp(along) < 1e-6:
        raise ValueError("Degenerate survey transect")
    return centre + np.array([along.min(), along.max()])[:, None] * u


def layout(items):
    from .silk_mill import KEY, bind

    lines, positions = [], []
    pos = 0
    for building in items:
        spans_xy = [long_section(building.footprint)]
        # Supplements are separate from the all-city automatic profile.
        if building.key == KEY:
            t = bind(building, None)
            spans_xy.extend(t.at([-16.64, 40.56], v, 0)[:, :2] for v in (6.0, 13.0, 22.0))
        for j, (a, b) in enumerate(spans_xy):
            a, b = np.round([a, b], 9)
            length = math.dist(a, b)
            n = math.ceil(length / roofline.STEP) + 1
            lines.append(
                dict(
                    id=building.key,
                    tag="span" if not j else f"section-{j}",
                    a=a.tolist(),
                    b=b.tolist(),
                    start=pos,
                    count=n,
                )
            )
            field = np.full((n, len(roofline.COLUMNS)), np.nan, dtype="<f8")
            field[:, 0] = np.linspace(0, length, n)
            field[:, 1:3] = np.linspace(a, b, n)
            positions.append(field)
            pos += n
    return lines, np.concatenate(positions)


def _groups(lines):
    groups = defaultdict(list)
    for line in lines:
        groups[line["id"]].append(np.arange(line["start"], line["start"] + line["count"]))
    return {gid: np.concatenate(rows) for gid, rows in groups.items()}


def solid(items, lines, xy):
    from .buildings import _rings

    out = np.full(len(xy), -np.inf)
    groups = _groups(lines)
    for b in items:
        ids = groups[b.key]
        local = xy[ids]
        for rings in b.roofs:
            face = _rings(rings)
            if face is not None:
                points = face[-1]
                tri = np.arange(len(points), dtype=np.int32).reshape(-1, 3)
                z = _height_query(local, points, tri)
                out[ids] = np.maximum(out[ids], z)
    out[~np.isfinite(out)] = np.nan
    return out


def merge_lidar(xy, samples, cloud):
    """Nearest in plan; use only classification 6, including across tile edges."""
    keep = cloud["class"] == 6
    if not keep.any():
        return
    pts = np.column_stack([cloud[axis][keep] for axis in "xy"]).astype(float)
    lo, hi = pts.min(axis=0) - roofline.RADIUS, pts.max(axis=0) + roofline.RADIUS
    ids = np.flatnonzero(((xy >= lo) & (xy <= hi)).all(axis=1))
    if not len(ids):
        return
    q = xy[ids]
    distance, idx = cKDTree(pts).query(q, distance_upper_bound=np.nextafter(roofline.RADIUS, np.inf))
    best = np.hypot(samples[ids, 1], samples[ids, 2])
    good = (distance <= roofline.RADIUS) & (~np.isfinite(best) | (distance < best))
    chosen = ids[good]
    samples[chosen, 1:] = pts[idx[good]] - q[good]
    samples[chosen, 0] = cloud["z"][keep][idx[good]]


def collect(site, origin, cache, dest, progress=lambda *args: None):
    from .buildings import inventory
    from .cloud import sha256 as file_sha256
    from .roof_observations import along, plates
    from .tiles import Tiles

    sources = {"mesh": file_sha256(site.root / "mesh" / "hashes.json")}
    for path in sorted(site.data.glob("roof-*.geojson")):
        sources[path.stem + ".meta.json"] = file_sha256(path)
    buildings = [b for b in inventory(site, origin) if b.category.startswith("BB")]
    lines, field = layout(buildings)
    xy = np.ascontiguousarray(field[:, 1:3])
    progress(("roofs, survey lines", len(buildings), len(lines), len(xy)))
    field[:, 3] = solid(buildings, lines, xy)
    progress(("roofs, measured solids", int(np.isfinite(field[:, 3]).sum())))
    tiles = Tiles(site, origin)
    freq, heights = along(tiles, xy)
    index = np.cumsum(freq) - freq
    field[freq > 0, 4] = heights[index[freq > 0]]
    progress(("roofs, aerial samples", int(np.isfinite(field[:, 4]).sum())))
    for name, entry in sorted(site.tiles.items()):
        if entry["group"] != "swisssurface3d" or not roofline.POINT.fullmatch(name):
            continue
        file = Path(cache) / (entry["id"] + ".npy")
        rec = json.loads(file.with_suffix(".json").read_bytes())
        checksum = entry["asset"]["file:checksum"]
        if not (
            file.is_file()
            and rec["source"] == name
            and rec["schema"] == "roadworld.point-crop.v1"
            and "1220" + rec["sha256"] == checksum.lower()
            and rec["output_sha256"] == file_sha256(file)
        ):
            raise ValueError("Changed classified building returns")
        sources[name] = rec["sha256"]
        merge_lidar(xy, field[:, 5:8], np.load(file, mmap_mode="r", allow_pickle=False))
    progress(("roofs, class 6", int(np.isfinite(field[:, 5]).sum())))
    if not any(roofline.POINT.fullmatch(k) for k in sources):
        raise ValueError("Roof comparison requires the 2024 building returns")
    # Raw measurement cache only. Do not bake an earlier display mesh here.
    digest = sha256(field.tobytes()).hexdigest()
    header = dict(lines=lines, sources=sources, digest=digest, origin_m=np.array(origin, float).tolist())
    path = Path(dest) / "roof-profiles.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, header=json.dumps(header, separators=(",", ":")), field=field)
    with (Path(dest) / "roof-crossings.npz").open("xb") as f:
        np.savez_compressed(f, freq=freq, heights=heights)
    plates(tiles, buildings, dest, progress)
    return path


def sample_model(buildings, lines, xy, load):
    """Intersect only triangles owned by this building, even on a shared GLB."""
    groups = _groups(lines)
    blocks = defaultdict(dict)
    for record in buildings:
        blocks[record["block"]][record["id"]] = record
    out = np.full(len(xy), -np.inf)
    for key, owners in blocks.items():
        whole = [gid for gid, row in owners.items() if row.get("whole")]
        if whole and len(owners) != 1:
            raise ValueError("A single-building asset has more than one owner")
        for part in load(key):
            runs = [(0, len(part.indices), whole[0])] if whole else spans(part)
            for lo, hi, gid in runs:
                if gid not in owners:
                    raise ValueError("Unexpected building in roof sample")
                ids = groups[gid]
                values = _height_query(xy[ids], part.xyz.astype(float), part.indices[lo:hi].astype("i4"))
                out[ids] = np.maximum(out[ids], values)
    out[~np.isfinite(out)] = np.nan
    return out


def check_sources(recorded, sources):
    expected = {
        name: row["sha256"]
        for name, row in sources.items()
        if (
            name == "mesh"
            or roofline.POINT.fullmatch(name)
            or (name.startswith("roof-") and name.endswith(".meta.json"))
        )
    }
    if expected != recorded:
        raise ValueError("Roof surveys differ from the provenance ledger")


def _model(doc, lines, field, read):
    refs = {r["key"]: r for label in ("buildings", "places") for r in doc["layers"].get(label, ())}
    return sample_model(
        doc["structures"]["items"], lines, field[:, 1:3], lambda key: primitives(read(refs[key]))
    )


def attach(city, diagnostics, doc, sources, origin):
    cache = Path(diagnostics) / "roof-profiles.npz"
    if not cache.exists():
        return None
    if cache.is_symlink() or not cache.is_file() or not doc.get("structures"):
        raise ValueError("Cannot link roof measurements to this package")
    with np.load(cache, allow_pickle=False) as bundle:
        info = json.loads(str(bundle["header"]))
        field = bundle["field"]
    if not (
        info["origin_m"] == np.array(origin, float).tolist()
        and sha256(field.tobytes()).hexdigest() == info["digest"]
        and field.dtype == np.dtype("<f8")
        and field.ndim == 2
        and field.shape[1] == len(roofline.COLUMNS)
        and np.isnan(field[:, -1]).all()
    ):
        raise ValueError("Inconsistent survey coordinates or cached fields")
    check_sources(info["sources"], sources)
    lines = info["lines"]
    field[:, -1] = _model(doc, lines, field, lambda row: verified(city, row))
    with np.load(Path(diagnostics) / "roof-crossings.npz", allow_pickle=False) as bundle:
        freq = bundle["freq"]
        heights = bundle["heights"]
    if len(freq) != len(field) or np.any(freq < 0) or freq.sum() != len(heights):
        raise ValueError("Incomplete vertical samples")
    for line in lines:
        part = slice(line["start"], line["start"] + line["count"])
        line["hits"] = roofline.counts(field[part])
        line["peak"] = roofline.peak(field[part])
        line["multiple"] = int(np.sum(freq[part] > 1))
    raw = field.tobytes()
    link = dict(
        schema=roofline.SCHEMA,
        key=roofline.NAME,
        sha256=sha256(raw).hexdigest(),
        bytes=len(raw),
        encoding="float64-le",
        rows=len(field),
        columns=roofline.COLUMNS,
        coverage=roofline.COVERAGE,
        lines=lines,
        radius_m=roofline.RADIUS,
        step_m=roofline.STEP,
        mesh_level=14,
        classification=6,
        sources=info["sources"],
    )
    roofline.unpack(link, doc["structures"]["items"], raw)
    prefix = np.cumsum(np.r_[0, freq], dtype="<u4")
    rays = prefix.tobytes() + heights.astype("<f8", copy=False).tobytes()
    link["crossings"] = dict(
        encoding="uint32-prefix-float64-le",
        merge_m=roofline.ACCURACY,
        entries=len(heights),
        key="buildings/roof-crossings.bin",
        bytes=len(rays),
        sha256=sha256(rays).hexdigest(),
    )
    roofline.stack(link, field, rays)
    folder = Path(diagnostics) / "roof-views"
    link["size"] = roofline.SIZE
    link["plates"] = [json.loads(path.read_bytes()) for path in sorted(folder.glob("*.json"))]
    roofline.validate_views(link, doc["structures"]["items"], lambda *_: None)
    (Path(city) / "buildings").mkdir(parents=True, exist_ok=True)
    for record in link["plates"]:
        pic = (folder / (record["id"] + ".jpg")).read_bytes()
        if len(pic) != record["bytes"] or sha256(pic).hexdigest() != record["sha256"]:
            raise ValueError("Changed aerial view")
        with (Path(city) / record["key"]).open("xb") as f:
            f.write(pic)
    with (Path(city) / link["crossings"]["key"]).open("xb") as f:
        f.write(rays)
    dest = Path(city) / link["key"]
    dest.parent.mkdir(exist_ok=True)
    with dest.open("xb") as f:
        f.write(raw)
    doc["structures"]["profiles"] = link
    return link


def audit(doc, read, sources):
    table = doc["structures"]
    link = table["profiles"]
    check_sources(link["sources"], sources)
    field = roofline.unpack(link, table["items"], read(link))
    values = _model(doc, link["lines"], field, read)
    if not np.array_equal(values, field[:, -1], equal_nan=True):
        raise ValueError("Displayed roof differs from packaged building triangles")
    freq, heights = roofline.stack(link, field, read(link["crossings"]))
    roofline.validate_views(link, table["items"], lambda *_: None)
    from io import BytesIO
    from PIL import Image

    for plate in link["plates"]:
        with Image.open(BytesIO(read(plate))) as im:
            if im.format != "JPEG" or im.size != (2 * roofline.SIZE, roofline.SIZE):
                raise ValueError("Invalid pair of aerial images")
            im.load()
    result = roofline.report(link, field)
    result["all_sections"] = {
        "views": len(link["plates"]),
        "rays": len(freq),
        "crossings": len(heights),
        "multi_hit": int((freq > 1).sum()),
        "empty": int((freq == 0).sum()),
    }
    return result
