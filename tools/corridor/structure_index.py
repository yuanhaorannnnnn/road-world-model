"""Bind the register, triangle ownership, opening proposals and visit cameras."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from roadworld.district.geometry import primitives, verified
from roadworld.district.structures import SCHEMA, ownership, audit
from .parcel_views import fingerprint


def read(path):
    return json.loads(path.read_bytes())


def source(root, folder):
    path = folder / "building-register.json"
    if not path.is_file():
        return None
    receipt = read(path)
    dataset = Path(root) / "data" / "BAU550OD5501.csv"
    if sha256(dataset.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("Building index and register come from different editions")
    return receipt


def _footprints(site, origin):
    """Keep holes and disjoint footprints, not the convex framing hull."""
    from .buildings import inventory
    from .construction import parts
    import numpy as np

    def ring(points):
        return np.asarray(points.coords)[:-1, :2].round(4).tolist()

    return {
        b.key: [
            [ring(poly.exterior), *[ring(line) for line in poly.interiors]]
            for poly in parts(b.footprint)
            if poly.geom_type == "Polygon"
        ]
        for b in inventory(site, origin)
        if b.category.startswith("BB")
    }


def bind(folder, destination, views, receipt, site, origin):
    inputs = fingerprint(folder)
    register = read(views)
    if register["inputs_sha256"] != inputs:
        raise ValueError("Recompute building cameras after geometry changes")
    blocks = read(folder / "buildings.json")
    places = read(folder / "places.json")
    choices = register["items"]
    records = {}
    proposals = {}
    outlines = _footprints(site, origin)
    for building in read(folder / "architecture.json"):
        if "parcel" not in building:
            continue
        gid = building["id"]
        parcel = building["parcel"]
        if gid in records or gid not in choices:
            raise ValueError("Unknown or duplicated building")
        row = {
            k: parcel[k]
            for k in (
                "addresses",
                "registry",
                "registry_offset_m",
                "survey_m",
                "anchor_m",
                "approach_m",
                "bounds_m",
                "area_m2",
            )
        }
        for k in ("id", "egid", "rectified", "planes", "opening_candidates", "pixels", "observed"):
            row[k] = building[k]
        row["checked_planes"] = building.get("checked_planes", 0)
        for key in ("inferred_recesses", "continued_finish"):
            if key in building:
                row[key] = building[key]
        row["framing"] = choices[gid]
        row["footprint_m"] = outlines[gid]
        if building.get("interpreted_landmark"):
            asset = places[building["interpreted_landmark"]]
            row.update(whole=True, triangles=asset["faces"])
        else:
            asset = blocks[building["block"]]
        row.update(block=asset["key"], model_sha256=asset["sha256"])
        if building.get("proposals"):
            proposals[gid] = building["proposals"]
        records[gid] = row
    if set(records) != set(choices):
        raise ValueError("Camera labels and building labels are inconsistent")
    counts = Counter()
    for asset in blocks.values():
        parts = primitives(verified(folder, asset))
        counts.update(ownership(asset["key"], parts, records))
    for key, record in records.items():
        if not record.get("whole"):
            record["triangles"] = counts[key]
        if not record["triangles"]:
            raise ValueError(f"No tagged geometry for {key}")
    name = "buildings/openings.json"
    raw = json.dumps(
        dict(schema="roadworld.opening-proposals.v1", items=proposals),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    (destination / "buildings").mkdir(exist_ok=True)
    (destination / name).write_bytes(raw)
    sheet = dict(key=name, bytes=len(raw), sha256=sha256(raw).hexdigest())
    table = dict(
        schema=SCHEMA,
        source=receipt,
        openings=sheet,
        geometry_sha256=inputs,
        views_sha256=sha256(views.read_bytes()).hexdigest(),
        items=sorted(records.values(), key=lambda x: (x["survey_m"], x["id"])),
    )
    return table, audit(table, counts, raw)
