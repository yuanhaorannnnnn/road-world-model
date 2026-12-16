"""Bind visually traceable rows to the municipal two-wheeler parking survey.

Addresses and capacities are city attributes. Row endpoints are hand read in
a north-up metric orthoplane. Hardware, occupancy, heading and paint are
illustrative. Include rejected locations in the report. Never move a rack
into a different bay because the first footprint did not fit.
"""

from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, Point, LineString

from .cycle_checks import counts
from .cycle_shapes import FRONT, KINDS
from .cycle_hardware import templates, on_grade, bicycle, hardware, lock
from .construction import unit
from roadworld.scene import file_sha256


CREDIT = "https://data.stadt-zuerich.ch/dataset/geo_zweiradparkierung"
FINISH = (
    "263338",
    "1f5264",
    "d69e37",
    "c6b9a1",
    "29473f",
    "ac3c2c",
    "263039",
    "696857",
    "7f9a9c",
    "274771",
    "704034",
    "c5c6bc",
    "1a5e59",
    "372f31",
    "753344",
    "36518d",
)


def _records(path, features):
    source = {}
    for feature in features:
        p = feature["properties"]
        ident = int(p["id"])
        if p["id"] != ident or ident in source:
            raise ValueError("Duplicate or non-integral parking id")
        source[ident] = feature
    count = Counter()
    with Path(path).open("r", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            index = int(row["parking_id"])
            if index not in source:
                raise ValueError(f"Missing parking site {index}")
            original = source[index]
            p = original["properties"]
            coord = np.array([row["east_m"], row["north_m"]], float)
            observed = original["geometry"]
            if (
                observed["type"] != "Point"
                or not np.allclose(coord, observed["coordinates"][:2], rtol=0.0, atol=0.001)
                or p["art"] not in {"Velo", "Velo/Motorrad"}
            ):
                raise ValueError(f"Changed parking location or use at {index}")
            n = int(row["stands"])
            count[index] += n
            zone = row["site"]
            ref = row["reference"]
            pts = np.array(
                [[row[position + "_e_m"], row[position + "_n_m"]] for position in ("first", "last")],
                float,
            )
            delta = pts[1] - pts[0]
            pitch = float(np.linalg.norm(delta) / max(1, n - 1))
            turn = float(row["skew_deg"])
            if (
                zone not in {"walk", "bay"}
                or ref not in {"stripe", "both", "mesh", "ortho"}
                or zone == "bay"
                and ref not in {"stripe", "both"}
                or not 1 <= n <= 50
                or not np.isfinite(pts).all()
                or abs(pts).max() > 8.8
                or not 0.90 <= pitch <= 3.0
                or not -30 <= turn <= 30
                or not p.get("anzahl_pp")
                or count[index] * 2 > p["anzahl_pp"]
            ):
                raise ValueError(f"Unusable parking row at {index}")
            yield (original, coord, zone, ref, pts, n, turn)


def _layout(pts, n, skew):
    axis = unit(pts[1] - pts[0])
    t = math.radians(skew)
    u = np.array([axis[1], -axis[0]]) * math.cos(t) + axis * math.sin(t)
    centres = np.linspace(*pts, n) if n > 1 else pts.mean(0, keepdims=True)
    return centres, u, np.array([-u[1], u[0]])


def _footprint(centre, u, v):
    # Envelope of tyres, front basket, rear panniers and handlebars.
    return Polygon(
        [
            centre + x * u + y * v
            for x, y in ((-0.957, -0.495), (0.957, -0.495), (0.957, 0.495), (-0.957, 0.495))
        ]
    )


class Clearance:
    """Visual siting exclusions in ground coordinates. Not a physics collider."""

    def __init__(self, bank, trees, track):
        from .buildings import inventory
        from .tram_grid import CEILING

        s = bank.street
        houses = [b.footprint for b in inventory(s.site, s.origin) if b.category.startswith("BB")]
        entries = [(t["base_m"], 0.28, "tree trunk") for t in trees]
        for row in bank.log:
            role = row["category"]
            if role in ("excluded", "pendant", "railway wire", "catenary", *CEILING):
                continue
            radius = {"seats": 1.13, "bins": 0.48, "fount": 1.5}.get(role, 0.21)
            entries.append((row["local_m"], radius, "street furniture"))
        self.reasons = ["building"] * len(houses) + [r for _, _, r in entries]
        self.blocks = shapely.STRtree(houses + [Point(p[:2]).buffer(d) for p, d, _ in entries])
        self.path = LineString(track.axis.xy - s.origin[:2])
        self.layers = [
            ("route", self.path.buffer(2.7)),
            ("railway or tram", s.tracks.buffer(1.09)),
            ("water", bank.shoreline),
            ("water feature", s.layers["Water"]),
            ("planting", s.layers["Grass"]),
        ]
        self.walk = s.road
        self.area = s.cover
        self.racks = []
        for _, g in self.layers:
            shapely.prepare(g)

    def test(self, box, zone):
        if not self.area.covers(box):
            return "beyond street model"
        for reason, geom in self.layers:
            if geom.intersects(box):
                return reason
        if zone == "walk" and self.walk.intersects(box):
            return "road boundary"
        items = self.blocks.query(box, predicate="intersects")
        if len(items):
            return self.reasons[int(min(items))]
        if any(box.intersection(prev).area > 0.001 for prev in self.racks if prev.intersects(box)):
            return "adjacent row"
        return ""


def _occupants(ident, idx, zone):
    # Occupancy is a reproducible design choice, not an observation.
    key = f"{ident}|{idx}".encode()
    b = sha256(b"shore fittings 1|" + key).digest()
    limit = 71 if zone == "bay" else 96
    # Bags face out and handlebars face away from the opposite bike.
    bags = any(b[1 + j] < limit and KINDS[b[3 + j] % len(KINDS)] == "touring" for j in (0, 1))
    reverse = -1 if bags or b[0] & 1 else 1
    for j, side in enumerate((1, -1)):
        if b[1 + j] >= limit:
            continue
        direction = side * reverse
        kind = KINDS[b[3 + j] % len(KINDS)]
        yield kind, FINISH[b[6 + j] % len(FINISH)], side, direction, (b[8 + j] / 255.0 - 0.5) * 0.044


def _place(bank, parts, clear, record, xy, u, v, seq):
    kind = "classic" if record["site"] == "bay" else "millennium"
    bound = _footprint(xy, u, v)
    reason = clear.test(bound, record["site"])
    slot = dict(
        n=seq,
        xy=np.round(xy, 4).tolist(),
        direction=np.round(u, 8).tolist(),
        hardware=kind,
        illustrative=[],
        route_margin_m=round(clear.path.distance(bound), 4),
    )
    if reason:
        slot["excluded"] = reason
        return slot
    half = 0.4 if kind == "classic" else 0.052
    feet = xy + np.outer([-half, half], u)
    levels = bank.skin.height(feet)
    if not np.isfinite(levels).all() or np.ptp(levels) > 0.1:
        slot["excluded"] = "missing or split post support"
        return slot
    slot["post_feet_m"] = np.column_stack([feet, levels]).tolist()
    slot["road_overlap_m2"] = round(clear.walk.intersection(bound).area, 4)
    key = record["source_id"]
    b = bank.record("cycle stand", xy, [key], "row read from imagery, hardware inferred")
    t = hardware(b, kind, xy, u, levels)
    clear.racks.append(bound)
    for model, paint, side, direction, d in _occupants(record["id"], seq, record["site"]):
        lean = math.radians(3.75) * side * direction
        centre = xy + v * side * 0.254 + u * (d + direction * 0.054)
        pose, why = on_grade(bank.skin.height, centre, direction * u, lean)
        show = dict(model=model, paint=paint, side=side, direction=direction)
        slot["illustrative"].append(show)
        if pose is None:
            show["excluded"] = why
            continue
        pivot, axes = pose
        wheels = pivot + np.outer([-FRONT, FRONT], axes[0])
        if np.max(abs(wheels[:, 2] - levels.mean())) > 0.145:
            show["excluded"] = "different surface"
            continue
        # The deployed kickstand carries the lean. Pin its toe separately
        # instead of extending the slope under the two wheels to the side.
        toe = centre - 0.237 * direction * u - side * 0.161 * v
        level = float(bank.skin.height([toe])[0])
        if not math.isfinite(level) or abs(level - pivot[2]) > 0.12:
            show["excluded"] = "missing kickstand support"
            continue
        foot = np.r_[toe, level]
        show["kickstand_m"] = foot.tolist()
        show["wheels_m"] = wheels.tolist()
        show["pose_m"] = pivot.tolist()
        show["basis"] = axes.tolist()
        bank.record("parked bicycle", centre, [key], "static illustrative bicycle")
        bicycle(b, parts[model], pose, paint)
        lock(t, kind, pose, direction, side)
        hinge = pivot + np.array([-0.224, -0.031 * direction * side, 0.302]) @ axes
        heel = foot + np.r_[0.016 * direction * u, 0.036]
        b.rods("Iron", hinge, heel, 0.012, "454b4d", top=0.009, sides=7)
        b.rods("Rubber", heel, foot, 0.014, "212427", sides=7)
    return slot


def provide(bank, trees, track, models, folder, progress):
    path = bank.recipe / "cycle_stands.csv"
    mesh = templates(models)
    data = {}
    clear = Clearance(bank, trees, track)
    for item, xy, zone, ref, pts, n, skew in _records(path, bank.site.features("velo")):
        props = item["properties"]
        i = int(props["id"])
        row = data.setdefault(
            i,
            dict(
                id=i,
                source_id=item["id"],
                site=zone,
                location_m=xy.tolist(),
                type=props["art"],
                capacity=int(props["anzahl_pp"]),
                note=props["bemerkung"],
                lines=[],
                slots=[],
            ),
        )
        if row["site"] != zone:
            raise ValueError("Conflicting parking surfaces")
        row["lines"].append(dict(reference=ref, points=pts.tolist(), count=n, skew_deg=skew))
        centres, u, v = _layout(pts, n, skew)
        for centre in centres:
            row["slots"].append(
                _place(bank, mesh, clear, row, centre + xy - bank.origin, u, v, len(row["slots"]))
            )
    rows = list(data.values())
    report = dict(
        schema="roadworld.parking.v1",
        dataset=CREDIT,
        templates_sha256=file_sha256(models),
        layout_sha256=file_sha256(path),
        counts=counts(rows),
        sites=rows,
    )
    if not report["counts"]["stands"] or not report["counts"]["illustrative"]:
        raise ValueError("No grounded bicycle site")
    (Path(folder) / "cycle-parking.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":"))
    )
    progress(("cycle parking", report["counts"]))
    return report
