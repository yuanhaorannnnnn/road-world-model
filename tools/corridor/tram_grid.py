"""Place registered VBZ support structures and the aerial contact network.

Only the source fields are observations. Small fittings, cable sag, pole
section and any estimates for missing elevations are model choices. No live
schedule, voltage, signal or vehicle motion is part of this layer.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import json

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import shape

from .construction import UP, coord, parts, polyline
from .joinery import Frame


MAST_SIDES = 12
WIRE_SIDES = 5
SUPPORTS = ("pylon", "copper", "span", "hook", "anchor", "brace", "bracepts")
CEILING = ("suspension", "wall anchor", "line hardware", "bracket")


def present(site):
    names = [any(site.data.glob(f"tram{key}-*.geojson")) for key in SUPPORTS]
    if not any(names):
        return False
    if not all(names):
        raise ValueError("Incomplete tram support survey")
    return True


def rows(street, name, region, expect):
    for row in street.site.features("tram" + name):
        feature = street.local(shape(row["geometry"]))
        if not feature.is_valid:
            raise ValueError(f"Invalid {name} feature {row['id']}")
        if not region.intersects(feature):
            continue
        for part in parts(feature):
            if part.geom_type != expect:
                raise ValueError(f"Expected {expect} in {row['id']}")
            if region.intersects(part):
                yield row["id"], row["properties"], part


def local_height(value, origin_z):
    if value is None or value == 0:
        return None
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ValueError("Invalid support elevation")
    return float(value - origin_z)


def station_heights(xy, original, z0, z1, sag):
    """Interpolate inside a clipped line using the uncut distance parameter."""
    at = shapely.line_locate_point(original, shapely.points(xy), normalized=True)
    return z0 + at * (z1 - z0) - sag * 4 * at * (1 - at)


@dataclass
class Upright:
    key: str
    foot: np.ndarray
    roof: float
    design_base: float | None
    measured_top: float | None
    ground: float | None
    claim: list = field(default_factory=list)


def pylon(b, p, z):
    """Tapered mast, shoe, weld rings, access hatch, base plate and bolts."""
    height = z - p[2]
    if height < 2.0:
        raise ValueError("Mast top is below its mounting")
    t = Frame(b, p, [1.0, 0.0, 0.0])
    b.rods(
        "LinePost",
        p,
        p + height * UP,
        0.145,
        "59605e",
        top=0.062,
        sides=MAST_SIDES,
        cap=False,
    )
    t.turning(
        "Iron",
        0.0,
        0.0,
        -0.027,
        [(0.0, 0.257), (0.045, 0.257), (0.063, 0.19), (0.261, 0.176), (0.287, 0.143)],
        "3c4240",
        12,
    )
    t.turning(
        "Metal",
        0,
        0,
        height - 0.04,
        [(0.0, 0.066), (0.053, 0.066), (0.078, 0.003)],
        "717874",
        12,
    )
    t.rect("Iron", 0.0, -0.128, 0.666, 0.147, 0.041, 0.408, "373e42")
    t.rect("Metal", 0.0, -0.149, 0.666, 0.134, 0.009, 0.391, "687276")
    ring = np.arange(8) * np.pi / 4.0
    b.rods(
        "Iron",
        t.at(0.211 * np.cos(ring), 0.211 * np.sin(ring), 0.009),
        t.at(0.211 * np.cos(ring), 0.211 * np.sin(ring), 0.062),
        0.019,
        "858a83",
        sides=6,
    )
    for k in [0.134, 0.549, 0.971]:
        radius = 0.145 - 0.083 * k
        t.turning(
            "Iron",
            0.0,
            0.0,
            k * height,
            [(0.0, radius + 0.008), (0.041, radius + 0.008)],
            "515650",
            10,
        )


def _knot(b, p, width, depth):
    t = Frame(b, p, [1.0, 0.0, 0.0])
    t.turning(
        "Iron",
        0,
        0,
        -depth / 2,
        [
            (0, width * 0.71),
            (0.22 * depth, width),
            (0.77 * depth, width),
            (depth, width * 0.68),
        ],
        "534c43",
        8,
    )
    t.rect("Metal", 0, 0, 0.017, width * 2.49, 0.064, 0.026, "797265")


class ContactGrid:
    def __init__(self, fixtures):
        street = self.street = fixtures.street
        self.origin = float(street.origin[2])
        self.extent = street.cover
        self.counts = Counter()
        self.types = Counter()
        self.evidence = []
        self.masts = []
        self._load_masts(fixtures)
        self.on_map = cKDTree(np.array([p.foot[:2] for p in self.masts]).reshape(-1, 2))
        cloud = []
        for key, p, g in rows(street, "hook", self.extent.buffer(65.0), "Point"):
            z = local_height(p.get("hoehemuem"), self.origin)
            if z is not None:
                cloud.append((key, *g.coords[0], z))
        self.hooks = cloud
        self.lookup = cKDTree(np.array([rec[1:3] for rec in cloud]).reshape(-1, 2))

    def _load_masts(self, bank):
        table = list(rows(self.street, "pylon", self.extent, "Point"))
        if not table:
            return
        xy = np.array([g.coords[0] for _, _, g in table])
        level = bank.skin.height(xy)
        for (key, props, _), loc, floor in zip(table, xy, level, strict=True):
            if not np.isfinite(floor):
                self.counts["omitted_no_ground"] += 1
                self.evidence.append(dict(source=key, reason="missing ground"))
                continue
            bottom = local_height(props.get("hoehemastuk"), self.origin)
            top = local_height(props.get("hoehemastok"), self.origin)
            # Keep a registered elevated mounting above its apparent ground.
            # On a normal pavement extend the shoe into any shallow seam.
            low = floor if bottom is None or bottom <= floor + 0.4 else bottom
            high = floor + 9.0 if top is None else top
            if top is None:
                self.counts["estimated_top"] += 1
            if bottom is not None and low > floor:
                self.counts["above_ground"] += 1
            m = Upright(key, np.r_[loc, low], high, bottom, top, float(floor))
            self.masts.append(m)
            b = bank.record(
                "line mast",
                loc,
                [key],
                "registered XY, height and ground kept separately",
            )
            pylon(b, m.foot, high)

    def mounting(self, point, role, radius):
        # Where a nearby lamp or suspension is registered at the same post,
        # avoid a second invented mast. Retain this association as inference.
        distance, i = self.on_map.query(point, distance_upper_bound=radius)
        if not np.isfinite(distance):
            return None
        mast = self.masts[int(i)]
        mast.claim.append(dict(role=role, distance_m=round(float(distance), 4)))
        return mast

    def _contact_z(self, ends):
        d, idx = self.lookup.query(ends, distance_upper_bound=0.10)
        z = []
        known = []
        for xy, dist, j in zip(ends, d, idx, strict=True):
            if np.isfinite(dist):
                known.append(self.hooks[j][0])
                z.append(self.hooks[j][-1])
            else:
                known.append(None)
                z.append(5.8 + float(self.street.height.road(xy)))
        return z, known

    def lines(self, bank):
        for system, name, material, radius, tint in (
            ("copper", "catenary", "Conductor", 0.014, "503f32"),
            ("span", "suspension", "Span", 0.011, "444344"),
        ):
            for key, props, geom in rows(
                self.street, system, self.extent, "LineString"
            ):
                ends = np.asarray(geom.coords)[[0, -1]]
                if system == "copper":
                    z, tags = self._contact_z(ends)
                    self.types[str(props.get("verkehrsmittel"))] += 1
                else:
                    z = [
                        local_height(props.get(k), self.origin)
                        for k in ("hoeheanfang", "hoeheende")
                    ]
                    tags = [key if a is not None else None for a in z]
                    # A missing height here is a distinct case from a zero
                    # elevation. Mark a local design height if it is needed.
                    z = [
                        7.15 + float(self.street.height.road(xy)) if a is None else a
                        for a, xy in zip(z, ends, strict=True)
                    ]
                self.counts[system + "_features"] += 1
                self.counts[system + "_recorded_ends"] += sum(
                    q is not None for q in tags
                )
                for part in parts(geom.intersection(self.extent)):
                    if part.geom_type != "LineString" or part.length < 0.01:
                        continue
                    xy = polyline(part.coords, 3.8)
                    if len(xy) < 2:
                        continue
                    sag = min(0.125, geom.length * 0.0043) if system == "span" else 0.0
                    heights = station_heights(xy, geom, *z, sag)
                    if not np.isfinite(heights).all():
                        raise ValueError(f"Unresolved wire height at {key}")
                    pts = coord(xy, heights)
                    at = np.array(part.interpolate(0.5, normalized=True).coords[0])
                    b = bank.record(
                        name,
                        at,
                        [key],
                        "registered plan, endpoint elevations with fallback",
                    )
                    b.cable(material, pts, radius, tint, WIRE_SIDES)
                    self.counts[system + "_segments"] += len(xy) - 1
                    self.counts[system + "_pieces"] += 1
                    self.counts[system + "_mm"] += int(round(1000 * part.length))
                    self.evidence.append(
                        dict(
                            source=key,
                            component=material,
                            block=bank.address(at),
                            segments=len(xy) - 1,
                            height_source=tags,
                        )
                    )

    def fittings(self, bank):
        for name, kind, attr in (
            ("hook", "line hardware", "hoehemuem"),
            ("anchor", "wall anchor", "hoehemuem"),
            ("bracepts", "line hardware", "hoehe"),
        ):
            for key, p, g in rows(self.street, name, self.extent, "Point"):
                z = local_height(p.get(attr), self.origin)
                if z is None:
                    self.counts[name + "_missing_z"] += 1
                    continue
                xyz = np.r_[g.coords[0], z]
                b = bank.record(kind, xyz[:2], [key], "position and elevation from VBZ")
                self.counts[name + "_placed"] += 1
                if name == "anchor":
                    a = np.deg2rad(float(p.get("orientierung") or 0.0))
                    t = Frame(b, xyz, [np.cos(a), np.sin(a), 0.0])
                    t.rect("Iron", 0, 0, 0, 0.162, 0.104, 0.181, "484842")
                    t.stroke("Metal", (0, 0, 0), (0, 0.24, 0), 0.02, "6d6c64", sides=7)
                elif name == "hook":
                    _knot(b, xyz, 0.044, 0.114)
                else:
                    _knot(b, xyz, 0.053, 0.132)
        for key, p, g in rows(self.street, "brace", self.extent, "LineString"):
            xy = np.array(g.coords)[[0, -1]]
            values = [
                local_height(p.get(k), self.origin)
                for k in ("ankerhoehe", "auslegerhoehe")
            ]
            if any(q is None for q in values):
                self.counts["brace_missing_z"] += 1
                continue
            nearest, _ = self.on_map.query(xy)
            if nearest[0] > nearest[1]:
                xy = xy[::-1]
            top, arm = coord(xy, values)
            root = top.copy()
            root[2] = arm[2]
            b = bank.record(
                "bracket", xy[0], [key], "registered cantilever, interpreted shape"
            )
            b.rods("Metal", root, arm, 0.037, "717170", sides=6)
            b.rods("Iron", top, arm, 0.014, "464a4a", sides=5)
            self.counts["brace_placed"] += 1

    def report(self, bank, folder):
        self.lines(bank)
        self.fittings(bank)
        placements = [
            dict(
                source=m.key,
                block=bank.address(m.foot),
                base=m.foot.tolist(),
                nominal_low=m.design_base,
                nominal_high=m.measured_top,
                top=m.roof,
                ground=m.ground,
                reuse=m.claim,
            )
            for m in self.masts
        ]
        report = dict(
            schema="roadworld.tram-support.v1",
            counts=dict(self.counts),
            masts=placements,
            types=dict(self.types),
            lines=self.evidence,
        )
        dest = Path(folder) / "tram-support.json"
        dest.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")))
        return report
