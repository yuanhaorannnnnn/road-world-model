"""Source adapter for the Zürich lakefront. No live services at runtime.

The official directed road references, above-ground structures, managed
trees, national orthophotos and classified laser data remain separate.
Never use a photogrammetry texture or a vegetation proxy as road support.
"""
from __future__ import annotations

from collections import defaultdict
from functools import cached_property, lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point, LineString, shape
from shapely.ops import substring

from .survey import Axis, Ortho


ORIGIN = np.array([2683500.0, 1246000.0, 400.0])
STREETS = (
    "Bellerivestrasse", "Utoquai", "Quaibrücke", "Bürkliplatz",
    "General-Guisan-Quai", "Mythenquai", "Seestrasse",
)
GROUND, BRIDGE = 2, 17


def read_features(paths, *, verify=True):
    seen = {}
    for file in sorted(paths):
        raw = file.read_bytes()
        if verify:
            src = file.parent.parent / "sources" / (file.stem + ".meta.json")
            if hashlib.sha256(raw).hexdigest() != json.loads(src.read_bytes())["sha256"]:
                raise ValueError(f"Source checksum mismatch in {file.name}")
        data = json.loads(raw)
        if not data["crs"]["properties"]["name"].endswith("2056"):
            raise ValueError(f"Expected EPSG:2056 in {file.name}")
        for f in data["features"]:
            old = seen.setdefault(f["id"], f)
            if old != f:
                raise ValueError(f"Conflicting data for feature {f['id']}")
    return [seen[k] for k in sorted(seen)]


def _main_axis(axes):
    def first(n):
        return axes[n].geoms[0]

    def node(name, other):
        crossing = first(name).intersection(first(other))
        if crossing.geom_type != "Point":
            raise ValueError(f"Unresolved junction between {name} and {other}")
        return first(name).project(crossing)

    # East entry and the north side of Bürkliplatz are one-way, opposing
    # the way in which their official street geometry is digitized.
    b, u, q, p, g, m, s = STREETS
    arm = axes[b].geoms[1]
    entry = first(b).project(Point(arm.coords[0]))
    access = LineString(list(arm.coords)[::-1] + list(substring(first(b), entry, 0).coords)[1:])
    westbound = LineString(
        list(substring(first(p), node(p, q), 0).coords)
        + list(substring(first(p), first(p).length, node(p, g)).coords)[1:]
    )
    return (
        access, substring(first(u), first(u).length, node(u, q)),
        first(q).reverse(), westbound, first(g), first(m),
        substring(first(s), node(s, m), first(s).length),
    )


class Site:
    # The theatre entrance faces the pedestrian square. The road distance
    # alone would cut off the theatre and two of the three access pavilions.
    visible_parcels = frozenset((302040287,302030038,302030039,302030040,140627,2372501,140633))

    @lru_cache(None)
    def streetscape(self,reach):
        """Editable scenery only, in LV95. Keep the road and support domain unchanged.

        Follow the full road, extending into the facing block on both sides
        where the city survey continues. Taper before the municipal boundary.
        Around the public square include its approach streets and arcades.
        Retain caller-specific overlaps for kerbs and the photographic seam.
        """
        inner=substring(self.spine,132.,self.spine.length-132.)
        result=self.region.buffer(reach)
        if not inner.is_empty and self.spine.length>264.:
            result=result.union(inner.buffer(reach+46.))
        square=shapely.union_all(self.forecourt)
        return self.extension.grow(result.union(square.buffer(max(0.,reach-14.))),reach)

    @cached_property
    def forecourt(self):
        """Two connected parcels on the 2025 survey; preserve building holes."""
        parts={}
        for f in self.features("av"):
            prop=f["properties"]
            code=prop["objectid"]
            if code in (78,100948) and prop["art"]==9:
                g=shapely.force_2d(shape(f["geometry"]))
                if not g.is_valid:
                    g=shapely.make_valid(g)
                parts[code]=g
        if (set(parts)!={78,100948} or not parts[78].covers(Point(2683670,1246670))
                or not 13890.<parts[78].area<13900.):
            raise ValueError("Review the Sechseläutenplatz parcel references before reusing the paving")
        return parts[78],parts[100948]

    def __init__(self, directory, verify=True):
        self.root = Path(directory)
        self.data = self.root / "data"
        self.verify = verify
        roads = read_features([self.data / "shore_axes.geojson"], verify=verify)
        self.axes = {
            f["properties"]["lokalisationsname"]: shape(f["geometry"]) for f in roads
            if f["properties"]["lokalisationsname"] in (*STREETS, "Bellevueplatz")
        }
        self.parts = _main_axis(self.axes)
        points = []
        for path in self.parts:
            if points and Point(points[-1]).distance(Point(path.coords[0])) > 1e-3:
                raise ValueError("Discontinuous source axes")
            points.extend(list(path.coords)[1 if points else 0:])
        self.spine = LineString(points)
        if not self.spine.is_simple:
            raise ValueError("Self-intersecting route")
        from .streetscape import Extension
        self.extension = Extension(self.root, self.spine)
        self.axis = Axis(points)
        self.chapters = np.r_[0., np.cumsum([p.length for p in self.parts])]
        self.region = shapely.union_all([
            self.spine, *(self.axes[k] for k in (STREETS[0], STREETS[1], "Bellevueplatz", STREETS[3]))
        ])

    @cached_property
    def tiles(self):
        return json.loads((self.root / "sources" / "tiles-current.json").read_bytes())

    def photos(self):
        return Ortho([self.data / k for k, v in self.tiles.items() if v["group"] == "swissimage-dop10"])

    @lru_cache(None)
    def features(self, name):
        files = list(self.data.glob(f"{name}-*.geojson"))
        if not files:
            raise FileNotFoundError(f"No input for layer {name}")
        return read_features(files, verify=self.verify)

    @lru_cache(None)
    def layers(self, name):
        groups = defaultdict(list)
        for feature in self.features(name):
            g = shape(feature["geometry"])
            if not g.is_valid:
                g = shapely.make_valid(g)
            groups[int(feature["properties"]["art"])].append(g)
        return groups

    @lru_cache(None)
    def land(self, name, *classes):
        parts = [p for i in classes for p in self.layers(name).get(i, ())]
        region = shapely.union_all(parts, grid_size=0.001)
        shapely.prepare(region)
        return region

    @cached_property
    def deck(self):
        # Select the two river crossings. At the entry and the Mythenquai
        # footbridge the chosen lanes go *under* the elevated structure.
        anchors = [Point(self.axis.at(st)) for st in (2945, 3229)]
        over = [g for g in self.layers("ext")[8] if any(g.covers(a) for a in anchors)]
        if len(over) != len(anchors):
            raise ValueError("Missing surveyed bridge")
        return shapely.union_all(over, grid_size=0.001)

    @cached_property
    def carriageway(self):
        # The bridge polygon includes the promenades. From the orthophoto
        # use only the central paved lanes, including embedded tram tracks.
        bridge = self.deck.intersection(self.parts[2].buffer(8.75))
        surface = self.land("av", 8).union(bridge)
        shapely.prepare(surface)
        return surface

    def support_domain(self, route, width=28.0):
        base = self.carriageway.intersection(self.region.buffer(width))
        # The survey boundary cuts across both outer lanes. Allow a small
        # explicitly inferred run-in/out for the wheelbase. The same laser
        # support test as the rest of the route is still mandatory.
        ends = []
        for st, sign, length in [(0.0, -1, 12.0), (route.length, 1, 16.0)]:
            p = route.at(st)
            f = route.left(st)[::-1] * [1, -1]
            ends.append(LineString([p - f*sign*0.9, p + f*sign*length]).buffer(1.78, cap_style="flat"))
        caps = shapely.union_all(ends)
        # Unite the overlapping pieces directly. Union after difference
        # introduces a numerical slit at an oblique cadastral boundary,
        # which becomes a real gap on conservative grid erosion.
        return base.union(caps, grid_size=.001), caps.difference(base, grid_size=.001)
