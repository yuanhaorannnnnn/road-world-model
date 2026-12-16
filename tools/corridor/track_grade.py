"""Interpolate a continuous visual bed from several distinct survey surfaces.

No axle contact, wheel dynamics or catenary clearance is inferred here.
Retain both the hidden references and any extra lines inside a mapped portal.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import shape
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

from .construction import parts, polyline


def grade(stations, datum, bridge, crossing, opening, parcel, fixed):
    """Smooth heights along the line, never between adjacent parallel tracks."""
    # In a short underpass the terrain sample belongs to the path below.
    # Near a mapped tunnel mouth the DTM can jump onto its roof.
    valid = np.isfinite(datum) & ((~crossing & ~opening) | bridge)
    s = np.linspace(0, stations[-1], max(2, int(np.ceil(stations[-1] / 0.16)) + 1))
    if valid.any():
        raw = np.interp(s, stations[valid], datum[valid])
    else:
        raw = np.interp(s, stations, datum)
    if not np.isfinite(raw).all():
        raise ValueError("Missing track grade reference")
    # Covering ground near an abutment can also form a short needle just
    # outside its footprint. A median suppresses this before smoothing.
    filtered = median_filter(raw, size=21, mode="nearest")
    smooth = gaussian_filter1d(filtered, sigma=14, mode="nearest")
    base = np.interp(stations, s, smooth)
    # Lead the rail gently into the road before a level crossing. Terminating
    # a parcel at a tile boundary does not by itself imply a level crossing.
    sleeper = parcel | bridge | opening
    if sleeper.all():
        ramp = np.ones_like(base)
    else:
        off = stations[~sleeper]
        j = np.searchsorted(off, stations)
        travel = np.minimum(
            np.abs(stations - off[j - 1]),
            np.abs(stations - off[np.minimum(j, len(off) - 1)]),
        )
        t = np.clip(travel / 8.0, 0, 1)
        ramp = t * t * (3 - 2 * t)
        # Finish the ramp at the actual crossing level (pavers, pavement
        # or street), not the terrain underneath that finish.
        reference = np.interp(stations, off, (fixed - base)[~sleeper])
        base += (1 - ramp) * reference
    return base + 0.0053 + 0.214 * ramp


@dataclass
class Route:
    source: str
    operator: str
    points: np.ndarray
    target: np.ndarray
    bed: np.ndarray
    bridge: np.ndarray
    portal: np.ndarray
    grade_mask: np.ndarray


def _portals(street):
    lines = defaultdict(list)
    tunnels = []
    for a in street.alignments:
        if a.hidden:
            lines[a.operator].append(a.path)
    for record in street.site.features("ext"):
        if not (record["properties"].get("art_txt") or "").startswith("Tunnel_"):
            continue
        geom = street.local(shape(record["geometry"]))
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        if street.region.intersects(geom):
            tunnels.append(geom)
    covered = {
        k: shapely.union_all(
            [
                g
                for g in tunnels
                if any(g.intersection(line).length > 1 for line in group)
            ]
        )
        for k, group in lines.items()
    }
    return covered, shapely.union_all(tunnels)


class RailGrade:
    def __init__(self, street):
        self.covered, tunnels = _portals(street)
        self.routes = []
        self.omitted = []
        parcel = street.layers["Ballast"]
        interior = parcel.buffer(-0.91)
        self.finish = street.height.finish
        shapely.prepare(parcel)
        crossing = tunnels.buffer(2.12)
        mouths = {k: g.buffer(4.2) for k, g in self.covered.items()}
        for shape2 in (interior, crossing, *mouths.values()):
            shapely.prepare(shape2)
        for record in street.alignments:
            shelter = self.covered.get(record.operator)
            for segment in record.clipped(street.region):
                if record.hidden:
                    self._omit(record, segment, "hidden")
                    continue
                if shelter is not None and segment.intersects(shelter):
                    for sub in parts(segment.intersection(shelter)):
                        if sub.length > 0:
                            self._omit(record, sub, "portal")
                    path = segment.difference(shelter)
                else:
                    path = segment
                for exposed in parts(path):
                    if exposed.geom_type != "LineString" or exposed.length < 1.0e-5:
                        continue
                    xy = polyline(exposed.coords, 0.615)
                    s = np.r_[
                        0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))
                    ]
                    surface = street.height.land(xy)
                    raised = street.rail_height(xy)
                    on_deck = raised - surface > 0.075
                    crossing_now = shapely.intersects_xy(crossing, *xy.T)
                    covered = mouths.get(record.operator)
                    portal = (
                        np.zeros(len(xy), dtype=bool)
                        if covered is None
                        else shapely.intersects_xy(covered, *xy.T)
                    )
                    is_bed = shapely.intersects_xy(interior, *xy.T)
                    within = shapely.intersects_xy(parcel, *xy.T)
                    fixed = self.finish(xy)
                    profile = grade(
                        s, raised, on_deck, crossing_now, portal, within, fixed
                    )
                    self.routes.append(
                        Route(
                            record.key,
                            record.operator,
                            xy,
                            profile,
                            is_bed | on_deck,
                            on_deck,
                            portal,
                            within | on_deck | portal,
                        )
                    )
        self._index()

    def _omit(self, record, line, reason):
        self.omitted.append(
            dict(
                source=record.key,
                operator=record.operator,
                length_m=line.length,
                reason=reason,
            )
        )

    def outside_tunnels(self, axis, cover):
        tunnels = self.covered.get(axis.operator)
        if tunnels is not None and axis.path.intersects(tunnels):
            cover = cover.difference(tunnels)
        return axis.clipped(cover, minimum=1.8)

    def _index(self):
        nonbed = [
            r.points[~r.grade_mask] for r in self.routes if not r.grade_mask.all()
        ]
        self.flushed = cKDTree(np.concatenate(nonbed)) if nonbed else None
        self.tree = None
        on_grade = [r for r in self.routes if r.grade_mask.any()]
        if on_grade:
            xy = np.concatenate([r.points[r.grade_mask] for r in on_grade])
            self.tree = cKDTree(xy)
            self.level = np.concatenate([r.target[r.grade_mask] for r in on_grade])

    def cuts(self):
        # Preserve existing kerbs at overpasses and across hidden tracks.
        segments = []
        for route in self.routes:
            p = route.points
            active = ~route.grade_mask
            changed = np.diff(np.r_[0, active, 0].astype(np.int8))
            for first, end in zip(
                np.flatnonzero(changed == 1), np.flatnonzero(changed == -1)
            ):
                part = p[first:end]
                loc = (
                    shapely.LineString(part)
                    if len(part) > 1
                    else shapely.Point(part[0])
                )
                segments.append(loc.buffer(1.59))
        return shapely.union_all(segments, grid_size=0.001)

    def lower(self, xy, level):
        if self.flushed is None:
            return level
        d = self.flushed.query(xy, distance_upper_bound=2.93)[0]
        i = np.isfinite(d)
        if not i.any():
            return level
        track = self.finish(xy[i])
        w = np.clip((2.93 - d[i]) / 1.41, 0, 1)
        delta = track - level[i]
        changed = level.copy()
        changed[i] += np.where(abs(delta) < 0.78, delta * w * w * (3 - 2 * w), 0.0)
        return changed

    def ballast(self, xy, natural):
        """Grade only railway parcels. Leave adjacent roads and platforms intact."""
        if self.tree is None:
            return natural
        dist, j = self.tree.query(xy)
        weight = np.clip((2.38 - dist) / 0.80, 0.0, 1.0)
        return natural + weight * (self.level[j] - 0.203 - natural)
