"""Swept rails on the finished street mesh.

A single profile crosses tile boundaries intact. Gauge is measured from
inner face to inner face in the horizontal section, not between rail centres.
All vertical interpolation and track furniture belong to the visual model.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from roadworld.district.track_sections import GAUGES

from .construction import UP, coord, unit, vertical
from .sidewalk import MeshHeights


HEAD = 0.065
SPACING = 0.65
REVEAL = 0.0053


def bridge_dips(s, heights, raised, run=12.0):
    """Smallest grade envelope above the sampled band through short dips.

    The easing run is a visual design choice in metres per metre, never a
    measured longitudinal gradient. Raised spans and portals have their own
    profile. Do not extend a high crossing through the adjacent road level.
    """
    if len(s) != len(heights) or run <= 0 or not np.all(np.diff(s) > 0):
        raise ValueError("Invalid stations or grade easing")
    intervals = np.diff(np.r_[0, ~raised, 0].astype(np.int8))
    smooth = heights.copy()
    for start, stop in zip(
        np.flatnonzero(intervals == 1), np.flatnonzero(intervals == -1)
    ):
        y = heights[start:stop]
        d = (s[start:stop, None] - s[start]) / run
        forward = np.maximum.accumulate(y + d, axis=0) - d
        backward = np.maximum.accumulate((y - d)[::-1], axis=0)[::-1] + d
        smooth[start:stop] = np.maximum(y, np.maximum(forward, backward))
    return smooth


def directions(xy):
    d = unit(np.diff(xy, axis=0))
    u = np.vstack([d[0], unit(d[:-1] + d[1:]), d[-1]])
    if np.any(np.linalg.norm(u, axis=1) < 0.9):
        raise ValueError("Track doubles back on itself")
    return u, u[:, ::-1] * [-1, 1]


def in_blocks(xy, size):
    """Contiguous ranges of segments. Both neighbours retain the cut vertex."""
    midpoints = 0.5 * (xy[:-1] + xy[1:])
    index = np.floor(midpoints / size).astype(int)
    cuts = np.flatnonzero((np.diff(index, axis=0) != 0).any(axis=1)) + 1
    for first, end in zip(np.r_[0, cuts], np.r_[cuts, len(index)]):
        ix, iy = index[first]
        yield f"e{ix}n{iy}", int(first), int(end)


def tops(builder, edges):
    # Vertex order at each station is outside, inside, inside, outside.
    # The independent reader measures the vertices, not the design parameters.
    pattern = np.array([[0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3]], dtype=np.int32)
    faces = pattern + 4 * np.arange(len(edges) - 1)[:, None, None]
    builder.add("Railhead", edges, faces, normal=np.broadcast_to(UP, edges.shape))


def shoulders(builder, deck, xy, cross, ground, bed, width, factor):
    """Central crushed stone with a sloped, buried edge. No collision faces."""
    centres = coord(xy, bed)
    along = vertical(cross)
    edge = centres[:, None] + along[:, None] * np.array([-width, width])[None, :, None]
    outer = xy[:, None] + cross[:, None] * np.array([-1, 1])[None, :, None] * (
        width + 0.43
    )
    low = np.minimum(bed[:, None] - 0.106, ground - 0.017)
    low = np.where(deck[:, None], bed[:, None] - 0.123, low)
    feet = np.concatenate((outer, low[:, :, None]), axis=2)
    # Inset the unused portion through transitions, rather than letting the
    # skirts sink through a bridge and hang across the road underneath.
    feet = np.where((factor[:, None, None] > 0), feet, edge - UP * 0.012)
    builder.strip("Shingle", edge)
    builder.strip("Shingle", np.stack([feet[:, 0], edge[:, 0]], axis=1))
    builder.strip("Shingle", np.stack([edge[:, 1], feet[:, 1]], axis=1))


def sleepers(builder, xy, cross, level, spread, centres, half):
    """Draw ties, dark baseplates and pairs of spring clips, batched by material."""
    if not len(centres):
        return
    axis = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    allowed = np.interp(centres, axis, spread) >= 0.99
    if not allowed.any():
        return

    def interp(array):
        return np.stack(
            [np.interp(centres[allowed], axis, col) for col in array.T], axis=1
        )

    centre = interp(coord(xy, level))
    side = vertical(unit(interp(cross)))
    forward = np.cross(side, UP)
    base = centre - UP * 0.212
    tone = 0.95 + 0.13 * np.sin(base[:, 0] * 31.47 + base[:, 1] * 7.4)
    builder.boxes(
        "Crosstie",
        base,
        forward * 0.25,
        side * (2 * half + 1.026),
        UP * 0.162,
        tone[:, None] * np.array([0.283, 0.251, 0.212]),
    )
    # Expose the pad ends and fastenings above each tie. Top at -0.111 m.
    for sign in (-1, 1):
        point = centre + side * (sign * half)
        builder.boxes(
            "Iron",
            point - UP * 0.121,
            forward * 0.169,
            side * 0.35,
            UP * 0.02,
            "403930",
        )
        # Low-poly folded clips share vertices per profile segment.
        for offset in (-0.099, 0.099):
            foot = point + side * offset - UP * 0.111
            v = side * np.sign(offset)
            a = foot + v * 0.046
            b = foot + UP * 0.054
            c = foot - v * 0.044 + UP * 0.023
            p, q = (forward * s for s in (-0.026, 0.026))
            builder.panel(
                "Railweb", np.stack((a + p, a + q, b + q, b + p), axis=1), "9b6445"
            )
            builder.panel(
                "Railweb", np.stack((b + p, b + q, c + q, c + p), axis=1), "98593b"
            )


def draw(builder, xy, across, height, lift, half, deck, ground, ties, support):
    pair = xy[:, None] + across[:, None] * np.array([-half, half])[None, :, None]
    centres = np.concatenate((pair, height[:, :, None]), axis=2)
    h = vertical(across)
    vertices = (
        centres[:, :, None]
        + h[:, None, None] * np.array([-HEAD / 2, HEAD / 2])[None, None, :, None]
    )
    tops(builder, vertices.reshape(len(xy), 4, 3))
    exposed = lift.max() > 0
    crown = height.mean(axis=1)
    if exposed:
        bed = crown - 0.168
        shoulders(builder, deck, xy, across, ground, bed, half + 0.596, lift)
        sleepers(builder, xy, across, crown, lift, ties, half)
    for pos, sign in enumerate((-1, 1)):
        top = centres[:, pos]
        outside = top + sign * h * HEAD * 0.5
        inside = top - sign * h * HEAD * 0.5
        # Continuous slot on the inner face of the running band. Its colour
        # stays dark where crossing asphalt conceals the vertical section.
        width = 0.086 - 0.012 * lift
        for edge, side in ((outside, sign), (inside, -sign)):
            out = top + side * h * width[:, None]
            base = top - UP * (0.0023 + 0.096 * lift[:, None])
            near = edge - UP * (0.0023 + 0.032 * lift[:, None])
            builder.strip("Railweb", np.stack([edge, near], axis=1))
            if exposed:
                inner = top + h * side * 0.012
                stem = base + h * side * 0.012
                builder.strip("Railweb", np.stack((near, inner - UP * 0.034), axis=1))
                builder.strip("Railweb", np.stack((inner - UP * 0.034, stem), axis=1))
                rim = out - UP * (0.0023 + 0.096 * lift[:, None])
                builder.strip("Railweb", np.stack((stem, rim), axis=1))
                builder.strip("Railweb", np.stack((rim, rim - UP * 0.013), axis=1))
            if lift.min() < 1:
                lip = out - UP * (0.0023 + 0.153 * lift[:, None])
                builder.strip("Rubber", np.stack((near, lip), axis=1), "212228")
                if np.any(support[:, pos] > REVEAL + 0.0001):
                    low = lip - UP * np.minimum(0.35, support[:, pos, None] + 0.01)
                    builder.strip("Rubber", np.stack((lip, low), axis=1), "252329")


@dataclass
class Sweep:
    identifier: str
    owner: str
    xy: np.ndarray
    cross: np.ndarray
    half: float

    @classmethod
    def create(cls, route):
        _, cross = directions(route.points)
        return cls(
            route.source,
            route.operator,
            route.points,
            cross,
            (GAUGES[route.operator] + HEAD) / 2,
        )

    def support_points(self):
        half = self.half
        w = half + 1.026
        return (
            self.xy[:, None]
            + self.cross[:, None] * np.array([-half, half, -w, w])[None, :, None]
        )

    def profile(self, street, surface, route):
        ground = self.support_points()
        along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1))]
        raw = np.where(np.isfinite(surface), surface, street.height.land(ground))
        if not np.isfinite(raw).all():
            raise ValueError(f"Outside visual terrain at {self.identifier}")
        top = raw[:, :2] + REVEAL
        # The paved road and bridge below the railway are separate surfaces.
        # Where a continuation enters a covered portal, never follow the roof.
        top[route.grade_mask] = route.target[route.grade_mask, None]
        top = bridge_dips(along, top, route.grade_mask)
        support = np.maximum(0.0, top - raw[:, :2]) * ~route.bed[:, None]
        return along, top, route.bed.astype(float), route.bridge, raw[:, 2:], support

    def refine(self, route, surface, skin):
        """Preserve narrow bands where a chord would dip below the street.

        Both rail heads are evaluated against the *rendered* triangles. Add
        sub-sections only where the profile deviates by over half the visible
        lip. Do not carry a road sample onto a bridge or into a cutting.
        """
        valid = ~route.grade_mask & np.isfinite(surface[:, :2]).all(axis=1)
        active = np.flatnonzero(valid[:-1] & valid[1:])
        if not len(active):
            return surface, 0
        t = np.arange(1, 8)[None, :, None] / 8

        def between(v):
            return v[active, None] * (1.0 - t) + v[active + 1, None] * t

        xy = between(self.xy)
        cross = unit(between(self.cross))
        samples = (
            xy[:, :, None]
            + cross[:, :, None] * np.array([-self.half, self.half])[None, None, :, None]
        )
        obs = skin.height(samples)
        delta = obs - between(surface[:, :2])
        good = np.isfinite(delta).all(axis=(1, 2))
        refine = good & (np.max(np.abs(delta), axis=(1, 2)) > REVEAL / 2)
        ids = active[refine]
        count = 7 * len(ids)
        if not count:
            return surface, 0
        base = np.ones(len(self.xy), int)
        base[ids] += 7
        start = np.cumsum(base) - base

        def expand(v, extra):
            data = np.repeat(v, base, axis=0)
            data[start[ids, None] + np.arange(1, 8)] = extra[refine]
            return data

        route.target = expand(route.target, between(route.target[:, None])[:, :, 0])
        route.grade_mask = np.repeat(route.grade_mask, base)
        route.bridge = np.repeat(route.bridge, base)
        route.portal = np.repeat(route.portal, base)
        route.bed = np.repeat(route.bed, base)
        self.cross = expand(self.cross, cross)
        self.xy = route.points = expand(self.xy, xy)
        extra = between(surface)
        extra[:, :, :2] = obs
        return expand(surface, extra), count

    def emit(self, street, blocks, size, surface, route, offsets):
        s, top, lift, deck, ground, support = self.profile(street, surface, route)
        count = int(round(s[-1] / SPACING))
        ties = (np.arange(count) + 0.5) * s[-1] / max(1, count)
        for key, first, end in in_blocks(self.xy, size):
            i = slice(first, end + 1)
            active = (ties >= s[first]) & (ties < s[end])
            draw(
                blocks[key][1],
                self.xy[i],
                self.cross[i],
                top[i],
                lift[i],
                self.half,
                deck[i],
                ground[i],
                ties[active] - s[first],
                support[i],
            )
            start = offsets[key]
            offsets[key] += end + 1 - first
            yield dict(
                key=key,
                source=self.identifier,
                operator=self.owner,
                start=start,
                rows=end + 1 - first,
                length_m=float(s[end] - s[first]),
                missing=int(np.count_nonzero(~np.isfinite(surface[i, :2]))),
                deck=int(np.count_nonzero(deck[i])),
                exposed=int(np.count_nonzero(lift[i] >= 0.99)),
                embedded=int(np.count_nonzero(lift[i] == 0.0)),
            )


def build_tracks(street, blocks, size):
    active = [Sweep.create(q) for q in street.track_grade.routes]
    hidden = street.track_grade.omitted
    chunks = []
    refinements = {}
    if active:
        skin = MeshHeights.during_build(blocks.values())
        requests = np.concatenate([tile.support_points() for tile in active])
        results = skin.height(requests)
        offsets = defaultdict(int)
        n = 0
        for sweep, route in zip(active, street.track_grade.routes, strict=True):
            stop = n + len(sweep.xy)
            route = replace(route)
            surface, added = sweep.refine(route, results[n:stop], skin)
            if added:
                refinements[route.source] = refinements.get(route.source, 0) + added
            chunks.extend(sweep.emit(street, blocks, size, surface, route, offsets))
            n = stop
    return dict(
        schema="roadworld.rail-sections.v1",
        chunks=chunks,
        hidden=hidden,
        refinements=refinements,
    )
