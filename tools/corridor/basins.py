"""Two surveyed park basins, in the same metric frame as the road.

The municipal water-polygon outlines are used verbatim. The lip of the
Sardona basin rises towards the north-west. Heights and edge courses below
are interpretations of the 2024 laser sections and the 2025 image mesh.
The running water is a static summer impression, not a live service state.
"""

from __future__ import annotations

import numpy as np
import shapely

from .construction import colour, coord, parts, tessellate, unit
from .joinery import Frame, v3


# Outer rim perimeter and area ranges protect against binding a different
# water feature to one of these fixed, named site studies.
PLANS = {
    "150": ((2683490.489, 1246980.676), (43.5, 43.9), (24.4, 24.7)),
    "533": ((2682725.213, 1245735.891), (55.6, 56.0), (26.3, 26.7)),
}


def _bands(builder, loops, colors, material="Stone"):
    for a, b, c in zip(loops[:-1], loops[1:], colors, strict=True):
        builder.strip(material, np.stack([a, b], axis=1), c)


def _water(builder, ring, level, color):
    xy = tessellate(shapely.Polygon(ring)).reshape(-1, 2)
    builder.triangles("Water", coord(xy, np.full(len(xy), level)), color)


def _ripples(b, xy, height, n=4):
    a = np.linspace(0, 2 * np.pi, 65)
    for i in range(1, n + 1):
        r = (0.041 + 0.137 * i) * (1.0 + 0.042 * np.sin(5 * a + i) + 0.031 * np.cos(13 * a + 1.3 * i))
        p = v3(xy[0] + r * np.sin(a), xy[1] + r * np.cos(a), height + 0.002 + 0.0015 * np.sin(21 * a))
        b.cable("Glazing", p, 0.003 + 0.0015 * (n - i), "d8eeeb", sides=4)


def _stream(frame, start, direction, level, width):
    velocity = np.asarray(direction)
    initial = np.asarray(start)
    fall = velocity[2] + np.sqrt(velocity[2] ** 2 + 19.62 * (initial[2] - level))
    ts = np.linspace(0, fall / 9.81, 44)[:, None]
    line = initial + ts * velocity - ts**2 * [0.0, 0.0, 4.905]
    pts = frame.o + line @ frame.axes
    frame.b.cable("Glazing", pts, width, "c5e0df", sides=8)
    frame.b.cable("Water", pts, width * 0.514, "9ec3cc", sides=6)
    _ripples(frame.b, pts[-1, :2], pts[-1, 2], 3)


def _sardona(builder, outline, origin):
    anchor = np.array([2683489.8522, 1246981.8871]) - origin[:2]
    if np.linalg.norm(np.array(outline.centroid.coords[0]) - anchor) > 0.18:
        raise ValueError("Sardona polygon has moved")
    # In the laser strips the low edge is about 408.45 m. The north
    # shoulder rises smoothly to approximately 408.9 m.
    z0 = 400.0 - origin[2]
    pool = z0 + 8.272
    xy = shapely.get_coordinates(outline.exterior)
    axial = (xy - anchor) @ unit([-0.438, 0.899])
    phase = np.clip((axial + 0.59) / 5.03, 0.0, 1.0)
    lip = 8.457 + z0 + 0.459 * phase**2 * (3.0 - 2.0 * phase)
    lower = 7.476 + z0
    # A sloping bowl and a horizontal water plane require different
    # contours. A concentric shrink of the CAD curve preserves the cusp.
    loops = []
    for scale, h in [
        (1.0, lower),
        (1.0, lip - 0.047),
        (0.997, lip - 0.012),
        (0.986, lip),
        (0.849, lip - 0.005),
        (0.839, lip - 0.013),
        (0.827, lip - 0.034),
        (0.801, pool + 0.027),
        (0.798, pool - 0.084),
    ]:
        pp = anchor + (xy - anchor) * scale
        loops.append(coord(pp, np.broadcast_to(h, len(pp))))
    _bands(builder, loops, ["93847f", "b0a19b", "d4c4bb", "b9aaa1", "d6c9bb", "b19f96", "d1c7b8", "aa9d8f"])
    _water(builder, anchor + 0.8 * (xy - anchor), pool, "a7b9ae")

    # Individual mineral chips in the visible top of the terrazzo. This
    # is a local finish, not an image of the real stone.
    rng = np.random.default_rng(150)
    count = 4740
    index = rng.integers(0, len(xy) - 1, count)
    a = rng.uniform(0.0, 1.0, (count, 1))
    v = rng.uniform(0.04, 0.945, (count, 1))
    lo = loops[3][index] * (1.0 - a) + loops[3][index + 1] * a
    hi = loops[4][index] * (1.0 - a) + loops[4][index + 1] * a
    q = lo * (1.0 - v) + hi * v
    q[:, 2] += 0.0016
    u = unit(loops[3][index + 1] - loops[3][index])
    d = unit(hi - lo)
    r = rng.uniform(0.003, 0.024, (count, 1))
    color = np.array([colour(k) for k in ("786462", "9e897d", "c4bcac", "6a625e", "e1d3bf", "d6c2b4")])
    builder.panel(
        "Stone",
        np.stack([q - r * 0.56 * u, q + r * d, q + r * 0.82 * u, q - r * 0.45 * d], 1),
        color[rng.integers(0, len(color), count)],
    )

    # Inlet near a cluster of high laser returns. The position of the
    # lower tap and both pipe profiles are estimated.
    for pos, height, rise, az in [
        ((-10.472, 978.218), 2.934, 0.118, 76.0),
        ((-6.705, 980.512), 1.066, 0.079, 168.0),
    ]:
        x, y = pos
        t = Frame.bearing(
            builder, np.r_[np.array([2683500 + x, 1246000 + y]) - origin[:2], 407.897 - origin[2]], az
        )
        brass = "b1965a"
        t.turning(
            "Metal",
            0.0,
            0.0,
            -0.063,
            [
                (0.0, rise * 1.43),
                (0.197, rise * 1.43),
                (0.233, rise),
                (height - 0.156, rise),
                (height - 0.096, rise * 0.72),
                (height - 0.089, 0.012),
            ],
            brass,
            n=30,
        )
        for z in (0.371, 0.608, height - 0.274):
            t.turning("Bright", 0.0, 0.0, z, [(0.0, rise * 1.049), (0.024, rise * 1.049)], "bfa669", n=28)
        t.curve(
            "Bright",
            v3(
                [0.0, 0.038, 0.087, 0.175, 0.41, 0.457],
                0.0,
                [
                    height - 0.244,
                    height - 0.102,
                    height - 0.054,
                    height - 0.031,
                    height - 0.052,
                    height - 0.079,
                ],
            ),
            0.039,
            "d1b777",
            14,
        )
        _stream(t, [0.457, 0.0, height - 0.079], [0.591, 0.0, -0.451], pool - t.o[2], 0.016)


def _park(builder, outline, origin):
    xy = shapely.get_coordinates(outline.exterior)
    centre = np.asarray(outline.centroid.coords[0])
    delta = xy - centre
    water = 421.664 - origin[2]
    edge = 421.828 - origin[2]
    loops = [
        coord(centre + factor * delta, np.full(len(xy), edge + h))
        for factor, h in (
            (1.0, -0.83),
            (1.0, -0.049),
            (0.994, -0.006),
            (0.986, 0.0),
            (0.948, 0.0),
            (0.935, -0.022),
            (0.935, -0.626),
        )
    ]
    _bands(builder, loops, ["675e52", "a39481", "c7b198", "c2b198", "958678", "7f7257"])
    _water(builder, centre + 0.942 * delta, water, "829180")
    t = Frame(builder, np.r_[centre, water], np.array([1.0, 0.0, 0.0]))
    # Only the outline of the axial feature is known. Preserve the
    # measured height and suggest a turned stem without figurative detail.
    t.turning(
        "Stone",
        0.0,
        0.0,
        -0.318,
        [
            (0.0, 0.493),
            (0.351, 0.493),
            (0.426, 0.371),
            (0.487, 0.297),
            (0.618, 0.239),
            (0.685, 0.234),
            (0.705, 0.147),
            (0.751, 0.133),
        ],
        "837961",
        n=24,
    )
    t.turning(
        "Metal",
        0.0,
        0.0,
        0.684,
        [
            (0.0, 0.191),
            (0.053, 0.195),
            (0.093, 0.153),
            (0.119, 0.137),
            (0.271, 0.11),
            (0.911, 0.078),
            (1.017, 0.119),
            (1.096, 0.128),
            (1.166, 0.094),
            (1.264, 0.082),
            (1.436, 0.19),
            (1.506, 0.281),
            (1.578, 0.384),
            (1.693, 0.44),
            (1.746, 0.441),
            (1.779, 0.408),
            (1.739, 0.382),
            (1.642, 0.309),
            (1.601, 0.174),
            (1.611, 0.058),
            (1.814, 0.057),
            (1.84, 0.081),
            (1.9, 0.08),
            (1.966, 0.041),
            (2.054, 0.009),
        ],
        "4b6c61",
        n=36,
    )
    for index in range(8):
        angle = index * 45.0
        a = t.move(0.0, 0.0, 0.0, angle)
        a.curve(
            "Metal",
            v3([0.107, 0.161, 0.199, 0.147, 0.081], 0.0, [1.283, 1.418, 1.56, 1.792, 1.877]),
            0.015,
            "567066",
            7,
        )
        _stream(a, [0.416, 0.0, 2.435], [0.72, 0.0, 0.09], 0.0, 0.011)


class Basins:
    def __init__(self, water, origin, *, grade=None):
        self.grade = grade
        self.surrounds = {}
        self.origin = np.asarray(origin)
        self.basins = {}
        for key, (mark, area, perimeter) in PLANS.items():
            p = shapely.Point(np.array(mark) - self.origin[:2])
            candidates = [g for g in parts(water) if g.geom_type == "Polygon" and g.contains(p)]
            if not candidates:
                continue
            (shape,) = candidates
            if (
                not area[0] < shape.area < area[1]
                or not perimeter[0] < shape.length < perimeter[1]
                or len(shape.interiors) > 0
            ):
                raise ValueError(f"Recheck documented basin {key} against the new water footprint")
            self.basins[key] = shape
            if grade is not None:
                name, width = ("Sidewalk", 1.124) if key == "150" else ("Grass", 1.163)
                self.surrounds[key] = (name, shape.buffer(width, quad_segs=3))

    def cut(self, kind, patch):
        for name, surround in self.surrounds.values():
            if name == kind and surround.intersects(patch):
                patch = shapely.difference(patch, surround, grid_size=0.001)
        return patch

    def draw(self, builder, box):
        for key, outline in self.basins.items():
            x, y = outline.centroid.coords[0]
            a, b, c, d = box.bounds
            if a <= x < c and b <= y < d:
                (_sardona if key == "150" else _park)(builder, outline, self.origin)
                if key in self.surrounds:
                    name, edge = self.surrounds[key]
                    _rim(builder, outline, edge, self.grade, name, key, self.origin)

    def contains(self, number, xy):
        face = self.basins.get(str(number))
        return face is not None and face.covers(shapely.Point(xy))


def _rim(builder, outline, extent, grade, kind, key, origin):
    """Tapered courses with an angular joint offset between each run.

    The outer contour meets the same sampled surface as surrounding ground.
    Use the same unlit base even in a gap between pavers.
    """
    park = key == "533"
    anchor = np.array(outline.centroid.coords[0])
    inner, outer = (shapely.get_coordinates(g.exterior)[:-1] for g in (outline, extent))

    def radius(xy):
        delta = xy - anchor
        return np.arctan2(delta[:, 1], delta[:, 0]), np.linalg.norm(delta, axis=1)

    a, r = radius(inner)
    b, s = radius(outer)
    base_z = grade(outer, kind)
    start = (421.768 if park else 407.986) - origin[2]
    span = extent.difference(outline)
    # Triangulate all irregular corners of the survey rather than inserting
    # a circular disc over the paving.
    xy = tessellate(span, cell=0.746).reshape(-1, 2)
    phi, rr = radius(xy)
    lo, hi = (np.interp(phi, q, v, period=2 * np.pi) for q, v in ((a, r), (b, s)))
    t = np.clip((rr - lo) / (hi - lo), 0, 1)
    z = start + (np.interp(phi, b, base_z, period=2 * np.pi) - start) * t
    builder.triangles("Gravel", coord(xy, z - 0.013), "594b3a" if park else "796e60", smooth=True)

    def edge(theta, fraction, lift):
        lo, hi = (np.interp(theta, q, v, period=2 * np.pi) for q, v in ((a, r), (b, s)))
        rad = lo + (hi - lo) * fraction
        zz = start + fraction * (np.interp(theta, b, base_z, period=2 * np.pi) - start) + lift
        return v3(anchor[0] + rad * np.cos(theta), anchor[1] + rad * np.sin(theta), zz)

    rng = np.random.default_rng(int(key))
    dye = colour("846450" if park else "aea498")
    rings = 9 if park else 6
    for i in range(rings):
        n = round((outline.length + 2 * np.pi * i / rings) / (0.141 if park else 0.221))
        angles = np.linspace(0.0, 2.0 * np.pi, n + 1) + (i % 2) * np.pi / n
        aa = angles[:-1] + 0.00093
        bb = angles[1:] - 0.00093
        aa += rng.uniform(-0.00041, 0.00041, n)
        left = (i + 0.024) / rings
        right = (i + 0.976) / rings
        dz = rng.uniform(0.001, 0.006, n)
        tops = np.stack(
            [edge(aa, left, dz), edge(aa, right, dz), edge(bb, right, dz), edge(bb, left, dz)], axis=1
        )
        tone = dye * rng.uniform(0.734, 1.367, (n, 1)) * rng.uniform(0.942, 1.066, (n, 3))
        builder.panel("Stone", tops, tone)
        for j in range(4):
            k = (j + 1) % 4
            below = np.array([0.0, 0.0, 0.037])
            builder.panel(
                "Stone",
                np.stack([tops[:, j] - below, tops[:, k] - below, tops[:, k], tops[:, j]], axis=1),
                tone * 0.77,
            )
    if not park:
        return
    # A cut edge in the lawn. Blade roots intersect the exterior grade.
    count = 5118
    theta = rng.uniform(0.0, 2 * np.pi, count)
    root = edge(theta, rng.uniform(0.989, 1.094, count), -0.024)
    direction = rng.uniform(0.0, np.pi * 2, count)
    span = v3(np.cos(direction), np.sin(direction), 0.0) * rng.uniform(0.003, 0.011, (count, 1))
    apex = root + v3(
        rng.normal(0.0, 0.014, count), rng.normal(0.0, 0.014, count), rng.uniform(0.03, 0.109, count)
    )
    shades = colour("6b863a") * rng.uniform(0.36, 1.193, (count, 1))
    builder.triangles(
        "Leaves", np.stack([root - span, root + span, apex], axis=1), np.repeat(shades, 3, axis=0)
    )
