"""Quai Zurich Campus, restored from the outer ring towards the two courts.

The courtyard wings carry a second skin. Each full diamond has four facets,
a central crest and a height of two storeys. Their angle is an assumption:
the city raster resolves the cell spacing but not the glass displacement.
The connecting stone elevations reverse the pier/spandrel offset upstairs.
Slab heights and roof polygons stay in the original city frame.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np
import shapely

from .buildings import _rings
from .construction import colour, unit
from .frontage import sampling_grid
from .joinery import Frame, between, v3

FOLD = 0.346
SILLS = np.array([0.164, 3.966, 7.422, 10.862, 14.30, 17.734, 21.185, 24.644])
STONE = "b9b7a6"


@dataclass(frozen=True)
class Wing:
    name: str
    bearing: float
    width: float
    bays: int
    side: str


WINGS = {
    85: Wing("Süd", 3.45, 32.536, 12, "end"),
    87: Wing("See · Süd", 93.36, 13.484, 5, "all"),
    89: Wing("Garten", -176.55, 32.531, 12, "start"),
    92: Wing("Hof", 3.467, 32.528, 12, "level"),
    94: Wing("See · Nord", 93.44, 21.575, 8, "level"),
    96: Wing("Breitingerstrasse", -176.52, 57.102, 21, "join"),
    97: Wing("Alfred-Escher-Strasse", -82.97, 85.817, 31, "avenue"),
    109: Wing("Innenhof", 93.45, 48.81, 18, "east"),
}


def _frame(base, points, wing):
    theta = math.radians(wing.bearing)
    along = np.array([math.cos(theta), math.sin(theta), 0.0])
    segment = np.diff(points, axis=0)
    direction = segment[np.argmax(abs(segment @ along))].copy()
    direction[2] = 0
    direction = unit(direction * np.sign(direction @ along))
    if direction @ along < 0.999999:
        raise ValueError(f"Changed facade axis at {wing.name}")
    origin = points[np.argmin(points @ direction)].copy()
    width = float(np.ptp((points - origin) @ direction))
    if abs(width - wing.width) > 0.017:
        raise ValueError(f"Unexpected survey width at {wing.name}")
    origin[2] = points[:, 2].min() + 9.748
    if not 8.0 < origin[2] < 8.2:
        raise ValueError("Unrecognised podium elevation")
    return Frame(base, origin, direction), width


def prism_grid(width, bays, levels, rise=FOLD):
    """A welded topological mesh. No overlaid decals or texture normals.

    Adjacent half-cells share an edge. The diagonal always joins two
    valleys so the four neighbouring triangles make a single raised unit.
    """
    if width <= 0.0 or bays < 1 or rise <= 0.0 or len(levels) < 2 or np.any(np.diff(levels) <= 0.0):
        raise ValueError("Invalid prism extent")
    n = 2 * bays
    x, z = np.meshgrid(np.linspace(0, width, n + 1), np.asarray(levels))
    i, j = np.meshgrid(np.arange(n + 1), np.arange(len(levels)))
    crest = (i + j) % 2
    # Clip terminal crests on the mitres, where the two curtain walls meet.
    crest[:, [0, -1]] = 0
    points = v3(x, -0.087 - rise * crest, z).reshape(-1, 3)
    a = (i[:-1, :-1] + j[:-1, :-1] * (n + 1)).ravel()
    b, c, d = a + 1, a + n + 2, a + n + 1
    even = np.stack([a, b, c, a, c, d], axis=1)
    odd = np.stack([a, b, d, b, c, d], axis=1)
    faces = np.where(((i[:-1, :-1] + j[:-1, :-1]).ravel() % 2 == 0)[:, None], even, odd).reshape(-1, 3)
    return points, faces


def _screen(t, width, n, levels):
    points, faces = prism_grid(width, n, levels)
    triangles = points[faces]
    normals = unit(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]))
    # Face normals remain discontinuous across a fold. Keep a small
    # per-pane cast so adjacent faces read even in the shade.
    dye = colour("a4bcc2") * (0.867 + 0.127 * normals[:, 0, None] + 0.088 * normals[:, 2, None])
    coords = t.o + triangles @ t.axes
    t.b.triangles("Ripple", coords, np.repeat(dye, 3, axis=0))
    wire = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    a, b = points[np.unique(wire, axis=0)].transpose(1, 0, 2)
    cross = (abs(a[:, 0] - b[:, 0]) > 0.004) & (abs(a[:, 2] - b[:, 2]) > 0.004)
    t.stroke("Bright", a.T, b.T, np.where(cross, 0.025, 0.017), "c5c8bf", 5, cap=False)


def _ribbon(t, width, n, levels, opening=False):
    edges = np.linspace(0, width, n + 1)
    x = between(edges)
    hspan = width / n
    for j, (lo, hi) in enumerate(zip(levels[:-1], levels[1:])):
        h = hi - lo
        mid = 0.5 * (lo + hi)
        t.rect("Stone", width * 0.5, 0.636, hi - 0.164, width, 0.938, 0.329, "817d71")
        t.rect("Metal", width * 0.5, 0.121, hi - 0.123, width, 0.157, 0.251, "5c6a67")
        t.rect("Metal", edges, 0.17, mid, 0.091, 0.314, h, "63706f")
        t.rect(
            "Trim",
            x,
            0.732,
            mid,
            hspan - 0.196,
            0.195,
            h - 0.19,
            colour("46595d") * (0.67 + 0.067 * ((np.arange(n)[:, None] + j * 3) % 8)),
        )
        t.rect(
            "Glass",
            x,
            0.467,
            mid,
            hspan - 0.138,
            0.135,
            h - 0.307,
            colour("384d51") * (0.719 + 0.093 * ((np.arange(n)[:, None] + j * 4) % 6)),
        )
        t.rect("Bright", x, 0.33, mid, 0.045, 0.156, h - 0.21, "759093")
        t.rect("Metal", x, 0.301, hi - 0.836, hspan - 0.141, 0.112, 0.044, "64716d")
        # Variation of the independently operable shades behind glass.
        k = (np.arange(n) * 7 + 11 * j) % 17
        chosen = x[k < 6]
        if len(chosen) and j > 0:
            height = 0.421 + 0.276 * k[k < 6]
            t.rect("Shade", chosen, 0.243, hi - 0.211 - height / 2, hspan - 0.258, 0.03, height, "9c9d8d")
            t.rect("Metal", chosen, 0.203, hi - 0.218 - height, hspan - 0.231, 0.055, 0.042, "899588")
    if opening:
        for c in x[1::4]:
            t.bay(
                c,
                -0.169,
                1.686,
                2.361,
                3.217,
                mullions=1,
                bar=0.083,
                trim="c4c3bd",
                rail=0.92,
                glass="364e52",
                depth=0.174,
                sill=False,
            )
            t.rect("Bright", c + np.array([-0.145, 0.145]), -0.367, 1.27, 0.035, 0.052, 0.864, "a3a194")
            t.rect("Metal", c, -0.438, 3.32, 2.644, 0.936, 0.084, "a8b2ac")


def _folded(t, width, n, side):
    _ribbon(t, width, n, SILLS, True)
    _screen(t, width, n, SILLS)
    t.rect("Metal", width * 0.5, 0.213, 25.019, width, 0.832, 0.765, "bec4c2")
    t.rect("Trim", width * 0.5, 0.075, 25.481, width + 0.015, 0.467, 0.203, "e2e2d7")
    if side not in ("all", "start", "end"):
        return
    top = width if side == "all" else min(width, 9.85)
    f = t.move(width - top if side == "end" else 0.0, 0.0, 0.0)
    upper = [25.44, 29.617]
    _ribbon(f, top, round(top / 2.63), upper)
    _screen(f, top, round(top / 2.63), upper)
    f.rect("Metal", top * 0.5, 0.146, 29.873, top, 0.708, 0.538, "72817e")
    f.rect("Trim", top * 0.5, 0.154, 30.181, top + 0.022, 0.808, 0.173, "d3d5ca")


def _stone(t, width, n, side):
    xs = np.linspace(0.017, width - 0.017, n + 1)
    centres = between(xs)
    pitch = xs[1] - xs[0]
    for j, (lo, hi) in enumerate(zip(SILLS[:-1], SILLS[1:])):
        lower = j < 3
        mid = (lo + hi) * 0.5
        h = hi - lo
        levels = centres
        if (side == "east" and j < 6) or (side == "avenue" and j < 2):
            # Preserve the neighbouring party wall in the east and the
            # frame around the main entrance on the avenue.
            skip = (
                (centres > 10.75) & (centres < 27.241)
                if side == "east"
                else (centres > 44.5) & (centres < 60.75)
            )
            levels = centres[~skip]
        u = levels
        if len(u) == 0:
            continue
        far = 0.08 if lower else 0.069 + (j - 2) * 0.031
        t.rect(
            "Glass",
            u,
            0.457,
            mid,
            pitch + 0.002,
            0.141,
            h + 0.003,
            colour("425459") * (0.756 + 0.0488 * ((np.arange(len(u))[:, None] * 3 + j) % 10)),
        )
        t.rect("Metal", u, 0.264, mid, 0.039, 0.057, h - 0.44, "90948d")
        t.rect("Metal", u, 0.262, hi - 0.674, pitch - 0.146, 0.047, 0.052, "686a62")
        t.rect("Glass", u, 0.246, hi - 0.585, pitch - 0.297, 0.028, 0.236, "536869")
        t.rect("Stone", u, far - 0.018, lo + 0.427, pitch - 0.019, 0.276, 0.875, STONE)
        t.rect("Trim", u, far - 0.069, lo + 0.861, pitch - 0.068, 0.298, 0.048, "e0e0d1")
        t.rect("Stone", u, far - 0.013, hi - 0.172, pitch - 0.014, 0.273, 0.358, "c2c1b3")
        edges = np.unique(np.round(np.r_[u - pitch / 2, u + pitch / 2], 4))
        edges = np.array([x for k, x in enumerate(edges) if k == 0 or x - edges[k - 1] > 0.001])
        if lower:
            t.rect("Stone", edges, 0.041, mid, 0.638, 0.508, h - 0.016, STONE)
        else:
            t.rect("Stone", edges, far + 0.156, mid + 0.229, 0.612, 0.341, h - 0.935, "b4b3a4")
            t.rect("Trim", edges, far + 0.154, mid + 0.233, 0.672, 0.174, h - 1.236, "aeada0")
        if side != "east":
            t.rect("Metal", u, 0.218, lo + 0.936, pitch - 0.563, 0.112, 0.039, "777970")
    t.rect("Stone", width * 0.5, 0.214, 25.111, width, 0.756, 0.933, "cecdbd")
    t.rect("Trim", width * 0.5, 0.196, 25.552, width + 0.018, 0.841, 0.08, "e1e1d2")
    if side == "avenue":
        t.rect("Glass", 52.615, 2.486, 3.673, 16.954, 0.268, 7.419, "243838")
        t.rect("Metal", np.linspace(44.368, 60.713, 11), 2.304, 3.546, 0.121, 0.227, 7.211, "687673")
        t.rect("Metal", 52.551, -1.586, 7.012, 16.783, 8.625, 0.18, "5c6864")
        t.panel(
            "Glazing",
            (44.279, -5.707, 7.176),
            (60.824, -5.707, 7.176),
            (60.824, 0.638, 7.388),
            (44.279, 0.638, 7.388),
            "a1c1bd",
        )
        t.rect("Stone", [44.297, 60.764], 1.276, 3.56, 0.263, 2.583, 7.333, STONE)
        t.rect("Bright", np.linspace(44.304, 60.781, 8), -2.692, 7.166, 0.083, 5.963, 0.092, "c3cdc5")
        for x in [47.151, 52.276, 57.409]:
            t.bay(
                x,
                2.132,
                1.786,
                3.356,
                3.63,
                mullions=2,
                trim="767b75",
                glass="273a3b",
                sill=False,
                rail=0.86,
            )
            t.rect("Bright", x + np.array([-0.203, 0.203]), 1.917, 1.336, 0.034, 0.112, 1.974, "949286")
    if side == "east":
        # The old middle bar of Breitingerstrasse 3 meets this face at
        # the missing image pixels. A party wall, not another passage.
        t.rect("Stone", 19.015, 0.37, 10.201, 15.747, 0.518, 21.417, "a6a99f")


def _roof(b, base, f):
    panel_count = 0
    for index, rings in enumerate(b.roofs):
        result = _rings(rings)
        if not result:
            continue
        xyz = result[-1]
        base.triangles("Gravel" if index == 24 else "Metal", xyz, "858375" if index == 24 else "979d9b")
        if index != 24:
            continue
        loops = [f.local(path) for path in rings]
        polygon = shapely.Polygon(loops[0][:, :2], [loop[:, :2] for loop in loops[1:]])
        top = float(np.median(loops[0][:, 2]))
        if not 29.69 < top < 29.92 or len(loops) != 3:
            raise ValueError("Changed upper deck")
        # Exclude the rooftop service bays, walkways and parapets.
        xs, ys = np.meshgrid(np.arange(-12.81, 65.8, 1.729), np.arange(-31.09, 18.6, 2.122))
        parts = shapely.box(xs - 0.732, ys - 0.997, xs + 0.732, ys + 0.997)
        use = shapely.contains(polygon.buffer(-0.228), parts)
        use &= ~(
            ((xs > 3.8) & (xs < 9.86) & (ys > 7.0))
            | ((abs(ys - 9.0) < 2.1) & ((abs(xs + 4.0) < 3.1) | (abs(xs - 51.0) < 3.1)))
        )
        u, v = xs[use], ys[use]
        panel_count = len(u)
        if panel_count:
            f.rect("Metal", u, v, top + 0.111, 1.416, 1.985, 0.174, "808580")
            f.panel(
                "Glass",
                (u - 0.652, v - 0.937, top + 0.212),
                (u + 0.652, v - 0.937, top + 0.212),
                (u + 0.652, v + 0.937, top + 0.316),
                (u - 0.652, v + 0.937, top + 0.316),
                "24394c",
            )
            f.rect("Bright", u, v, top + 0.269, 1.341, 0.022, 0.018, "8c9e9f")
    return panel_count


class Campus:
    def draw(self, b, base, proof):
        if b.key != "z62f4e934ec3b0000" or b.egid != 302063366:
            return False
        if len(b.walls) != 191:
            raise ValueError("Changed solid at the quay campus")
        notes = []
        for i, rings in enumerate(b.walls):
            if i in (90, 91):
                # Two coincident trimmings complete the triangular return of 109.
                continue
            if i not in WINGS:
                result = _rings(rings)
                if not result:
                    continue
                join = i in (86, 88, 93, 95)
                xyz = result[-1]
                base.triangles("Glass" if join else "Trim", xyz, "344b4e" if join else "b5bab4")
                if join:
                    points = rings[0][:-1]
                    lo, hi = points[:, 2].min(), points[:, 2].max()
                    positions = np.unique(np.round(points[:, :2], 4), axis=0)
                    if len(positions) == 2:
                        verts = np.column_stack([positions, np.full(2, lo)])
                        base.rods("Metal", verts, verts + [0, 0, hi - lo], 0.066, "637171", sides=7)
                continue
            wing = WINGS[i]
            t, width = _frame(base, rings[0], wing)
            section = wing.side
            facets = 0
            stone = 0
            if section == "join":
                # Northern corner. First twelve bays are folded glazing.
                _folded(t, 32.528, 12, "level")
                _stone(t.move(32.528, 0.0, 0.0), width - 32.528, 9, "end")
                facets, stone = 12, 9
            elif section in ("avenue", "east"):
                _stone(t, width, wing.bays, section)
                stone = wing.bays
            else:
                _folded(t, width, wing.bays, section)
                facets = wing.bays
            # Close the short basement segment below the visible plinth.
            t.rect("Stone", width / 2, 0.274, -0.872, width, 0.618, 2.144, "8b9089")
            height = 30.271 if section in ("end", "all", "start") else 25.596
            profile = "folded" if facets else "sandstone"
            spacing = 0.087 if width > 65.0 else 0.069
            details = dict(
                type="Quai Zurich Campus",
                lattice_bays=facets,
                sandstone_bays=stone,
                wall=i,
                storeys_per_rhombus=2 if facets else 0,
                assumed_rise_m=FOLD if facets else None,
            )
            if section == "east":
                details["roof_panels"] = _roof(b, base, t)
            notes.append(
                dict(
                    address="Quai Zürich · " + wing.name,
                    profile=profile,
                    origin_m=t.o.tolist(),
                    authored=True,
                    width_m=width,
                    details=details,
                    grid=sampling_grid(
                        t.at(-0.096, 0.0, -0.213),
                        t.u,
                        t.z,
                        math.ceil((width + 0.192) / spacing),
                        math.ceil((height + 0.413) / spacing),
                        spacing,
                        (-3.2, 6.1 if section == "avenue" else 1.52),
                    ),
                )
            )
        proof["facades"] = notes
        return True
