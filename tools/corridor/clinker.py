"""Raised brickwork, recessed studio lights and staggered masonry bonds.

All units are metres. The modulation, mortar, glazing and lettering are
visual interpretations. A brick side exists as geometry only on the proud
courses. Inset windows have real returns and an opaque inner leaf.
"""

from __future__ import annotations

import numpy as np
import shapely

from .construction import colour
from .joinery import LETTERS
from .reveals import _front


def _typeset(t, bounds, proud, depth, text, centre, height, advance, weight):
    """Clip the inscription to the individually raised and recessed bricks.

    An original, geometric alphabet, not a reproduction of a font or logo.
    All coordinates here are in the downward chart used by _front.
    """
    paths = []
    for i, c in enumerate(text):
        x = centre[0] + advance * (i - 0.5 * (len(text) - 1))
        for polyline in LETTERS[c]:
            xy = (np.asarray(polyline) - [3.0, 4.0]) * [advance * 0.109, height / 8.0]
            line = shapely.LineString((xy + [x, centre[1]]) * [1.0, -1.0])
            paths.append(line.buffer(weight, cap_style="square", join_style="mitre", mitre_limit=1.8))
    ink = shapely.union_all(paths)
    a, b, c, d = bounds
    tiles = shapely.box(a, -d, b, -c)
    mask = shapely.intersects(tiles, ink)
    for selected, y in ((proud, -0.006 - depth), (~proud, -0.006)):
        chips = shapely.intersection(tiles[mask & selected], ink)
        # Do not union near-collinear fragments on different bricks.
        parts = shapely.GeometryCollection(list(chips))
        _front(t, parts, "Tile", "652a21" if y > -0.01 else "59231b", y)
    return int(mask.sum())


def _light(t, x, z, w, h, frame):
    """Glazing returns, a transom, fabric and the outdoor folded sill."""
    t.rect("Iron", x, 0.284, z, w + 0.041, 0.082, h + 0.033, "2b2323")
    for sign in (-1, 1):
        t.rect("Tile", x + sign * (w * 0.5 + 0.028), 0.126, z, 0.067, 0.252, h + 0.018, "7f3020")
        t.rect("Tile", x, 0.123, z + sign * (h * 0.5 + 0.032), w, 0.254, 0.071, "8e3924")
    n = max(1, int(round(w / 0.69)))
    offsets = np.linspace(-0.5 * w, 0.5 * w, n + 1)
    xmid = x + 0.5 * (offsets[1:] + offsets[:-1])
    delta = np.around((xmid + z) * 5.3) % 8
    tint = colour("464948") * (0.54 + 0.083 * delta[:, None])
    t.rect("Glass", xmid, 0.219, z, w / n - 0.019, 0.021, h - 0.038, tint)
    t.rect("Metal", x + offsets, 0.176, z, 0.049, 0.094, h, frame)
    t.rect("Trim", x + offsets, 0.126, z, 0.036, 0.019, h - 0.035, "793f31")
    t.rect("Metal", x, 0.173, z + np.array([-1, 1]) * (h / 2 - 0.028), w, 0.118, 0.063, frame)
    t.rect("Metal", x, 0.046, z - 0.5 * h + 0.017, w + 0.104, 0.288, 0.041, "ad5d42")
    t.rect("Trim", x, -0.088, z - 0.5 * h - 0.021, w + 0.123, 0.044, 0.058, "8a392b")
    if h < 0.73 or w < 1.2:
        return
    t.rect("Iron", x, 0.068, z + 0.5 * h - 0.058, w + 0.019, 0.102, 0.108, "7a3427")
    drop = (0.137 + ((int(round(2.1 * x + 3.7 * z)) * 7) % 4) * 0.071) * h
    levels = np.arange(0.112, drop, 0.051)
    if len(levels):
        t.rect("Shade", x, 0.086, z + 0.5 * h - levels, w - 0.072, 0.029, 0.043, "955542")
    t.rect("Metal", x, 0.081, z + 0.5 * h - drop, w - 0.078, 0.053, 0.054, frame)


def facing(t, width, height, apertures=(), *, depth=0.020, inscription=()):
    """Bond two planes on an unbroken wall, interrupted only by the actual lights."""
    if not width > 0.75 or not height > 0.85 or not 0 < depth < 0.1:
        raise ValueError("Clinker field too small or unsupported relief")
    poly = shapely.box(0, -height, width, 0)
    extents = []
    for x, z, w, h in apertures:
        r = shapely.box(x - w / 2, -z - h / 2, x + w / 2, -z + h / 2)
        if min(h, w) < 0.25 or not poly.contains_properly(r):
            raise ValueError("Aperture leaves the clinker field")
        poly = poly.difference(r)
        extents.append(r.bounds)
    _front(t, poly, "Tile", "874234")
    # Use half units at either end of the stretcher rows. A vertical seam
    # down the centre of the wall would betray a repeated texture tile.
    nx, nz = round(width / 0.249), round(height / 0.094)
    pitch, rise = width / nx, height / nz
    i, j = np.meshgrid(np.arange(nx + 1), np.arange(nz))
    a = np.maximum(0.0, pitch * (i - (j % 2) * 0.5))
    b = np.minimum(width, pitch * (i + 1 - (j % 2) * 0.5))
    c = j * rise
    d = (j + 1) * rise
    valid = b - a > 0.025
    for x0, y0, x1, y1 in extents:
        valid &= (b <= x0 + 0.002) | (a >= x1 - 0.002) | (d <= -y1 + 0.002) | (c >= -y0 - 0.002)
    i, j, a, b, c, d = (v[valid] for v in (i, j, a, b, c, d))
    u, v = 0.5 * (a + b), 0.5 * (c + d)
    w, h = b - a - 0.009, d - c - 0.008
    # Folded diamonds. The 20 mm separation of the planes is from the
    # design team. Unit dimensions and the bond are an interpretation.
    k = (2 * i - (j % 2)) % 12
    r = (np.minimum(k, 12 - k) + np.abs(j % 18 - 9) / 1.5) < 5.47
    palette = np.array(
        [
            colour(hexcode)
            for hexcode in (
                "a33b2b",
                "b54731",
                "b13e2c",
                "ad432c",
                "a4412e",
                "b13e30",
                "b34934",
                "ac3c2a",
                "b0432b",
                "a53626",
                "b1412f",
            )
        ]
    )
    tint = palette[((i * 31 + j * 17) ^ (13 * i + 297 * j)) % len(palette)]
    for text, x, z, ht, advance, weight in inscription:
        _typeset(
            t, (a + 0.006, b - 0.006, c + 0.005, d - 0.005), r, depth, text, (x, z), ht, advance, weight
        )
    low = ~r
    t.panel(
        "Tile",
        (u[low] - w[low] / 2, -0.004, v[low] - h[low] / 2),
        (u[low] + w[low] / 2, -0.004, v[low] - h[low] / 2),
        (u[low] + w[low] / 2, -0.004, v[low] + h[low] / 2),
        (u[low] - w[low] / 2, -0.004, v[low] + h[low] / 2),
        tint[low],
    )
    t.rect("Tile", u[r], -0.003 - depth * 0.5, v[r], w[r], depth + 0.002, h[r], tint[r])
    for x, z, w, h in apertures:
        _light(t, x, z, w, h, "63352d")
    return dict(
        clinker_units=len(u),
        proud=int(r.sum()),
        relief_m=depth,
        lights=len(apertures),
        outside_m2=round(float(poly.area), 5),
        assumed_inscription=bool(inscription),
    )
