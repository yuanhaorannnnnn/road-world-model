"""Elevation studies for Zürich. All dimensions are in local metres.

The source mesh is registered in frontage.Book. The relief, colours, reveals,
shades, doors and balconies below are authored interpretations. No part is
read as a driving boundary, landmark ground truth, or measured vehicle.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from .construction import colour
from .frontage import Book
from .opening_plan import Drawings
from .elevations import dormer, grid, historic
from .terrace import annex, annex_extras
from .fitout import drain, fitted
from .lakeside import assurance, brickworks, dwelling, frascati, office_entry, portico
from .joinery import between, spread
from .shopfronts import hotel_return, workshop
from .workshops import depot, painted


def palette(keys, ids):
    return np.array([colour(k) for k in keys])[np.asarray(ids).ravel() % len(keys)]


def plinth(t, w, z, stone="afa796"):
    t.rect("Stone", w * 0.5, -0.044, z * 0.5 - 0.3, w - 0.016, 0.102, z + 0.6, stone)
    t.rect("Stone", w * 0.5, -0.102, 0.04, w - 0.018, 0.083, 0.8, "807968")
    for rise, width, dye in [
        (z - 0.11, 0.145, "9e998d"),
        (z + 0.012, 0.23, stone),
        (z + 0.127, 0.214, "dcd6cb"),
    ]:
        t.rect("Stone", w * 0.5, -width * 0.62, rise, w - 0.031, width, 0.114, dye)


def door(t, x, y, width, h, stone):
    t.rect("Iron", x, y - 0.052, h * 0.46, width, 0.134, h * 1.08, "2b322f")
    for side in (-1, 1):
        t.bay(
            x + side * width * 0.221,
            y - 0.108,
            h * 0.46,
            width * 0.435,
            h * 0.932,
            mullions=0,
            rail=0.793,
            bar=0.068,
            trim="66594a",
            glass="344044",
            depth=0.12,
            sill=False,
        )
        t.stroke(
            "Bright",
            (x + side * 0.119, y - 0.29, 0.82),
            (x + side * 0.119, y - 0.29, 1.468),
            0.021,
            "ba925a",
            8,
        )
        t.rect(
            "Stone", x + side * (width * 0.5 + 0.071), y - 0.096, h * 0.468, 0.17, 0.39, h * 1.096, stone
        )
        t.rect("Bright", x + side * width * 0.221, y - 0.253, 0.087, width * 0.394, 0.024, 0.133, "ab9576")
    t.rect("Stone", x, y - 0.155, h + 0.115, width + 0.51, 0.523, 0.18, stone)
    t.rect("Iron", x, y - 0.39, h + 0.015, width + 0.258, 0.067, 0.037, "55544b")
    t.rect("Metal", x + width * 0.5 + 0.1, y - 0.317, 1.472, 0.134, 0.044, 0.229, "6d6049")
    t.rect("Stone", x, y - 0.274, 0.022, width + 0.235, 0.56, 0.118, "bcb8aa")


def curtain(t, w, h, pattern):
    """Utoquai 55. 39 vertical axes visible in a 596 px municipal elevation."""
    bays = int(pattern)
    corners = np.linspace(0.056, w - 0.056, bays + 1)
    pitch = corners[1] - corners[0]
    centres = between(corners)
    sill = 3.607
    top = h - 0.56
    storey = (top - sill) / 7
    t.rect("Iron", 0.5 * w, -0.027, h / 2 - 0.21, w - 0.018, 0.073, h + 0.42, "525f65")
    t.rect("Stone", 0.5 * w, -0.088, 0.045, w, 0.172, 0.6, "62676a")
    t.rect("Glass", centres, -0.098, sill * 0.536, pitch - 0.036, 0.069, sill - 0.38, "374f57")
    t.rect("Bright", corners, -0.155, sill * 0.5, 0.051, 0.105, sill, "9ca5a4")
    t.rect("Metal", 0.5 * w, -0.143, 2.473, w, 0.081, 0.064, "c0c4c3")
    t.rect("Bright", 0.5 * w, -0.15, 0.338, w, 0.082, 0.077, "a5aaa7")
    # Ranges of uncovered panes observed on the rectification. Blinds are
    # static and their slats are inferred; the survey is not a live feed.
    dark = (((23, 37),), ((31, 37),), (), ((15, 30),), ((10, 17), (35, 38)), ((19, 23),), ((0, 38),))
    for level in range(7):
        z = level * storey + sill
        ids = np.arange(bays)
        open_shade = np.zeros(bays, bool)
        for a, b in dark[level]:
            open_shade[a:b] = True
        spandrel = 1.22
        t.rect(
            "Trim",
            centres,
            -0.108,
            z + 0.5 * spandrel,
            pitch - 0.035,
            0.12,
            spandrel - 0.034,
            palette(["d6dad6", "ced4d3", "d3d9d8", "d8dcda"], ids + level * 3),
        )
        middle = z + (spandrel + storey) * 0.5
        pane = storey - spandrel - 0.092
        t.rect(
            "Glass",
            centres,
            -0.103,
            middle,
            pitch - 0.041,
            0.045,
            pane,
            palette(["3e5862", "597078", "52696e", "404f53", "657b7b"], ids * 7 + level),
        )
        t.rect(
            "Metal", w * 0.5, -0.191, [z + spandrel, z + storey - 0.032], w - 0.036, 0.088, 0.052, "b8c1c3"
        )
        t.rect("Metal", w * 0.5, -0.171, z + 0.009, w - 0.031, 0.09, 0.031, "859194")
        x = centres[~open_shade]
        if len(x):
            stripe = palette(["b4c1c2", "a6b5b8", "b9c5c7", "bdc8c9"], ids[~open_shade] + level // 2)
            t.rect("Shade", x, -0.174, middle, pitch - 0.102, 0.023, pane - 0.028, stripe)
            for offset in np.arange(-pane * 0.5 + 0.095, pane * 0.5, 0.147):
                t.rect("Trim", x, -0.193, middle + offset, pitch - 0.131, 0.018, 0.009, "9eacad")
    # Paired anodised blade profiles are distinct from the insulated frame.
    t.rect("Iron", corners, -0.146, (top + sill) * 0.5, 0.104, 0.206, top - sill, "707a79")
    for side in (-1, 1):
        t.rect(
            "Bright", corners + side * 0.037, -0.288, (top + sill) * 0.5, 0.024, 0.201, top - sill, "c4c5bb"
        )
    for i in (1, 6, 12, 16, 22, 26, 32, 37):
        t.rect("Bright", corners[i], -0.216, 1.75, 0.163, 0.228, 3.73, "a6aba8")
    for z, d, r in [(top, 0.317, 0.121), (h - 0.246, 0.537, 0.408), (sill - 0.057, 0.359, 0.168)]:
        t.rect("Trim", w * 0.5, -0.178, z, w, d, r, "dedfda")
    for x in [-1.26, 1.26]:
        door(t, 0.5 * w + x, -0.192, 2.16, 2.46, "969e9d")
    return {"type": "paired aluminium fins", "bays": bays, "window_bands": 7}


def oriel(t, x, width, spring, z, levels, stone, angular):
    """Windowed projection with glazed returns, brackets and a copper cap."""
    front = width * (0.52 if angular else 0.83)
    d = 0.937 if angular else 0.662
    a, b = (width - front) / 2, d - 0.127
    slant = math.degrees(math.atan2(b, a))
    extent = math.hypot(a, b)
    edge = t.move(x, -d, 0)
    faces = [(edge, front)]
    for i in (-1, 1):
        faces.append((t.move(x + i * (front + width) * 0.25, -(d + 0.127) * 0.5, 0, i * slant), extent))
    for panel, w in faces:
        panel.rect("Wall", 0, 0.023, (spring + z) * 0.5, w + 0.006, 0.073, z - spring, stone)
        for base, delta, rise, tint in [
            (spring, 0.07, 0.27, "b8ab94"),
            (spring + 0.172, 0.166, 0.117, stone),
            (z - 0.18, 0.155, 0.107, "ded7c5"),
            (z - 0.072, 0.25, 0.112, "6f827c"),
        ]:
            panel.rect("Stone", 0, -delta * 0.291, base, w + 0.037, delta, rise, tint)
        fitted(
            panel,
            0,
            -0.047,
            levels,
            w - 0.176,
            1.84,
            bar=0.048,
            mullions=0 if w < 1.21 else (1 if w < 2.14 else 2),
            rail=0.704,
            glass="495856",
            trim="eeeae0",
            sill=False,
        )
        panel.rect("Stone", 0, -0.182, levels - 0.996, w - 0.039, 0.166, 0.101, "c7bda9")
        panel.rect("Stone", 0, -0.064, levels + 1.017, w - 0.169, 0.092, 0.134, "d2c6ae")
    t.rect("Tile", x, -d * 0.48, z - 0.054, front + 0.041, d + 0.17, 0.091, "657972")
    t.rect(
        "Stone",
        x + np.array([-0.32, 0.32]) * width,
        -d * 0.373,
        spring - 0.246,
        0.263,
        d * 0.69,
        0.52,
        "baad96",
    )
    t.rect("Stone", x, -d * 0.493, spring - 0.075, front, d, 0.12, "aaa08d")


def lake_row(t, w, h, pattern):
    """Utoquai 37–43. Positions read separately on each of four frontages."""
    base, main, entry, marks, roof = pattern.split("/")
    entry, _, extra = entry.partition("+")
    axes = [(float(mark[:-1]), mark[-1]) for mark in marks.split()]
    head = 5.31
    courses = np.linspace(head + 0.41, h - 0.68, 5)
    levels = between(courses)
    plinth(t, w, head, base)
    t.rect("Wall", w * 0.5, -0.036, (h + head) * 0.5, w - 0.036, 0.091, h - head, main)
    drain(t, w - 0.112, -0.271, h)
    if extra == "return":
        # Adjoining 1.17 m return of the same surveyed building (wall 3).
        t.rect("Wall", -0.582, -0.043, h * 0.5 - 0.18, 1.158, 0.115, h + 0.28, main)
        plinth(t.move(-1.166, 0.0, 0.0), 1.166, head, base)
        t.rect("Stone", -0.582, -0.162, h - 0.13, 1.165, 0.369, 0.258, "d2c4a6")
        drain(t, -0.973, -0.236, h)
    for z in np.arange(0.493, head - 0.15, 0.421):
        t.rect("Stone", 0.5 * w, -0.107, z, w - 0.089, 0.028, 0.018, "918977")
    for u in (0.173, w - 0.173):
        t.rect("Wall", u, -0.118, (h + head) * 0.5, 0.242, 0.169, h - head, "dacebb")
    for rise, wide, thick, color in [
        (-0.028, 0.478, 0.139, "8f7566"),
        (-0.175, 0.371, 0.113, "e0d5bd"),
        (-0.36, 0.25, 0.199, "c2b9a8"),
        (-0.528, 0.176, 0.061, "dfdccd"),
    ]:
        t.rect("Stone", w * 0.5, -wide * 0.51, h + rise, w - 0.038, wide, thick, color)
    t.rect("Stone", np.arange(0.298, w - 0.111, 0.384), -0.204, h - 0.49, 0.116, 0.179, 0.178, "d9d5c3")
    for i, (x, form) in enumerate(axes):
        if form in ("o", "b"):
            oriel(
                t,
                x,
                3.32 if form == "b" else 3.61,
                head + 0.215,
                h - 0.594,
                levels,
                "e0d6c3" if form == "b" else "d9ccb6",
                form == "o",
            )
        else:
            width = {"s": 1.19, "d": 1.794, "t": 2.294}[form]
            fitted(
                t,
                x,
                -0.079,
                levels,
                width,
                1.865,
                mullions=2 if form == "t" else 1,
                stone="d1c6b2",
                glass="4b5a5c",
                trim="f5f1df",
                bar=0.064,
                rail=0.69,
            )
            for side in (-1, 1):
                t.rect(
                    "Iron", x + side * (width * 0.5 - 0.082), -0.235, levels, 0.027, 0.035, 1.743, "757976"
                )
            if i % 3 == 1:
                t.rect("Shade", x, -0.237, levels[2] + 0.33, width - 0.219, 0.057, 1.03, "bdb6a2")
                t.rect("Trim", x, -0.269, levels[2] - 0.18, width - 0.216, 0.035, 0.063, "9f9681")
        if i == int(entry):
            door(t, x, -0.132, 1.8, 3.16, "d9cab1")
            t.arch(x, -0.43, 3.198, 1.04, trim=0.153, color="cdbc9e")
            t.rect("Metal", x, -0.498, 3.123, 2.33, 0.952, 0.088, "62716c")
            continue
        width = 1.22 if form == "s" else 1.866 if form == "d" else 2.15
        fitted(
            t,
            x,
            -0.115,
            2.982,
            width,
            2.147,
            mullions=2 if width > 1.85 else 1,
            bar=0.065,
            trim="e9e2d2",
            glass="484d46",
            rail=0.65,
            stone="cbbfa9",
        )
        t.rect("Iron", x, -0.133, 0.655, width, 0.058, 0.547, "41413e")
        t.rect("Stone", x, -0.171, 0.973, width + 0.128, 0.307, 0.137, "b7a990")
        t.rect(
            "Iron",
            spread(x - width / 2 + 0.11, x + width / 2 - 0.11, 0.12),
            -0.194,
            0.662,
            0.017,
            0.024,
            0.51,
            "646562",
        )
        t.rect("Stone", x, -0.155, 4.411, 0.218, 0.288, 0.403, "d5c8ad")
    for mark in roof.split():
        form, width = {"s": ("small", 1.47), "g": ("gable", 4.249), "c": ("shell", 9.983)}[mark[-1]]
        dormer(t, float(mark[:-1]), h - 0.563, width, form)
    t.stroke("Metal", (0.045, -0.557, h - 0.531), (w - 0.039, -0.557, h - 0.531), 0.101, "706657", 8)
    return {
        "dormers": len(roof.split()),
        "type": "plaster, ashlar and projecting bays",
        "levels": 5,
        "axes": len(axes),
        "oriels": sum(k in ("o", "b") for _, k in axes),
    }


def book(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[2] / "examples" / "zurich"
    return Book(
        root / "frontages.csv",
        {
            "court": curtain,
            "oriels": lake_row,
            "annex": annex,
            "grid": grid,
            "historic": historic,
            "brick": brickworks,
            "dwelling": dwelling,
            "ribbons": frascati,
            "capital": assurance,
            "portico": portico,
            "hotel-return": hotel_return,
            "workshop": workshop,
            "depot": depot,
            "painted": painted,
        },
        extras=(annex_extras, office_entry),
        drawings=Drawings(root)
        if (root / "elevations.csv").exists() or (root / "openings.csv").exists()
        else None,
    )
