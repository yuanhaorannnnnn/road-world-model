"""Present-day wing and rooftop terrace, registered to the opera plan.

The roof outlines and heights come from town solids. The groups of white
parasols and planted volumes were traced on the rectified summer mesh.
The table settings and the individual boxes and plants are illustrative.
"""

from __future__ import annotations

import numpy as np

from .construction import colour
from .arbor import topiary
from .joinery import Frame
from .fitout import fitted
from .lakehouse import _parasol
from .platz import CENTRE, FRONT


# Image coordinates, pixel size .058 m, 740 by 750 pixels. The centre of
# this local orthographic view is at (34,16) in the building frame.
CAFE = (
    (220, 432),
    (293, 426),
    (347, 432),
    (388, 454),
    (242, 487),
    (316, 494),
    (440, 525),
    (310, 550),
    (486, 584),
    (447, 613),
    (496, 632),
    (249, 675),
    (346, 688),
    (460, 679),
    (194, 731),
    (254, 733),
    (314, 733),
    (378, 733),
    (440, 733),
    (503, 733),
)
PLANTS = (
    (202, 356),
    (256, 359),
    (317, 350),
    (367, 349),
    (424, 358),
    (232, 534),
    (362, 529),
    (399, 551),
    (301, 583),
    (372, 588),
    (253, 619),
    (340, 625),
    (303, 650),
    (411, 645),
)


def _bistro(t, r, variant):
    top = 0.774
    t.turning(
        "Metal",
        0.0,
        0.0,
        0.0,
        [(0.0, 0.365), (0.041, 0.36), (0.072, 0.09), (0.099, 0.055), (0.66, 0.049), (0.757, 0.158)],
        "434c4d",
        9,
    )
    t.rect("Stone", 0.0, 0.0, top, 0.932, 0.841, 0.051, "d7cec2")
    # Folding slatted chairs with a narrow frame.
    for i in range(4):
        if i == 3 and variant % 3 == 2:
            continue
        c = t.move(0.0, 0.0, 0.0, i * 90.0 + (-1 if i % 2 else 1) * variant * 0.531).move(0.0, -0.792, 0.0)
        for sign in (-1.0, 1.0):
            x = 0.196 * sign
            c.stroke("Iron", (x, -0.212, 0.019), (x, 0.169, 0.453), 0.019, "63746f", 5)
            c.stroke("Iron", (x, 0.201, 0.019), (x, -0.267, 0.859), 0.019, "63746f", 5)
        c.rect("Timber", 0.0, np.linspace(-0.175, 0.159, 4), 0.453, 0.412, 0.096, 0.033, "ac8761")
        c.rect("Timber", 0.0, -0.259, [0.752, 0.818], 0.461, 0.028, 0.051, "a78863")
    _parasol(t, 0.0, 0.0, 0.0, r, "e7e3d8" if variant % 3 else "f0f0e9")


def shrub(t, r, seed):
    gen = np.random.default_rng(seed)
    t.rect("Stone", 0.0, 0.0, 0.344, 1.691, 1.677, 0.731, "8f8880")
    t.rect("Mulch", 0.0, 0.0, 0.713, 1.522, 1.531, 0.044)
    t.stroke("Bark", (0.0, 0.0, 0.455), (0.028, 0.033, 2.21), 0.106, sides=7, top=0.068)
    for i in range(5):
        a = i * 2 * np.pi / 5.0
        t.stroke(
            "Bark",
            (0.0, 0.0, 1.29),
            (0.73 * r * np.cos(a), 0.73 * r * np.sin(a), 2.136),
            0.045,
            sides=5,
            top=0.014,
        )
    a, p = np.meshgrid(np.arange(13) * 2.0 * np.pi / 13.0, np.linspace(-1.49, 1.49, 8))
    size = r * gen.uniform(0.55, 0.71, a.shape)

    def branch(theta, phi, radius):
        return t.at(
            np.cos(theta) * np.cos(phi) * radius,
            np.sin(theta) * np.cos(phi) * radius,
            2.242 + 0.83 * np.sin(phi) * radius,
        )

    q = branch(a, p, size)
    v = np.stack([q[:-1], np.roll(q, -1, axis=1)[:-1], np.roll(q, -1, axis=1)[1:], q[1:]], axis=-2)
    dye = colour("273c1f") * gen.uniform(0.64, 1.29, (v.shape[0] * v.shape[1], 1))
    t.b.panel("Leaves", v, dye)
    topiary(t.b, t.at(0.0, 0.0, 2.32), np.array([r, r, r * 0.849]), gen)


def patio(t):
    """Lower terrace overlooking the square."""
    t.rect("Stone", 31.59, 4.573, 3.325, 22.29, 20.186, 0.157, "ad9d92")
    t.rect("Stone", 31.532, -4.337, 1.609, 22.361, 0.423, 3.353, "7c736b")
    t.rect("Glass", 31.578, -4.599, 1.382, 21.945, 0.122, 3.036, "29383b")
    t.rect("Metal", np.linspace(20.734, 42.402, 11), -4.746, 1.402, 0.079, 0.347, 3.09, "585146")
    t.rect("Tile", 31.68, -5.443, 3.151, 22.217, 0.283, 0.45, "81786f")
    t.rect("Stone", 31.58, -5.527, 3.324, 22.392, 0.395, 0.109, "dfdbd2")
    t.rail(31.65, -5.441, 3.411, 22.14, h=0.998, color="4b4d48", foot=0.15, pitch=1.827, glass=False)
    t.move(20.596, 1.473, 3.424, 90).rail(0.0, 0.0, 0.0, 13.89, h=0.982, color="50524c")
    for i, (u, v) in enumerate(CAFE):
        x, y = 34.0 + 0.058 * (u - 370.0), 16.0 + 0.058 * (375.0 - v)
        _bistro(t.move(x, y, 3.418, 21 * i), 1.479 if i < 14 else 1.505, i)
    for i, (u, v) in enumerate(PLANTS):
        x, y = 34.0 + 0.058 * (u - 370.0), 16.0 + 0.058 * (375.0 - v)
        shrub(t.move(x, y, 3.415), 1.464 if i < 5 else 1.391, 1104 + i)
    # Low garden, backed by the existing urban block.
    for k in range(3):
        t.rect("Stone", 33.484 + 2.317 * k, 24.796, 3.752, 2.238, 3.12, 0.745, "98887a")
        shrub(t.move(33.481 + 2.37 * k, 24.71, 3.781), 1.297, 711 + k)
    t.rect("Iron", 30.267, 25.282, 3.81, 1.774, 1.525, 0.949, "475c51")


def annex(t, w, h, pattern):
    """Terra-cotta cladding of the low wing with its two distinct rhythms."""
    upper = 0.757 * h
    band = h * 0.496
    t.rect("Wall", w * 0.5, -0.045, h * 0.5 - 0.28, w - 0.031, 0.124, h + 0.561, "bb805d")
    t.rect("Stone", w * 0.5, -0.124, 0.108, w, 0.252, 0.626, "716256")
    t.rect("Metal", w * 0.5, -0.134, h - 0.066, w + 0.225, 0.282, 0.213, "625b52")
    for u in np.arange(0.277, w - 0.169, 0.611):
        t.rect("Stone", u, -0.109, h * 0.5, 0.012, 0.019, h - 0.18, "835743")
    for z in np.arange(0.56, h - 0.14, 0.311):
        t.rect("Stone", 0.5 * w, -0.108, z, w - 0.028, 0.021, 0.011, "885846")
    if pattern == "lake":
        xs = np.arange(8) * 3.998 + 5.238
        fitted(t, xs, -0.148, upper, 3.55, 1.696, bar=0.079, mullions=3, trim="584d44", rail=0.57, sill=False)
        lower = np.arange(7) * 3.998 + 1.358
        fitted(
            t,
            lower[1:],
            -0.151,
            band,
            3.593,
            2.793,
            bar=0.083,
            mullions=3,
            trim="614f45",
            rail=0.62,
            sill=False,
        )
        doubles = np.arange(8) * 3.982 + 35.293
        for z in (band, upper):
            for side in (-0.68, 0.68):
                fitted(
                    t,
                    doubles + side,
                    -0.14,
                    z,
                    1.021,
                    1.673,
                    bar=0.051,
                    mullions=0,
                    trim="674d3f",
                    rail=0.696,
                    sill=True,
                )
        for i in range(16):
            x = (i + 0.456) * w / 16.0
            if 6 <= i <= 7:
                t.rect("Glass", x, -0.196, 2.392, 3.901, 0.094, 5.049, "313735")
                t.rect(
                    "Bright", x + np.array([-0.854, 0.0, 0.854]), -0.271, 2.35, 0.064, 0.113, 4.846, "6f6d65"
                )
                t.rect("Metal", x, -0.327, 3.291, 3.833, 0.352, 0.127, "5c5954")
            else:
                t.bay(
                    x,
                    -0.189,
                    1.964,
                    3.527,
                    3.353,
                    mullions=2,
                    bar=0.083,
                    rail=0.819,
                    trim="503f35",
                    glass="303e3e",
                    sill=False,
                )
            t.rect("Tile", x - 1.914, -0.321, 1.75, 0.312, 0.497, 4.46, "a86f4e")
        return {"type": "paired lights and horizontal galleries", "double_axes": 8, "large_axes": 8}
    count = int(pattern)
    pitch = w / (count + 0.45)
    x = np.linspace(pitch * 0.71, w - pitch * 0.71, count)
    for side in (-0.68, 0.68):
        for z in (band, upper):
            fitted(
                t,
                x + side,
                -0.143,
                z,
                1.133,
                1.726,
                bar=0.053,
                mullions=0,
                rail=0.65,
                trim="675047",
                glass="34413e",
            )
    fitted(t, x, -0.213, 1.824, pitch - 0.421, 3.368, mullions=2, bar=0.062, trim="634c40", sill=False)
    return {"type": "annex gable", "axes": count}


def annex_extras(b, base, proof):
    if b.key != "z46f2956800000269" or b.egid != 9011609:
        return
    t = Frame(base, CENTRE, FRONT)
    patio(t)
    # Interior face towards the restaurant terrace.
    g = t.move(42.89, 30.62, 0.0, -90.0)
    g.rect("Wall", 16.33, 0.221, 6.98, 32.72, 0.5, 7.234, "bc8563")
    g.rect("Glass", np.arange(2.0, 30.1, 2.956), -0.089, 7.953, 2.231, 0.11, 1.832, "344042")
    g.rect("Wall", 16.14, -0.172, 5.452, 32.583, 0.237, 3.724, "a46443")
    fitted(
        g,
        np.arange(1.75, 29.97, 2.882),
        -0.362,
        5.527,
        2.533,
        2.573,
        trim="493b30",
        bar=0.069,
        mullions=2,
        sill=False,
    )
    g.rect("Metal", 16.2, -0.263, 10.54, 32.83, 0.503, 0.117, "605e52")
    proof["patio"] = {"shade_candidates": len(CAFE), "planted_groups": len(PLANTS), "authored": True}
