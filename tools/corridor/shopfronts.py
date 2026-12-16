"""Relief of the gallery over the tyre workshop and Bellerive's side window.

The source records a changing red and blue sign field. Artwork, typesetting
and shop fit-out are illustrative. All dimensions in metres.
"""

from __future__ import annotations

import numpy as np

from .construction import colour
from .joinery import between, spread, v3


def hotel_return(t, w, h, pattern):
    if pattern != "quay" or not (3.79 < w < 3.82 and 5.27 < h < 5.31):
        raise ValueError("Unexpected dimensions at the hotel return")
    cut = 2.165
    t.rect("Stone", w / 2, -0.043, 0.5 * h - 0.168, w + 0.012, 0.116, h + 0.336, "d5c4ad")
    t.rect("Stone", w / 2, -0.087, 0.058, w + 0.024, 0.254, 0.743, "8b8070")
    t.rect("Stone", w / 2, -0.119, np.arange(0.526, h - 0.17, 0.494), w + 0.03, 0.018, 0.015, "aea190")
    t.rect("Trim", w / 2, -0.147, h - 0.079, w + 0.082, 0.433, 0.19, "c4b49f")
    t.rect("Metal", w / 2, -0.198, h + 0.013, w + 0.146, 0.466, 0.061, "508071")
    t.bay(
        cut,
        -0.122,
        2.419,
        1.986,
        3.647,
        mullions=0,
        trim="34423c",
        rail=0.796,
        bar=0.084,
        depth=0.187,
        stone="d3c3ab",
        glass="223735",
    )
    t.rect("Metal", cut, -0.296, 3.534, 1.945, 0.116, 0.094, "8f7954")
    t.rect("Bright", np.array([cut - 0.92, cut + 0.92]), -0.254, 2.376, 0.026, 0.081, 3.362, "af9363")
    # Low garden trough. The oblique material does not support recovering
    # the text or graphic on the window, so leave the glass unobstructed.
    t.rect("Stone", w / 2, -0.467, 0.207, w - 0.131, 0.681, 0.469, "a69f92")
    t.rect("Trim", w / 2, -0.47, 0.454, w - 0.091, 0.725, 0.076, "d5c8b1")
    t.rect("Mulch", w / 2, -0.45, 0.502, w - 0.294, 0.541, 0.045)
    edges = np.linspace(0.11, w - 0.11, 6)
    for x in edges[1:-1]:
        t.rect("Stone", x, -0.812, 0.211, 0.011, 0.035, 0.407, "867d70")
    rng = np.random.default_rng(158754)
    count = 382
    x = rng.uniform(0.164, w - 0.159, count)
    y = rng.uniform(-0.754, -0.227, count)
    height = 0.556 + rng.uniform(0.033, 0.265, count) + 0.077 * np.sin(x * 5.28)
    shift = rng.uniform(-0.117, 0.117, count)
    width = rng.uniform(0.019, 0.05, count)
    dye = colour("507333") * rng.uniform(0.263, 1.419, (count, 1))
    t.panel(
        "Leaves",
        (x - width, y, 0.511),
        (x + width, y, 0.511),
        (x + shift + 0.011, y + shift, height),
        (x + shift - 0.011, y + shift, height),
        dye,
    )
    return dict(type="limestone return and single display", axes=1, planter=True)


def _roller(t, mid, width):
    t.rect("Metal", mid, -0.115, 1.788, width, 0.238, 3.58, "252d32")
    cuts = np.linspace(mid - width / 2 + 0.11, mid + width / 2 - 0.11, 5)
    windows = between(cuts)
    for i in range(6):
        z = 0.274 + 0.542 * i
        if i == 0:
            t.rect("Iron", mid, -0.252, z, width - 0.207, 0.057, 0.532, "455053")
        else:
            t.rect("Glass", windows, -0.24, z, width / 4 - 0.028, 0.043, 0.513, "233443")
        t.rect("Trim", mid, -0.283, z + 0.264, width - 0.121, 0.065, 0.046, "758384")
    t.rect("Metal", cuts, -0.293, 1.77, 0.063, 0.069, 3.57, "9badaf")
    t.rect("Metal", [mid - width * 0.5, mid + width * 0.5], -0.177, 1.803, 0.195, 0.518, 3.608, "738184")
    t.rect("Iron", mid, -0.274, 3.477, width, 0.167, 0.332, "526061")
    t.rect("Rubber", mid, -0.322, 0.041, width - 0.159, 0.073, 0.063)
    t.rect("Metal", mid - width / 2 + 0.046, -0.462, 1.247, 0.104, 0.043, 0.229, "827e67")
    t.rect("Signal", mid - width / 2 + 0.046, -0.488, 1.293, 0.063, 0.018, 0.064, "8c3624")


def _showcase(t, w, h, style):
    """An opaque graphic layer behind individually framed lights."""
    t.rect("Wall", w / 2, -0.04, h / 2 - 0.166, w, 0.114, h + 0.389, "6a7781")
    for z in (4.018, h - 0.081):
        t.rect("Bright", w / 2, -0.242, z, w + 0.116, 0.526, 0.149, "cbd1d2")
        t.rect("Metal", w / 2, -0.239, z - 0.101, w + 0.041, 0.427, 0.056, "5c6366")
    z0, z1 = 4.107, h - 0.107
    centre = (z1 + z0) * 0.5
    t.rect("Trim", w / 2, -0.12, centre, w, 0.094, z1 - z0, "16558a")
    t.rect("Trim", w / 2, -0.177, z1 - 0.295, w, 0.039, 0.591, "b92932")
    if style == "front":
        t.rect("Trim", w * 0.493, -0.194, centre, 8.998, 0.041, z1 - z0, "22313e")
        # Original radial study in the blue-red palette seen from the road.
        phi = np.linspace(0.0, np.pi * 2, 81)
        for x, z, r, tone in [
            (11.45, 5.857, 1.492, "c59b44"),
            (15.188, 6.241, 1.36, "849ba9"),
            (14.016, 6.026, 0.636, "e6b94b"),
        ]:
            t.curve("Trim", v3(x + r * np.cos(phi), -0.235, z + r * np.sin(phi)), 0.048, tone, 5)
            a = phi[::4]
            t.stroke(
                "Bright",
                (x + 0.686 * r * np.cos(a), -0.235, z + 0.686 * r * np.sin(a)),
                (x + 0.927 * r * np.cos(a + 0.033), -0.235, z + 0.927 * r * np.sin(a + 0.033)),
                0.026,
                "9db3c2",
                4,
            )
        t.letters("REIFEN", 4.24, -0.266, 5.688, 0.782, color="e4e8dc", weight=0.064)
        t.letters("SERVICE", 22.708, -0.268, 5.7, 1.006, color="ffd154", weight=0.067)
    panes = np.linspace(0.029, w - 0.029, max(4, 1 + round(w / 1.451)))
    a, b = panes[:-1], panes[1:]
    t.panel("Glazing", (a, -0.354, z0), (b, -0.354, z0), (b, -0.354, z1), (a, -0.354, z1), "9ab4c7")
    t.rect("Metal", panes, -0.344, centre, 0.034, 0.079, z1 - z0, "505b5e")
    t.rect("Bright", panes, -0.391, [z1 - 0.114], 0.072, 0.041, 0.078, "829399")
    for z in (z0 + 0.061, z1 - 0.07):
        t.rect("Bright", panes, -0.405, z, 0.094, 0.039, 0.073, "c0c5c7")


def workshop(t, w, h, pattern):
    if pattern not in {"front", "end", "north"} or not (7.93 < h < 8.12):
        raise ValueError("Unexpected body at the glazed workshop")
    _showcase(t, w, h, pattern)
    t.rect("Trim", w * 0.5, -0.171, 0.091, w, 0.382, 0.532, "616b6d")
    t.rect("Iron", w * 0.5, -0.227, 3.748, w, 0.466, 0.37, "546169")
    t.rect("Metal", w * 0.5, -0.244, 3.941, w + 0.048, 0.57, 0.094, "bdc4c3")
    if pattern == "front":
        t.rect("Metal", 3.533, -0.078, 1.839, 7.034, 0.18, 3.699, "879fae")
        t.rect("Bright", np.arange(0.075, 6.962, 0.169), -0.171, 1.874, 0.041, 0.034, 3.46, "c4d0d7")
        t.rect("Iron", 3.419, -0.239, 2.934, 5.628, 0.097, 0.722, "6e848c")
        t.letters("MONTAGE", 3.413, -0.364, 2.921, 0.484, color="db4145", weight=0.077)
        t.bay(8.802, -0.151, 1.808, 3.53, 3.509, mullions=2, trim="c9c1a1", glass="264451", sill=False)
        cuts = np.linspace(10.678, w - 0.165, 4)
        for mid in between(cuts):
            _roller(t, mid, cuts[1] - cuts[0] - 0.059)
        t.rect("Metal", w * 0.591, -0.607, 3.918, w * 0.803, 1.151, 0.109, "b3c1c9")
        t.rect("Metal", w * 0.591, -1.162, 3.993, w * 0.805, 0.101, 0.093, "e4eaed")
        t.rect("Lamp", np.linspace(8.0, 26.5, 7), -0.834, 3.852, 1.063, 0.169, 0.037, "dddcd1")
        t.rect("Stone", w * 0.69, -0.714, -0.016, w * 0.611, 1.256, 0.072, "949589")
    else:
        t.rect("Bright", spread(0.045, w - 0.045, 0.16), -0.122, 1.906, 0.047, 0.044, 3.472, "afb9be")
        if pattern == "north":
            t.bay(3.046, -0.153, 1.463, 4.838, 2.889, mullions=4, trim="889292", sill=False)
    return dict(
        type="tyre workshop and glazed gallery",
        shutters=3 if pattern == "front" else 0,
        sign="interpretation",
        layer_m=4.02,
    )
