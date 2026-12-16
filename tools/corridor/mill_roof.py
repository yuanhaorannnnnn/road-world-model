"""Interpreted Zurich mill roof fittings. Dimensions are visual, not design loads."""

from __future__ import annotations

import numpy as np

from .construction import colour
from .joinery import between, spread


def _racks(t, x, y, z, length, width, count):
    """Opposing tilted rows. Split each lane where the image shows an access path."""
    pitch = length / count
    w = pitch - 0.026
    depth = 0.48 * width
    markers = x + np.linspace(-length / 2, length / 2, count + 1)
    centres = between(markers)
    peak = 0.184 * depth
    web = "9ba5a6"
    at = np.arange(count)
    t.rect("Iron", x, y, z + 0.084, length, width - 0.088, 0.139, "414244")
    for sign in (-1, 1):
        tone = colour("233044") * (0.776 + 0.067 * ((at + 7 * sign) % 6))[:, None]
        # Top side and raking edges, with normals facing the sky.
        edge = y + sign * depth
        a, b = centres - 0.5 * sign * w, centres + 0.5 * sign * w
        t.panel(
            "Glass",
            (a, y, z + 0.18 + peak),
            (b, y, z + 0.18 + peak),
            (b, edge, z + 0.18),
            (a, edge, z + 0.18),
            tone,
        )
        t.stroke("Metal", (markers, y, z + 0.185 + peak), (markers, edge, z + 0.185), 0.014, web, 4)
        t.rect("Metal", x, edge, z + 0.164, length, 0.047, 0.052, web)
        t.rect("Metal", x, (edge + y) / 2, z + 0.188 + 0.5 * peak, length, 0.014, 0.016, "586778")
        for u in (markers[0], markers[-1]):
            t.panel(
                "Iron",
                (u, y, z + 0.069),
                (u, y, z + 0.18 + peak),
                (u, edge, z + 0.18),
                (u, edge, z + 0.069),
                "484b4e",
            )
    t.rect("Metal", x, y, z + 0.183 + peak, length, 0.034, 0.036, web)
    return 2 * count


def _ridge(t, start, end, y, z, half, rise):
    x = (start + end) * 0.5
    w = end - start
    bars = spread(start, end, 0.557)
    t.rect("Trim", x, y, z + 0.184, w, half * 2, 0.431, "9b948b")
    t.rect("Metal", x, y, z + rise + 0.436, w + 0.134, 0.134, 0.092, "b8bfba")
    for sign in (-1, 1):
        v = y + sign * half
        a, b = (start, end) if sign > 0 else (end, start)
        t.panel(
            "Glass",
            (a, y, z + rise + 0.41),
            (b, y, z + rise + 0.41),
            (b, v, z + 0.393),
            (a, v, z + 0.393),
            "567181",
        )
        t.stroke("Bright", (bars, y, z + rise + 0.432), (bars, v, z + 0.381), 0.039, "b8c0bf", 5)
        t.rect("Metal", x, v, z + 0.381, w + 0.189, 0.164, 0.132, "a8a9a4")
    for u in (start, end):
        t.b.triangles(
            "Metal",
            t.at(u, y + np.array([-half, half, 0]), z + np.array([0.38, 0.38, rise + 0.417])),
            "9c9e99",
        )


def _service(t, x, y, z, width, depth, height):
    t.rect("Iron", x, y, z + 0.127, width - 0.083, depth - 0.113, 0.295, "787669")
    t.rect("Trim", x, y, z + 0.123 + height * 0.5, width, depth, height, "c2c6c4")
    t.rect("Bright", x, y, z + 0.142 + height, width + 0.102, depth + 0.096, 0.067, "b6bfbd")
    for sign in (-1, 1):
        t.rect(
            "Iron",
            x,
            y + sign * depth * 0.5,
            z + 0.147 + 0.5 * height,
            width - 0.13,
            0.044,
            height * 0.778,
            "575655",
        )
        t.rect(
            "Metal",
            x,
            y + sign * (depth * 0.5 + 0.023),
            z + np.arange(0.281, height, 0.074),
            width - 0.172,
            0.048,
            0.037,
            "acb1b0",
        )


def trays(t, z, head_z):
    """2025 city mesh plan. The number of array bands is resolved; cell counts are not."""
    count = 0
    # Three sawtooth skylights alternating with blue photovoltaic modules.
    for axis in (9.654, 15.536, 21.347):
        _ridge(t, 0.564, 25.831, axis, z, 1.156, 1.191)
        count += _racks(t, 13.128, axis - 2.918, z, 23.862, 2.314, 21)
    for x in (-4.792, -2.993, -1.115, 28.009, 29.949, 31.886, 33.784, 35.741, 37.669):
        count += _racks(t.move(x, 13.139, z, 90), 0, 0, 0, 20.023, 1.347, 18)
    for x in (-15.279, -13.61, -11.628, -9.552, -7.842):
        m = t.move(x, 0, head_z, 90)
        count += _racks(m, 20.986, 0, 0, 3.441, 1.259, 3)
        count += _racks(
            m,
            7.361 if x != -11.628 else 6.083,
            0,
            0,
            12.055 if x != -11.628 else 9.508,
            1.259,
            11 if x != -11.628 else 8,
        )
    _service(t, 10.776, 3.836, z, 13.736, 2.131, 0.584)
    _service(t, 20.342, 3.856, z, 4.874, 2.111, 0.464)
    _service(t, -11.599, 13.518, head_z, 1.358, 2.901, 0.244)
    t.rect("Metal", 1.124, 3.759, z + 0.514, 2.587, 2.118, 1.019, "cdcfc9")
    for x in (0.399, 1.348):
        t.stroke(
            "Iron", (x, 3.825, z + 1.016), (x, 3.825, z + 1.134), 0.398, "4b5050", sides=22, cap=True
        )
        for angle in np.arange(0, np.pi, np.pi / 11):
            u, v = np.cos(angle) * 0.397, np.sin(angle) * 0.397
            t.stroke(
                "Metal", (x - u, 3.825 - v, z + 1.14), (x + u, 3.825 + v, z + 1.14), 0.013, "7a7d79", 5
            )
    return count
