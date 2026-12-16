"""Repeatable solid elevation patterns; position, width and counts live in the book."""

from __future__ import annotations

import numpy as np

from .fitout import fitted, drain
from .joinery import v3
from .orders import MOULDING, OXIDE, archlight, cornice, extrude, gable, oculus


def dormer(t, x, sill, width, shape):
    """Raised dormer over the WFS roof. Eaves use the measured local frame."""
    t = t.move(x, 0.0, sill)
    u = width * 0.5
    if shape == "small":
        t.rect("Tile", 0.0, 0.556, 0.78, width, 1.287, 1.744, "664d43")
        fitted(t, 0.0, -0.111, 0.877, width - 0.251, 1.28, bar=0.049, mullions=1, trim="d2c7b3", sill=False)
        t.rect("Metal", 0.0, 0.346, 1.643, width + 0.27, 1.18, 0.112, "8d8679")
        return
    big = shape == "shell"
    high = 1.951 if big else 1.807
    t.rect("Wall", 0.0, 0.618, 0.773, width, 1.576, high + 0.435, "efe4d1" if big else "b38b69")
    if big:
        for edge in (1, -1):
            fitted(t, edge * 3.862, -0.205, 0.969, 1.324, 1.653, mullions=1, trim="e9e1cd")
            t.rect("Timber", edge * 4.866, -0.302, 0.932, 0.487, 0.213, 1.611, "3d7863")
        fitted(t, [-1.867, 0.0, 1.867], -0.195, 1.027, 1.179, 1.614, mullions=1, trim="eadcca")
        for c in [-2.761, -0.89, 0.934, 2.792]:
            t.rect("Timber", c, -0.236, 0.997, 0.54, 0.175, 1.551, "366953")
            t.rect("Timber", c, -0.364, np.arange(0.271, 1.768, 0.111), 0.428, 0.106, 0.047, "4c7963")
        # The curved baroque gable has a circular light; the roof is tucked
        # behind it. The silhouette is taken from a whole-row rectification.
        x = np.linspace(-u, u, 45)
        z = high + 2.854 * np.power(0.5 + 0.5 * np.cos(np.pi * x / u), 1.214)
        t.panel(
            "Wall",
            (x[:-1], -0.236, high - 0.044),
            (x[1:], -0.236, high - 0.044),
            (x[1:], -0.236, z[1:]),
            (x[:-1], -0.236, z[:-1]),
            "e9e1ce",
        )
        t.panel(
            "Tile",
            (x[:-1], -0.374, z[:-1]),
            (x[1:], -0.374, z[1:]),
            (x[1:], 4.512, z[1:] + 0.423),
            (x[:-1], 4.512, z[:-1] + 0.423),
            "9b6448",
        )
        t.curve("Stone", v3(x, -0.359, z), 0.101, "d0b395", 8)
        t.curve("Metal", v3(x, -0.368, z + 0.104), 0.041, "736e5b", 7)
        oculus(t, 0.0, -0.243, 3.158, 0.384, 0.398)
    else:
        fitted(t, 0.0, -0.215, 1.018, width - 0.369, 1.283, bar=0.065, mullions=3, trim="e3dac8", rail=0.72)
        for s in (-1.0, 1.0):
            t.panel(
                "Tile",
                (-0.019, 0.0, high + 1.297),
                (s * (u + 0.21), -0.42, high),
                (s * (u + 0.19), 2.601, high),
                (0.0, 3.678, high + 1.298),
                "99563a",
            )
        extrude(t, [(-u, high), (u, high), (0.0, high + 1.266)], -0.253, 2.123, "Tile", "a76743")
        t.rect("Metal", 0.0, -0.351, high + 0.013, width + 0.323, 0.195, 0.154, "636f65")
    t.rect("Stone", 0.0, -0.12, -0.056, width + 0.245, 0.55, 0.156, "dacfba")
    t.rect("Metal", 0.0, -0.408, -0.115, width + 0.253, 0.183, 0.082, OXIDE)


def historic(t, w, h, pattern):
    """Street elevation and shorter square return of the east perimeter block."""
    short = pattern == "return"
    z = 17.79 if short else 18.18
    t.rect("Wall", w * 0.5, 0.014, z * 0.5 - 0.163, w, 0.136, z + 0.42, "d7c7b4")
    t.rect("Stone", w * 0.5, -0.073, 0.152, w, 0.227, 1.012, "877966")
    cornice(t, w * 0.5, -0.057, z - 0.21, w, deep=1.083)
    cornice(t, w * 0.5, -0.074, 5.693, w, deep=0.718, teeth=False)
    for u in (0.169, w - 0.15):
        drain(t, u, -0.232, z)
    if short:
        xs = np.linspace(1.527, 16.804, 5)
        bays = [21.094]
        t.rect("Stone", 20.965, -0.121, 16.883, 5.224, 0.211, 8.86, "d3bda9")
        t.rect("Metal", 9.181, -0.521, 17.399, 18.575, 1.005, 0.19, "575c54")
    else:
        xs = np.array([1.748, 4.843, 7.924, 10.931])
        bays = [16.041, 21.54, 25.487, 29.532, 33.829, 39.93]
        for u in (16.054, 39.978):
            t.rect("Wall", u, -0.106, 16.326, 6.136, 0.191, 9.616, "d1c1a9")
            cornice(t, u, -0.223, h - 0.23, 6.099, deep=0.941, teeth=False)
    for i, x in enumerate(xs):
        t.bay(x, -0.102, 2.331, 2.013, 4.061, bar=0.104, trim="5d5b4b", stone="bdb098", sill=False)
        fitted(
            t,
            x,
            -0.151,
            [7.694, 11.529, 15.497],
            1.384,
            2.284,
            bar=0.062,
            rail=0.693,
            trim="d9cebe",
            mullions=1,
            stone="dfd7c7",
            glass="454845",
        )
        if i % 3:
            t.balcony(x, -0.09, 10.177, 2.106, 0.627, wrought=False)
        gable(t, x, -0.236, 9.116, 2.111, 0.387)
        t.rect("Stone", x, -0.182, 12.926, 1.849, 0.217, 0.133, MOULDING)
    for x in bays:
        large = short or x < 19.0 or x > 37.0
        width = 3.889 if large else 3.327
        pier = width + 0.382
        t.rect("Stone", x, -0.081, 2.193, pier, 0.277, 5.774, "c4b99e")
        archlight(t, x, -0.238, 0.069, 4.994, width - 0.26, tint="293637", bars=3, stone="d7c9af")
        if 19.0 < x < 30.0 and not short:
            t.blind(x, -0.393, 2.88, width, 2.731, depth=1.187, drop=0.411)
        for j, level in enumerate((7.728, 11.565, 15.469)):
            fitted(
                t,
                x,
                -0.166,
                level,
                width - 0.273,
                2.362,
                mullions=2,
                bar=0.112,
                trim="ebe7da",
                stone="d3cbb9",
                glass="384447",
            )
        if large:
            fitted(
                t,
                x,
                -0.21,
                19.424,
                width - 0.656,
                1.414,
                mullions=3,
                bar=0.074,
                trim="f2e8d6",
                glass="495452",
            )
            for edge in (-1.0, 1.0):
                for zz in np.arange(0.437, h - 0.5, 0.47):
                    t.rect("Stone", x + edge * 2.551, -0.173, zz, 0.479, 0.274, 0.447, "c5bba6")
    return {
        "type": "historic retail and residential frontage",
        "regular_axes": len(xs),
        "arched_axes": len(bays),
    }


def grid(t, w, h, pattern):
    """Three new-build systems with different structural and glazing pitches."""
    style, cols, rows = pattern.split("/")
    nx, ny = int(cols), int(rows)
    ground, hue, trim, pane = {
        "shop": (4.36, "baaa93", "615e52", "48524f"),
        "gallery": (7.241, "c0bcb2", "b0b1ae", "485d68"),
        "office": (3.93, "aeaca2", "6e7169", "364b52"),
        "green": (3.86, "72898a", "707672", "2e4954"),
        "plaster": (4.416, "d3c5b5", "e0e0cc", "425356"),
        "repository": (0.553, "484e4b", "a59c83", "84775d"),
    }[style]
    pitch = (w - 0.248) / nx
    x = np.linspace(0.124 + pitch * 0.5, w - 0.124 - pitch * 0.5, nx)
    step = (h - ground - 0.305) / ny
    t.rect("Wall", w * 0.5, -0.046, h * 0.5 - 0.294, w - 0.033, 0.109, h + 0.704, hue)
    t.rect("Stone", w * 0.5, -0.112, 0.079, w - 0.04, 0.174, 0.769, "777266")
    if ground > 3:
        axes = nx if style == "shop" else max(2, round(w / 3.907))
        p = (w - 0.36) / axes
        xs = np.linspace(0.18 + p / 2.0, w - 0.18 - p / 2.0, axes)
        t.bay(
            xs,
            -0.191,
            0.5 * ground,
            p - 0.254,
            ground - 0.513,
            mullions=2,
            bar=0.107,
            rail=0.733,
            trim="605f58",
            glass="30404a",
            sill=False,
        )
        t.rect(
            "Stone",
            np.linspace(0.187, w - 0.187, axes + 1),
            -0.268,
            ground * 0.483,
            0.333,
            0.512,
            ground * 1.083,
            hue,
        )
        t.rect("Metal", w / 2.0, -0.242, ground - 0.083, w - 0.138, 0.456, 0.233, "595f59")
        if style == "shop":
            t.blind(
                xs[-2],
                -0.333,
                2.845,
                p * 0.892,
                1.531,
                drop=0.68,
                depth=1.21,
                edge=0.138,
                first="a53429",
                second="b64331",
            )
    for i in range(ny):
        middle = ground + step * (i + 0.5)
        width = pitch * (0.87 if style not in ("repository", "plaster") else 0.574)
        height = step * (0.769 if style in ("shop", "gallery") else 0.583)
        for k in (0, 1):
            selected = x[k::2]
            fitted(
                t,
                selected,
                -0.119,
                middle,
                width,
                height,
                mullions=1 if width > 1.552 else 0,
                bar=0.069,
                rail=0.718 if style in ("plaster", "shop") else 0,
                trim=trim,
                glass=pane if k == 0 else "465556",
                sill=False,
            )
        t.rect("Metal", 0.5 * w, -0.157, ground + i * step, w - 0.142, 0.098, 0.067, trim)
        if style in ("shop", "gallery"):
            t.rect("Stone", w * 0.5, -0.265, middle + height * 0.5 + 0.143, w - 0.093, 0.337, 0.181, hue)
        if style == "gallery":
            t.rect(
                "Shade",
                x[(i + 1) % 3 :: 4],
                -0.255,
                middle + 0.267,
                width - 0.193,
                0.07,
                height - 0.491,
                "9b9c97",
            )
    if style not in ("repository", "plaster"):
        t.rect(
            "Stone",
            np.linspace(0.117, w - 0.117, nx + 1),
            -0.298,
            (h + ground) * 0.5,
            min(pitch * 0.117, 0.436),
            0.459,
            h - ground + 0.015,
            hue,
        )
    t.rect("Metal", 0.5 * w, -0.207, h - 0.115, w, 0.405, 0.157, "575f5b")
    return {"type": style, "columns": nx, "upper_rows": ny}
