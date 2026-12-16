"""Civic and domestic elevations seen on both shores.

The frontage book records the planes that survived survey checks. Details
behind an arcade, balusters, blind positions, brick bond and relief of the
pediments are modelled, not resolved in the aerial mesh.
"""

from __future__ import annotations

import numpy as np

from .construction import colour
from .fitout import drain, fitted
from .joinery import Frame
from .orders import MARBLE, HONEY, MOULDING, OXIDE, archlight, cornice, gable, rail


def dwelling(t, w, h, pattern):
    axes, dye, balconies = pattern.split("/")
    count = int(axes)
    x = np.linspace(w / (2 * count), w - w / (2 * count), count)
    t.rect("Wall", w * 0.5, -0.048, h * 0.5 - 0.213, w, 0.115, h + 0.429, dye)
    t.rect("Stone", w * 0.5, -0.085, 1.634, w, 0.16, 4.177, "b6ac98")
    t.rect("Stone", w * 0.5, -0.138, 0.17, w, 0.194, 0.921, "7b796d")
    cornice(t, w * 0.5, -0.117, 3.659, w, deep=0.665, teeth=False)
    cornice(t, w * 0.5, -0.111, h - 0.165, w, deep=0.914)
    drain(t, w - 0.141, -0.279, h)
    for i, centre in enumerate(x):
        entry = i == (count - 1) // 2
        if entry:
            t.bay(centre, -0.249, 1.606, 1.656, 3.01, bar=0.093, rail=0.77, trim="574739", sill=False)
            t.rect("Bright", centre + np.array([-0.088, 0.088]), -0.406, 1.344, 0.036, 0.05, 0.624, "bda469")
            t.rect("Stone", centre, -0.49, 3.256, 1.983, 0.888, 0.098, HONEY)
        else:
            fitted(t, centre, -0.209, 1.968, 1.453, 1.843, trim="ddd7c9", mullions=1, glass="444e50")
        levels = np.linspace(5.142, h - 1.372, 4)
        if str(i) in balconies:
            fitted(t, centre, -0.182, levels - 0.108, 1.831, 2.201, trim="e7e3d4", mullions=2)
            for z in levels:
                t.balcony(centre, -0.139, z - 1.333, 2.684, 1.164, wrought=False, tint="515a54")
        else:
            fitted(t, centre, -0.114, levels, 1.329, 1.783, trim="e7e3dc", mullions=1, rail=0.673)
            if w / count > 3.0:
                for s in (-1, 1):
                    t.rect("Timber", centre + s * 1.018, -0.166, levels, 0.628, 0.119, 1.788, "54645c")
                    t.rect(
                        "Timber",
                        centre + s * 1.018,
                        -0.238,
                        (levels[:, None] + np.arange(-0.712, 0.76, 0.123)).ravel(),
                        0.536,
                        0.034,
                        0.051,
                        "738171",
                    )
    return dict(type="stucco and shutters", axes=count, projecting_stacks=len(balconies.strip("-")))


def frascati(t, w, h, pattern):
    t.rect("Wall", 0.5 * w, -0.032, h * 0.5 - 0.224, w, 0.091, h + 0.483, "e4dfce")
    for side in (-1.0, 1.0):
        x = 0.5 * w + side * np.array([5.483, 11.382])
        t.rect("Iron", x, -0.113, 2.112, 4.993, 0.169, 4.362, "343738")
        fitted(
            t, x, -0.234, 2.061, 4.615, 3.964, trim="969891", mullions=4, bar=0.086, rail=0.565, sill=False
        )
        t.rect("Stone", x, -0.288, 0.158, 5.086, 0.353, 0.424, "817d76")
        for z in (6.554, 9.851):
            fitted(t, x, -0.077, z, 4.603, 1.222, mullions=4, bar=0.157, trim="e4e0d3", rail=0)
        t.rect("Stone", 0.5 * w + side * 1.896, -0.172, h * 0.5, 0.289, 0.384, h, "d8d5c8")
    fitted(t, w * 0.5, -0.217, 7.348, 3.012, 7.167, mullions=3, bar=0.121, trim="f7f4ec", sill=False, rail=0)
    t.rect("Trim", w * 0.5, -0.315, np.linspace(4.771, 10.041, 4), 3.198, 0.186, 0.096, "e1e0d6")
    t.bay(w * 0.5, -0.189, 1.789, 3.117, 3.575, mullions=2, rail=0.821, sill=False, trim="736957")
    t.rect("Metal", w * 0.5, -0.626, 3.579, 3.751, 1.27, 0.073, OXIDE)
    t.rect("Trim", w * 0.5, -0.153, h - 0.189, w, 0.49, 0.377, "d0cebf")
    return dict(type="ribbon windows and central stair", axes=5)


def brickworks(t, w, h, pattern):
    """Street-side brickwork with blind and glazed fields kept distinct."""
    axes, style = pattern.split("/")
    n = int(axes)
    wall = "a33f29" if style == "bays" else "aa472e"
    t.rect("Wall", w * 0.5, -0.064, 0.5 * h - 0.156, w, 0.156, h + 0.365, wall)
    # Vary the brick tint by course. Individual bricks at the springing
    # give a readable arch without many thousands of coplanar joints.
    z = np.arange(0.27, h - 0.266, 0.096)
    colours = np.array([colour(c) for c in ("9a3f2e", "954433", "a94930", "9b412d", "a74531")])
    t.rect("Tile", w * 0.5, -0.143, z, w - 0.012, 0.019, 0.086, colours[(np.arange(len(z)) * 7) % 5])
    t.rect("Stone", w * 0.5, -0.127, 0.21, w, 0.267, 0.891, "86786b")
    centres = np.linspace(0.5 * w / n, w - 0.5 * w / n, n)
    t.rect("Tile", np.linspace(0.129, w - 0.129, n + 1), -0.218, h * 0.485, 0.286, 0.352, h + 0.098, "ab472f")
    t.rect("Stone", w * 0.5, -0.214, 3.413, w, 0.346, 0.17, "cda37f")
    t.rect("Tile", w * 0.5, -0.253, h - 0.242, w, 0.509, 0.302, "9c4127")
    t.rect("Metal", w * 0.5, -0.261, h - 0.066, w, 0.586, 0.089, "7d7565")
    t.rect("Stone", np.arange(0.211, w, 0.312), -0.196, h - 0.471, 0.173, 0.421, 0.276, "ba6648")
    for i, x in enumerate(centres):
        if style in ("bays", "return", "gable"):
            # Local side bays include pipes and a painted lower wall. No
            # attempt to invent the text of the murals in the oblique survey.
            t.rect("Tile", x, -0.179, 1.912, 1.378, 0.084, 2.088, "8a3626")
            for level in (h - 7.849, h - 3.229):
                archlight(
                    t,
                    x,
                    -0.204,
                    level - 1.191,
                    level + 1.422,
                    1.496,
                    tint="c5b899" if style == "return" and i % 3 else "453838",
                    stone="b56a48",
                    bars=2,
                )
                t.rect("Metal", x, -0.309, level - 0.157, 1.419, 0.069, 0.044, "70443b")
                t.rect("Tile", x, -0.356, level + 1.424, 0.263, 0.235, 0.529, "c7896a")
            t.rect("Stone", x, -0.295, h - 5.489, w / n + 0.023, 0.529, 0.187, "c78560")
        elif style == "workshop":
            # Two tiers of apertures in the recessed wings. The angular
            # canopy deliberately does not extend into a neighbouring court.
            ht = (h - 1.43) / 2
            fitted(
                t,
                x,
                -0.176,
                [ht * 0.52 + 0.49, ht * 1.51 + 0.49],
                min(2.47, w / n * 0.68),
                min(ht * 0.64, 2.25),
                trim="563c2f",
                stone="bb6846",
                mullions=2,
                glass="38454b",
            )
            t.rect("Bright", x, -0.506, ht + 1.08, w / n, 0.855, 0.103, "959588")
            t.stroke(
                "Iron", (x + 0.23, -0.333, ht + 1.717), (x + 0.23, -0.834, ht + 1.115), 0.031, "4b4343", 6
            )
        else:
            if i % 4 == 1:
                t.bay(
                    x, -0.322, 1.613, 2.36, 3.131, mullions=1, trim="6e2722", bar=0.081, rail=0.81, sill=False
                )
            else:
                t.rect("Tile", x, -0.174, 1.835, 2.393, 0.043, 2.747, "883826")
            t.rect("Tile", x, -0.178, 5.146, 2.427, 0.053, 2.826, "973b29")
        if i % 3 == 0:
            drain(t, x + w / n * 0.419, -0.373, h)
    return dict(type="brick, blind fields and arches", axes=n, form=style)


def assurance(t, w, h, pattern):
    """The two four-axis bays give a visual baseline for the projecting entrance."""
    n = int(pattern)
    xs = np.linspace(0.5 * w / n, w - 0.5 * w / n, n)
    t.rect("Wall", 0.5 * w, -0.057, h * 0.5 - 0.323, w, 0.147, h + 0.694, "ddcfb9")
    t.rect("Stone", 0.5 * w, -0.119, 3.342, w, 0.235, 7.761, "b2a48d")
    t.rect("Stone", 0.5 * w, -0.15, np.arange(0.397, 7.293, 0.315), w, 0.216, 0.277, "c5bba9")
    cornice(t, w * 0.5, -0.116, 7.423, w, deep=1.036)
    cornice(t, w * 0.5, -0.162, 19.36, w, deep=1.426)
    for x in xs:
        fitted(t, x, -0.263, 1.589, 1.537, 1.17, bar=0.097, mullions=2, glass="354d48", rail=0)
        archlight(t, x, -0.274, 3.103, 5.871, 1.384, tint="354744", stone="cfc1aa")
        for z, height in ((9.628, 2.271), (13.679, 3.284), (18.071, 1.613)):
            fitted(
                t,
                x,
                -0.182,
                z,
                1.29,
                height,
                mullions=2,
                bar=0.063,
                trim="faf8ec",
                glass="637f83",
                rail=0.693,
                sill=True,
            )
            t.rect(
                "Trim",
                x,
                -0.299,
                np.linspace(z - 0.3 * height, z + 0.213 * height, 3),
                1.343,
                0.122,
                0.063,
                MOULDING,
            )
        t.rect("Stone", x, -0.259, 15.891, 0.286, 0.243, 0.681, MARBLE)
        t.rect("Glass", x, -0.207, 20.959, 1.192, 0.202, 1.013, "3d4c4c")
        t.rect("Metal", x, -0.529, 21.617, 1.662, 0.781, 0.088, OXIDE)
    edges = (xs[:-1] + xs[1:]) * 0.5
    t.rect("Stone", edges, -0.253, 13.22, 0.596, 0.414, 11.788, "d1c2ad")
    for z, dy, h1, w1 in [
        (7.586, 0.61, 0.34, 1.239),
        (7.887, 0.515, 0.207, 0.954),
        (18.862, 0.609, 0.492, 1.026),
    ]:
        t.rect("Stone", edges, -0.276, z, w1, dy, h1, MARBLE)
    return dict(type="pilastered office wing", axes=n, glazed_levels=4)


def portico(t, w, h, pattern):
    columns = pattern == "centre"
    xs = np.linspace(w * 0.149, w * 0.851, 3 if columns else 5)
    t.rect("Wall", w * 0.5, -0.054, 0.5 * h - 0.185, w, 0.131, h + 0.415, "dfd5c2")
    t.rect("Stone", w * 0.5, -0.126, 3.147, w, 0.158, 7.216, "b9a889")
    cornice(t, w * 0.5, -0.139, 6.824, w, deep=0.795)
    cornice(t, w * 0.5, -0.139, h - 0.239, w, deep=1.452)
    for x in xs:
        if columns:
            archlight(t, x, -0.178, 7.522, 10.866, 1.826, tint="525f5d", bars=2)
            fitted(t, x, -0.142, [13.429, 16.396], 3.216, 2.352, trim="605c50", mullions=2)
            rail(t, x, -0.475, 11.19, 3.292, h=0.697)
        else:
            fitted(
                t,
                x,
                -0.158,
                [4.424, 8.972, 13.236, 16.986],
                1.411,
                2.236,
                bar=0.073,
                stone="c9bfac",
                mullions=1,
            )
            gable(t, x, -0.409, 14.717, 2.012, 0.497)
            t.bay(x, -0.239, 1.026, 1.323, 1.203, trim="4b514e", bar=0.062, rail=0, sill=False)
    if columns:
        for x in (2.068, 3.35, w - 3.35, w - 2.068):
            t.turning(
                "Stone",
                x,
                -0.997,
                0.133,
                [
                    (0.0, 0.421),
                    (0.303, 0.459),
                    (0.562, 0.351),
                    (0.777, 0.343),
                    (5.494, 0.291),
                    (5.677, 0.39),
                    (5.89, 0.465),
                ],
                MARBLE,
                14,
            )
        t.rect("Glass", w * 0.5, -0.243, 2.656, 4.811, 0.354, 5.81, "2f3f43")
        t.rect(
            "Bright",
            w * 0.5 + np.array([-1.787, -0.61, 0.61, 1.787]),
            -0.428,
            2.491,
            0.081,
            0.069,
            4.988,
            "8c806b",
        )
        t.rect("Stone", w * 0.5, -0.688, 6.173, 11.617, 1.546, 0.438, HONEY)
        gable(t, w * 0.5, -1.349, 6.527, 9.947, 1.41)
        pillars = np.linspace(0.423, w - 0.423, 4)
        t.rect("Stone", w * 0.5, -0.76, 0.024, 11.78, 1.642, 0.32, "9a917d")
        t.rect("Stone", w * 0.5, -0.646, 11.121, w + 0.023, 1.07, 0.243, "b8a888")
        t.rect("Stone", w * 0.5, -0.625, 18.147, w + 0.023, 1.039, 0.472, "c6bbab")
        cornice(t, w * 0.5, -0.478, 18.579, w, deep=1.221)
        t.turning(
            "Stone",
            pillars,
            -0.454,
            11.151,
            [
                (0, 0.59),
                (0.185, 0.58),
                (0.442, 0.47),
                (0.631, 0.406),
                (6.319, 0.387),
                (6.605, 0.533),
                (6.822, 0.644),
            ],
            "d1c6ac",
            17,
        )
    else:
        drain(t, 0.146, -0.293, h)
    return dict(type="historic insurance tower" if columns else "historic insurance wing", axes=len(xs))


def office_entry(b, base, proof):
    if b.key == "z45b11a7d000031bc" and b.egid == 2366867:
        entrance = Frame.bearing(base, [-655.0, 31.0, 7.5], 93.45).move(245.33, -1.67, 0.061)
        for i, tower_x in enumerate((-12.368, 12.618)):
            tower = entrance.move(tower_x, 0.968 if i else 1.011, 0)
            tower.rect("Wall", 0.0, -0.031, 13.071, 4.719, 0.121, 26.576, "e1d7c2")
            for end in (-1.0, 1.0):
                tower.pilaster(1.873 * end, -0.117, 6.846, 18.977, 0.557)
            archlight(tower, 0.0, -0.154, 0.619, 4.766, 1.887, tint="36403d", bars=2)
            for z in (8.79, 12.767, 16.634):
                fitted(tower, 0.0, -0.148, z, 1.664, 2.484, trim="e7dfcd", stone="cdbba4", mullions=1)
                gable(tower, 0.0, -0.409, z + 1.473, 2.381, 0.466)
            fitted(tower, 0.0, -0.166, 23.217, 2.419, 2.318, trim="e2d9c5", mullions=2)
            for z in (6.74, 19.315, 21.528, 25.162, 26.183):
                cornice(tower, 0.0, -0.153, z, 4.806, deep=0.877, teeth=z > 18.0)
            inner = tower.move(3.845 if i == 0 else -3.798, 0.459, 0)
            inner.rect("Wall", 0.0, -0.136, 9.763, 2.789, 0.314, 19.874, "e3d4b8")
            fitted(
                inner,
                0.0,
                -0.306,
                [4.27, 8.949, 13.294, 17.11],
                1.497,
                2.377,
                trim="e3dacc",
                stone="cfc5b7",
                mullions=1,
            )
        proof["towers"] = dict(count=2, source="2025 municipal elevation")
        return
    if b.key != "z45b11a88000032f1" or b.egid != 302047079:
        return
    # The adjacent registered planes terminate at -77.85 and -68.84 m
    # in the same quay-axis section.
    t = Frame.bearing(base, [-655.0, 31.0, 7.5], 93.45).move(-73.346, 0.294, 0.215)
    # The centre projects forward on two compound curves. Covering
    # a flat plane behind that shell would bury the windows and doorway.
    for side in (-1.0, 1.0):
        wing = t.move(side * 2.408, -2.105, 0.0)
        wing.rect("Wall", 0.0, 0.225, 13.456, 1.928, 0.66, 13.802, "d8c9b3")
        for z, h in ((9.985, 2.21), (13.823, 2.974), (18.31, 1.141)):
            fitted(wing, 0.0, -0.148, z, 1.434, h, bar=0.071, mullions=2, trim="f0eddf", rail=0.689)
        cornice(wing, 0.0, -0.128, 19.586, 2.013, deep=0.874)
        t.pilaster(side * 1.232, -1.43, 7.512, 19.289, 0.446, "d3c6ae")
        t.pilaster(side * 3.691, -1.372, 7.51, 19.299, 0.557, "d3c6ae")
    t.rect("Stone", 0.0, -1.752, 0.772, 8.66, 3.743, 2.71, "a09684")
    t.rect("Stone", 0.0, -1.836, 2.119, 8.716, 3.753, 0.093, "b8ad96")
    for i in range(11):
        y = -6.244 + i * 0.278
        top = 0.241 + i * 0.187
        t.rect("Stone", 0.0, y, (top - 0.612) * 0.5, 5.354, 0.354, top + 0.612, "aca58f")
        t.rect("Stone", 0.0, y - 0.143, top - 0.023, 5.379, 0.112, 0.053, "ccc2a5")
        if not i % 2:
            for x in (-2.487, 2.487):
                t.stroke("Iron", (x, y, top), (x, y, top + 0.951), 0.022, "474943", 7)
                t.turning("Metal", x, y, top, [(0.0, 0.056), (0.051, 0.057), (0.087, 0.022)], "847758", 10)
    for side in (-1.0, 1.0):
        x = side * 2.487
        t.stroke("Bright", (x, -6.496, 1.019), (x, -3.464, 3.062), 0.036, "615946", 8, cap=True)
        t.stroke("Bright", (x, -3.464, 3.062), (x, -3.23, 3.062), 0.036, "615946", 8, cap=True)
        for i in range(5):
            t.rect("Stone", side * 3.47, -3.625, 0.098 + i * 0.431, 1.611, 0.046, 0.025, "857e74")
    for x in (-3.561, -2.381, 2.381, 3.561):
        t.turning(
            "Stone",
            x,
            -3.023,
            2.152,
            [(0, 0.53), (0.244, 0.497), (0.446, 0.376), (4.227, 0.339), (4.571, 0.453), (4.763, 0.6)],
            "d5c7af",
            16,
        )
    t.rect("Stone", 0.0, -2.105, 7.124, 8.55, 3.196, 0.464, HONEY)
    rail(t, 0.0, -3.411, 7.393, 8.285, h=1.069)
    archlight(t, 0.0, -1.712, 2.181, 6.397, 3.187, bars=3, stone="cabc9d")
    cornice(t, 0.0, -3.672, 7.166, 8.6, deep=0.863)
    cornice(t, 0.0, -1.846, 19.395, 9.136, deep=1.138)
    proof["portico"] = dict(source="2025 municipal elevation", detail="interpreted steps and portico")
