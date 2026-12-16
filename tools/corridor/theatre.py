"""The historic house at Sechseläutenplatz, not the competition proposal.

Registered to the municipal ground polygon, entrance wall and roof shells.
Portal, lanterns, sculpture, fenestration and steps are visual interpretations
of the 2025 oblique survey and the cantonal inventory. Heights in this module
are relative to the lower forecourt, never a vehicle support profile.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import math

import numpy as np

from .buildings import _rings
from .fitout import fitted
from .joinery import Frame, spread, v3
from .orders import (
    ASHLAR,
    HONEY,
    MARBLE,
    MOULDING,
    OXIDE,
    SOOT,
    archlight,
    corinthian,
    cornice,
    gable,
    oculus,
    rail,
)
from .platz import CENTRE, FRONT


def _bedding(f, x, w, y, z0, z1):
    f.rect("Stone", x, y + 0.089, 0.5 * (z0 + z1), w, 0.257, z1 - z0, ASHLAR)
    f.rect("Stone", x, y - 0.052, z0 + 0.237, w, 0.214, 0.574, "858477")
    f.rect("Stone", x, y - 0.103, z0 + 0.574, w, 0.263, 0.132, "b5b09e")
    for k, z in enumerate(np.arange(z0 + 0.697, z1 - 0.125, 0.373)):
        f.rect("Stone", x, y - 0.041, z, w, 0.143, 0.348, HONEY if k % 5 else "bcb9a9")
        u = np.arange(x - w * 0.5 + 0.69 + 0.604 * (k % 2), x + w * 0.5 - 0.1, 1.247)
        f.rect("Stone", u, y - 0.116, z, 0.016, 0.017, 0.342, "8a867c")


def _shell(t, b):
    for wall in b.walls:
        result = _rings(wall)
        if not result:
            continue
        vertices = result[-1]
        p = t.local(vertices)
        if p[:, 1].max() < 4.75 and p[:, 2].min() < 16.52:
            # Open the portico and loggia instead of painting over the void.
            continue
        material, dye = ("Wall", "d9d5c9")
        if p[:, 2].min() > 24.0 or (p[:, 2].min() > 21.8 and p[:, 1].max() < 29):
            material, dye = ("Tile", "505a61")
        t.b.triangles(material, vertices, dye)
    for roof in b.roofs:
        result = _rings(roof)
        if not result:
            continue
        xyz = result[-1]
        p = t.local(xyz)
        rises = np.ptp(p[:, 2])
        if np.max(p[:, 1]) < 0.08 and np.min(p[:, 2]) < 11:
            continue
        if np.min(p[:, 2]) > 25.0 or (np.min(p[:, 2]) > 22 and p[:, 1].max() < 29):
            dye = "53585a"
        elif np.max(p[:, 2]) > 20 and np.min(p[:, 1]) < 37 and rises > 1.5:
            dye = "4b5660"
        elif rises < 0.5:
            dye = "b6ada1"
        else:
            dye = "788177"
        t.b.triangles("Tile", xyz, dye)
    # Octagonal hipped roof with raised seams. The measured shell underneath
    # determines its pitch. A small lantern closes the opening at the apex.
    for roof in b.roofs:
        p = t.local(roof[0])
        if not (16.8 < p[:, 2].min() < 18.2 and 21.8 < p[:, 2].max() < 22.8):
            continue
        for a, d in zip(p[:-1], np.diff(p, axis=0)):
            if d[2] > 3.0:
                t.stroke("Bright", a + [0.0, 0.0, 0.02], a + d + [0.0, 0.0, 0.02], 0.062, "989e98", 6)
    # The measured octagon spans 3.7 m. Its shell originally obscured the ring.
    for angle in np.arange(8) * 45:
        lantern = t.move(0.038, 26.425, 0.0, angle)
        lantern.rect("Metal", 0.0, -1.873, 23.287, 1.542, 0.126, 2.298, "516361")
        for z, h in ((22.469, 0.113), (23.99, 0.124), (24.33, 0.263)):
            lantern.rect("Bright", 0.0, -1.949, z, 1.718, 0.166, h, "73938c")
        lantern.rect("Iron", 0.0, -1.949, 23.276, 1.068, 0.037, 1.219, SOOT)
        lantern.rect("Metal", 0.0, -1.99, np.linspace(22.729, 23.791, 9), 1.099, 0.075, 0.063, "637672")
        lantern.rect("Bright", [-0.652, 0.652], -1.966, 23.236, 0.098, 0.077, 1.401, "748b83")
    t.turning(
        "Metal",
        0.0,
        26.425,
        23.636,
        [
            (0.608, 1.95),
            (0.818, 2.045),
            (0.929, 1.729),
            (1.21, 0.842),
            (1.373, 0.523),
            (1.48, 0.199),
        ],
        "628080",
        16,
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 17)[:-1]
    t.stroke(
        "Iron",
        (1.454 * np.cos(angles), 26.425 + 1.454 * np.sin(angles), 24.55),
        (1.454 * np.cos(angles), 26.425 + 1.454 * np.sin(angles), 24.821),
        0.061,
        SOOT,
        5,
    )
    t.turning(
        "Bright",
        0.0,
        26.425,
        25.095,
        [(0, 0.092), (0.117, 0.178), (0.311, 0.091), (0.467, 0.03)],
        "7d958c",
        12,
    )
    # W138–157 in the 2025 envelope give 25.2 by 18.5 m at the
    # stage-house cornice. The curved metal roof steps in above W72–78.
    for i in range(4):
        g = t.move(0.0, 45.93, 0.0, 90 * i)
        extent, half = (12.571, 9.278) if i % 2 == 0 else (9.211, 12.703)
        g.rect("Wall", 0, -half + 0.25, 20.28, 2 * extent, 0.47, 7.95, "d4d0be")
        cornice(g, 0, -half - 0.03, 16.89, extent * 2, deep=1.21, teeth=False)
        cornice(g, 0, -half - 0.04, 23.99, extent * 2 + 0.21, deep=1.57)
        ribs = spread(-extent + 0.316, extent - 0.316, 2.942)
        g.rect("Trim", ribs, -half - 0.073, 20.064, 0.289, 0.174, 5.722, "b1ab9f")
        g.rect("Trim", ribs, -half - 0.11, 23.05, 0.547, 0.323, 0.306, MOULDING)
        g.rect(
            "Trim",
            (ribs[1:] + ribs[:-1]) * 0.5,
            -half - 0.073,
            18.414,
            np.diff(ribs) - 0.6,
            0.124,
            0.134,
            "bfb7a8",
        )
        for z in (18.561, 22.753):
            g.rect("Stone", 0.0, -half - 0.105, z, 2 * extent, 0.174, 0.071, MOULDING)
        b = 7.96 if not i % 2 else 11.269
        upper = 4.206 if not i % 2 else 7.505
        # Standing seams follow the measured bend of the mansard.
        levels = (
            (24.184, b),
            (26.573, b),
            (27.89, b - 0.517),
            (28.70, b - 0.951),
            (29.29, b - 1.389),
            (30.14, b - 2.191),
            (30.473, upper + 0.958),
            (30.68, upper),
            (31.982, upper),
        )
        overhang = 3.302 if not i % 2 else -3.302
        offsets = np.linspace(-0.98, 0.98, 1 + int(2 * (b + overhang) / 0.793))
        for (z0, h0), (z1, h1) in zip(levels, levels[1:]):
            x0, x1 = offsets * (h0 + overhang), offsets * (h1 + overhang)
            g.stroke("Bright", (x0, -h0 - 0.03, z0), (x1, -h1 - 0.03, z1), 0.029, "889091", 5)
        for z, off, span in (
            (24.23, b, b + overhang),
            (31.829, upper, 11.709 - upper),
        ):
            g.rect("Metal", 0.0, -off - 0.013, z, 2 * span + 0.18, 0.214, 0.214, "798386")
        if i % 2:
            oculus(g, 0, -b + 0.164, 27.626, 0.73, 0.68)
        for x in (-extent + 0.251, extent - 0.251):
            g.turning(
                "Stone",
                x,
                -half + 0.137,
                24.074,
                [
                    (0, 0.54),
                    (0.284, 0.51),
                    (0.418, 0.31),
                    (0.647, 0.44),
                    (1.027, 0.35),
                    (1.203, 0.14),
                    (1.347, 0.263),
                    (1.441, 0.09),
                ],
                MOULDING,
                10,
            )


def _entrance(t):
    # Ground-floor walls at the rear of the projecting bays.
    t.rect("Stone", 0.0, 1.18, 3.882, 12.228, 1.773, 7.917, "9b9988")
    for k in (-1, 1):
        x = k * 8.18
        _bedding(t, x, 4.986, 0.414, -0.32, 7.361)
        t.rect("Wall", x, 0.841, 11.822, 5.033, 0.785, 9.061, MARBLE)
        t.rect("Stone", x, 0.286, 2.142, 4.883, 0.389, 0.197, "868270")
        archlight(t, x, 0.297, 3.196, 5.939, 1.461, stone="ccc7b2")
        archlight(t, x, 0.259, 8.423, 12.16, 1.673)
        t.rail(x, 0.012, 8.254, 1.814, h=0.45, gap=0.096, pitch=0.41, color="656965")
        oculus(t, x, 0.284, 13.538, 0.464, 0.613)
        for s in (-1, 1):
            edge = x + s * 1.841
            t.pilaster(edge, 0.191, 7.422, 14.95, 0.486, MOULDING)
            t.turning(
                "Stone",
                edge,
                0.066,
                7.735,
                [(0, 0.31), (0.26, 0.306), (0.32, 0.232), (6.483, 0.21), (6.615, 0.384), (6.74, 0.412)],
                MARBLE,
                14,
            )
        cornice(t, x, 0.215, 7.449, 5.08)
        cornice(t, x, 0.201, 14.954, 5.148, deep=1.26)
        gable(t, x, 0.106, 15.363, 5.133, 0.842)
        t.rect("Stone", x, 0.39, 16.636, 4.742, 0.902, 0.596, "c1bcad")
        t.rect("Stone", x, 0.329, 17.207, 3.594, 1.086, 0.489, MOULDING)
    # Three steel and glass vaults over the lowered entrance.
    t.rect("Glass", 0.0, -3.99, 1.219, 11.848, 0.187, 2.652, "283238")
    t.rect("Stone", 0.0, -1.831, 2.389, 12.075, 4.371, 0.296, "8e8c80")
    for i in (-1, 0, 1):
        face = t.move(i * 3.289, -4.167, 0.0)
        for u in np.arange(-0.846, 1.06, 0.846):
            face.rect("Metal", u, -0.149, 1.134, 0.039, 0.072, 2.302, "666b6a")
        face.rect("Glass", 0.0, -0.085, 1.252, 2.169, 0.054, 2.579, "273336")
        face.rect("Bright", [-0.082, 0.082], -0.244, 1.063, 0.037, 0.044, 0.402, "957c4d")
        a = np.linspace(0, np.pi, 17)
        x = 1.102 * np.cos(a)
        z = 2.163 + 0.93 * np.sin(a)
        for y in (-0.794, -0.464, -0.041):
            face.curve("Bright", v3(x, y, z), 0.041, "8e9799", 6)
        face.panel(
            "Glazing",
            (x[:-1], -0.79, z[:-1]),
            (x[1:], -0.79, z[1:]),
            (x[1:], -0.006, z[1:]),
            (x[:-1], -0.006, z[:-1]),
            "88a8af",
        )
        face.rect("Bright", [-1.107, 1.107], -0.784, 1.096, 0.051, 0.045, 2.205, "8e978f")
        face.rect("Metal", [-1.107, 1.107], -0.451, 0.088, 0.116, 0.884, 0.168, "525b54")
        face.rect("Metal", [-1.107, 1.107], -0.459, 2.12, 0.063, 0.809, 0.076, SOOT)
        face.rect("Metal", 0.0, -0.779, 2.14, 2.208, 0.065, 0.059, SOOT)
    p = np.linspace(-4.922, 4.922, 4)
    for j in p:
        f = t.move(j, -4.138, 2.284)
        f.rect("Stone", 0, 0, 0.21, 1.013, 0.827, 0.463, HONEY)
        for k in (-0.281, 0.281):
            f.turning(
                "Stone",
                k,
                -0.103,
                0.38,
                [
                    (0, 0.306),
                    (0.143, 0.318),
                    (0.196, 0.255),
                    (0.221, 0.27),
                    (0.282, 0.245),
                    (0.362, 0.206),
                    (1.462, 0.209),
                    (3.897, 0.185),
                    (3.935, 0.228),
                    (4.08, 0.248),
                    (4.138, 0.324),
                ],
                MOULDING,
                16,
            )
        f.rect("Trim", 0, -0.056, 4.565, 1.256, 0.863, 0.259, "d8ceb7")
    t.rect("Glass", 0.0, -3.881, 4.675, 10.705, 0.118, 4.593, "324249")
    t.rect("Metal", np.linspace(-5.13, 5.13, 19), -3.962, 4.561, 0.037, 0.08, 4.614, "70766c")
    t.rect("Metal", 0, -3.964, [2.643, 4.334, 6.631], 10.576, 0.079, 0.054, "888e86")
    # Slab, fascia, rails and side returns of the terrace above the portico.
    t.rect("Stone", 0.0, -2.041, 7.156, 12.069, 4.718, 0.779, "d7d0ba")
    cornice(t, 0.0, -4.381, 7.326, 12.034, deep=1.16)
    rail(t, 0.0, -4.191, 7.558, 11.72, h=0.928)
    for k in (-1, 1):
        edge = t.move(k * 5.69, -2.09, 0.0, 90.0)
        rail(edge, 0.0, 0.0, 7.558, 4.154, h=0.928)
        t.rect("Glass", k * 5.531, -2.053, 4.764, 0.074, 3.807, 4.003, "35484b")
        t.rect("Metal", k * 5.579, np.linspace(-3.715, -0.489, 6), 4.763, 0.081, 0.055, 4.118, "85827b")
        for u in (1.76, 2.31):
            edge.turning(
                "Stone",
                u,
                0.0,
                2.373,
                [(0.0, 0.271), (0.17, 0.28), (0.35, 0.193), (4.171, 0.186), (4.389, 0.313)],
                MARBLE,
                14,
            )
    # The recess is real space with a soffit and side walls.
    t.rect("Wall", 0.0, 3.89, 11.657, 12.377, 0.283, 8.168, "cac1ad")
    t.rect("Stone", 0.0, 1.727, 15.0, 11.618, 4.475, 0.527, HONEY)
    t.rect("Stone", 0.0, 1.729, 7.454, 11.82, 4.301, 0.268, HONEY)
    t.rect("Stone", [-5.911, 5.911], 1.919, 11.122, 0.397, 3.971, 7.884, HONEY)
    for i in (-1, 0, 1):
        archlight(t, i * 3.235, 3.718, 7.693, 13.523, 1.943, bars=2, stone="c7c1b6")
        gable(t, i * 3.235, 3.568, 13.718, 2.413, 0.59)
        t.turning(
            "Lamp",
            i * 3.23,
            1.6,
            13.782,
            [(0, 0.088), (0.145, 0.136), (0.342, 0.071), (0.438, 0.038)],
            "f0dca9",
            9,
        )
        t.stroke("Iron", (i * 3.23, 1.6, 14.168), (i * 3.23, 1.6, 14.82), 0.025)
    corinthian(t, p, 0.382, 7.56, 14.913, 0.39)
    t.rect("Stone", 0.0, 0.027, 15.629, 11.684, 0.968, 1.213, HONEY)
    cornice(t, 0.0, -0.401, 15.976, 11.811, deep=1.22)
    # Below the lowest projected moulding. Occlusion changes with street height.
    t.rect("Stone", 0.0, -0.601, 15.307, 11.634, 0.332, 0.577, HONEY)
    t.letters("STADTTHEATER ZÜRICH", 0.0, -0.79, 15.235, 0.293, tracking=1.276, color="564932", weight=0.054)
    t.letters("MDCCCXCI", 0.0, -0.788, 15.488, 0.104, tracking=1.008, color="534a36", weight=0.058)
    t.flag(-5.047, -0.067, 12.934, reach=2.064, rise=1.256, height=1.129)
    t.flag(5.047, -0.067, 12.934, reach=2.064, rise=1.256, height=1.129, color="1c3774", cross=False)
    rail(t, 0.0, -0.028, 16.24, 11.813, h=1.06, step=0.242)


def _candelabrum(t):
    t.rect("Stone", 0, 0, 0.145, 0.787, 0.787, 0.29, HONEY)
    t.rect("Stone", 0, 0, 0.628, 0.574, 0.574, 0.814, MARBLE)
    t.rect("Stone", 0, 0, 1.052, 0.733, 0.733, 0.139, HONEY)
    t.turning(
        "Metal",
        0.0,
        0.0,
        1.097,
        [
            (0.0, 0.216),
            (0.119, 0.235),
            (0.27, 0.166),
            (0.512, 0.139),
            (0.588, 0.183),
            (0.717, 0.112),
            (1.73, 0.08),
            (1.765, 0.132),
            (1.826, 0.101),
            (2.263, 0.093),
            (2.481, 0.054),
        ],
        "39423c",
        14,
    )
    for side in range(4):
        rot = t.move(0, 0, 0, side * 90.0)
        a = np.linspace(-np.pi / 2, 0.681, 11)
        x = 0.468 * np.cos(a)
        z = 3.286 + 0.419 * np.sin(a)
        rot.curve("Metal", v3(x, 0, z), 0.036, "414742", 6)
        rot.stroke("Iron", (0.364, 0.0, 3.414), (0.364, 0.0, 3.612), 0.059)
        rot.turning(
            "Lamp",
            0.364,
            0.0,
            3.558,
            [(0.0, 0.071), (0.118, 0.113), (0.191, 0.069), (0.269, 0.016)],
            "e2e2cd",
            8,
        )
    t.turning(
        "Lamp", 0.0, 0.0, 3.532, [(0.071, 0.067), (0.201, 0.154), (0.337, 0.121), (0.475, 0.01)], "f1ecda", 9
    )


def _stairs(t):
    # The plaza is lower than the flanking stone terraces. Leave the middle
    # approach at the level of the three ground entrances.
    t.rect("Paving", 0.0, -6.327, -0.09, 12.504, 9.862, 0.472, "a5a49d")
    for k in (-1.0, 1.0):
        t.rect("Paving", k * 15.213, -0.56, 1.39, 18.342, 10.494, 0.892, "bdb8aa")
        t.rect("Stone", k * 6.186, -4.883, 1.038, 0.322, 7.608, 1.793, "aca99e")
        t.rect("Stone", k * 6.192, -4.921, 1.977, 0.384, 7.788, 0.116, "cdccbd")
        for i in range(12):
            z = 0.277 + i * 0.142
            bottom = -0.34 if i == 0 else z - 0.242
            r = 5.251 + i * 0.307
            offset = 0.034 + i * 0.295
            a = np.linspace(math.asin(offset / r), np.pi / 2, 26)
            x = 6.329 + r * np.cos(a)
            y = -14.661 + r * np.sin(a)
            p = 6.329 + (r + 0.343) * np.cos(a)
            q = -14.661 + (r + 0.343) * np.sin(a)
            t.panel(
                "Paving",
                (k * x[:-1], y[:-1], z),
                (k * x[1:], y[1:], z),
                (k * p[1:], q[1:], z),
                (k * p[:-1], q[:-1], z),
                "b4b1a7",
            )
            t.panel(
                "Stone",
                (k * x[:-1], y[:-1], bottom),
                (k * x[1:], y[1:], bottom),
                (k * x[1:], y[1:], z),
                (k * x[:-1], y[:-1], z),
                "928f86",
            )
            u0 = min(x[0], p[0]) - 0.041
            t.rect(
                "Paving",
                k * (24.43 + u0) * 0.5,
                y[0] + 0.187,
                (z + bottom) * 0.5,
                24.43 - u0,
                0.383,
                z - bottom,
                "b5b3a7",
            )
            t.rect(
                "Stone", k * (24.43 + u0) * 0.5, y[0] - 0.008, z - 0.011, 24.43 - u0, 0.045, 0.032, "d3d1c3"
            )
        # Top landing inset behind the curved risers.
        u = np.linspace(6.32, 14.982, 28)
        v = -14.665 + np.sqrt(np.maximum(0.0, 8.835**2 - (u - 6.329) ** 2))
        v = np.maximum(v, -11.239)
        t.panel(
            "Paving",
            (k * u[:-1], v[:-1], 1.834),
            (k * u[1:], v[1:], 1.834),
            (k * u[1:], -5.724, 1.834),
            (k * u[:-1], -5.724, 1.834),
            "bdb8aa",
        )
        t.rect("Paving", k * 19.679, -8.448, 1.545, 9.626, 5.537, 0.574, "bdb9af")
        t.rect("Paving", k * 20.868, 7.626, 1.571, 6.371, 17.531, 0.574, "c5c0b0")
        t.rect("Stone", k * 24.081, 0.924, 0.857, 0.301, 24.856, 2.101, "ada99c")
        t.rect("Stone", k * 24.081, 0.927, 2.016, 0.452, 24.871, 0.125, "c6c3bd")
        t.rect("Stone", k * 24.075, -11.502, 0.95, 0.522, 0.632, 2.343, "aba79d")
        t.rect("Stone", k * 24.075, -11.502, 2.103, 0.603, 0.702, 0.136, "d7d2bf")
        for x, y in ((16.29, -10.843), (8.176, -5.25), (22.62, -10.824)):
            _candelabrum(t.move(k * x, y, 1.849))
        for x in (6.239, 11.75, 20.116):
            if x < 14:
                ang = 0.94 if x > 10 else 1.57

                def edge(r):
                    return (k * (6.329 + r * math.cos(ang)), -14.661 + r * math.sin(ang))

                a, b = edge(5.329), edge(8.691)
            else:
                a, b = (k * x, -14.396), (k * x, -11.298)
            for p, h in ((a, 0.267), (b, 1.824)):
                t.stroke("Metal", (*p, h - 0.12), (*p, h + 1.0), 0.033, "69706a", 7)
            t.stroke("Metal", (*a, 1.267), (*b, 2.824), 0.039, "737971", 8, cap=True)


def _wings(t):
    for k in (-1, 1):
        x = k * 13.35
        t.rect("Wall", k * 10.193, 2.522, 8.991, 1.132, 4.159, 15.064, MARBLE)
        t.rect("Wall", k * 13.818, 5.169, 11.838, 7.165, 0.921, 9.585, MARBLE)
        _bedding(t, k * 13.916, 7.21, 4.592, 0.559, 7.293)
        for z in (7.33, 15.953):
            cornice(t, k * 14.02, 4.506, z, 7.174, deep=1.11)
        archlight(t, x, 4.417, 3.292, 5.979, 1.41, stone=HONEY)
        archlight(t, x, 4.366, 8.419, 12.23, 1.69)
        t.rail(x, 4.182, 8.236, 1.956, h=0.51, color=SOOT)
        t.rect("Stone", x, 4.306, 13.562, 2.418, 0.308, 1.137, HONEY)
        t.rect("Trim", x, 4.109, 13.566, 2.231, 0.131, 0.931, MARBLE)
        t.letters("DEN MUSEN" if k < 0 else "DER KUNST", x, 4.031, 13.717, 0.162, color="7c7868")
        t.letters("EIN HEIM" if k < 0 else "EINE STÄTTE", x, 4.031, 13.438, 0.162, color="7c7868")
        gable(t, x, 4.341, 14.212, 2.977, 0.577)
        for edge in (11.168, 16.385):
            t.pilaster(k * edge, 4.377, 7.54, 15.525, 0.713)
        rail(t, k * 13.989, 4.635, 16.324, 6.643, h=1.088)
        # Upper side wings. Repeat positions follow the plan, not the camera.
        wing = t.move(k * 17.58, 0, 0, 90 * k)
        for a, b, y, z in [
            (4.58, 11.05, -0.019, 16.51),
            (11.05, 30.681, 0.783, 13.216),
            (30.681, 62.28, -0.062, 16.517),
        ]:
            x = k * (a + b) * 0.5
            w = b - a
            _bedding(wing, x, w, y - 0.124, 0.448, 7.28)
            wing.rect("Wall", x, y + 0.04, (z + 7.23) / 2, w, 0.369, z - 7.23, MARBLE)
            cornice(wing, x, y - 0.212, 7.399, w, deep=0.718, teeth=False)
            cornice(wing, x, y - 0.204, z - 0.225, w, deep=1.09)
            rail(wing, x, y - 0.032, z + 0.035, w, h=0.75, step=0.371)
        for pos in (7.694, 20.921, 33.122, 53.931):
            y = 0.393 if pos == 20.921 else -0.396
            wing.rect("Stone", pos * k, y + 0.184, 9.14, 4.678, 0.357, 7.545, "d3cfc3")
            archlight(wing, k * pos, y, 2.587, 5.891, 1.812, stone=HONEY)
            archlight(wing, k * pos, y, 8.388, 11.624, 1.816)
            if pos != 20.921:
                gable(wing, k * pos, y - 0.064, 11.961, 2.584, 0.603)
                wing.rect("Trim", k * pos, y + 0.068, 14.14, 2.8, 0.319, 0.683, "c9c2ac")
            for s in (-1, 1):
                wing.pilaster(k * pos + s * 1.823, y, 7.66, 12.711 if pos == 20.921 else 15.583, 0.406)
        for pos in (12.584, 14.98, 17.321, 24.33, 26.41, 28.938):
            archlight(wing, k * pos, 0.512, 8.624, 11.681, 1.433, bars=2)
            fitted(wing, k * pos, 0.57, 4.636, 1.181, 2.118, mullions=1, trim="c2c0af")
        for p in [*np.linspace(36.78, 50.151, 6), 58.674]:
            fitted(
                wing, k * p, -0.172, 9.917, 1.485, 2.526, bar=0.065, mullions=2, stone="d3cfc4", trim="a39e8f"
            )
            gable(wing, k * p, -0.217, 11.587, 1.983, 0.531)
            fitted(wing, k * p, -0.18, 4.582, 1.231, 2.409, mullions=1, trim="a39e8f")
            wing.rect("Glass", k * p, -0.195, 13.794, 0.994, 0.129, 1.029, "334441")
            wing.rect("Stone", k * p, -0.251, 13.171, 1.186, 0.163, 0.196, "c9c6bc")
        if k < 0:
            continue
        for x in np.arange(-15.0, 15.1, 3.74):
            rear = t.move(0, 62.97, 0, 180)
            fitted(rear, x, -0.042, 10.11, 1.612, 2.544, stone=HONEY, mullions=2)
            fitted(rear, x, -0.042, 5.19, 1.182, 2.263, mullions=1)
        for x in (-15, 15):
            drain = t.move(x, 62.718, 0.0)
            drain.stroke("Metal", (0, 0, 1.0), (0, 0, 16.519), 0.057, OXIDE, 7)


def _allegories(t):
    path = Path(__file__).resolve().parents[2] / "examples/zurich/allegory.npz"
    with np.load(path, allow_pickle=False) as data:
        vertices, faces, normals = data["v"], data["f"], data["n"]
    for side in (-1, 1):
        x = side * 8.189
        t.rect("Stone", x, 1.326, 17.687, 3.322, 2.703, 0.631, HONEY)
        t.rect("Stone", x, 1.326, 17.998, 3.441, 2.811, 0.167, MARBLE)
        f = t.move(x, 1.311, 18.053, -11 * side)
        transform = np.diag([-side, 1.0, 1.0]) @ f.axes
        tri = faces[:, ::-1] if side == 1 else faces
        t.b.add("Stone", f.o + vertices @ transform, tri, "dfdbce", normal=normals @ transform)
        for j in (-1, 1):
            fig = f.move(j * 0.931, -0.257, 0.114, j * 14)
            fig.turning(
                "Stone",
                0.0,
                0.0,
                0.0,
                [
                    (0.0, 0.597),
                    (0.181, 0.482),
                    (0.58, 0.379),
                    (0.914, 0.153),
                    (1.061, 0.338),
                    (1.24, 0.127),
                    (1.32, 0.188),
                    (1.48, 0.024),
                ],
                "d6d1be",
                13,
            )
        for x in (5.968, 14.33, 16.806):
            t.turning(
                "Stone",
                side * x,
                4.998,
                16.623,
                [
                    (0.0, 0.441),
                    (0.118, 0.382),
                    (0.39, 0.312),
                    (0.751, 0.439),
                    (1.161, 0.192),
                    (1.541, 0.348),
                    (1.76, 0.034),
                ],
                "cfcab9",
                13,
            )
    return sha256(path.read_bytes()).hexdigest()


class Theatre:
    def draw(self, b, base, proof):
        if b.key != "z46f2956800000250" or b.egid != 302040287 or b.category != "BB00":
            return False
        t = Frame(base, CENTRE, FRONT)
        # Refuse to silently put details on a revised or displaced municipal
        # solid. The terraces and winged finials are not survey observations.
        plan = t.local(b.bottom[0][0])
        extent = np.ptp(plan[:, :2], 0)
        compatible = any(
            abs(np.ptp(t.local(p[0])[:, 0]) - 19.003) < 0.02 and np.max(np.abs(t.local(p[0])[:, 1])) < 0.02
            for p in b.walls
        )
        if not compatible or not np.allclose(extent, [35.826, 67.843], atol=0.02):
            raise ValueError("Historic opera envelope changed. Review the registered elevation.")
        _shell(t, b)
        _stairs(t)
        _entrance(t)
        _wings(t)
        proof["opera"] = dict(
            reference="Canton Zürich, inventory 3703, Sechseläutenplatz",
            local_origin_m=list(CENTRE),
            axis=list(FRONT),
            plan_span_m=extent.round(4).tolist(),
            roof_sections=len(b.roofs),
            portals=3,
            frontal_bays=7,
            sculpt_sha256=_allegories(t),
            ornament="interpreted",
        )
        return True
