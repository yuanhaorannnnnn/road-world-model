"""Summer roll containers, permanent litter bins and bag dispensers.

Only the type, location, season and nominal capacity are source attributes.
Proportions, surface finish, hardware and orientation are interpretations.
"""

from __future__ import annotations

import numpy as np

from .joinery import v3


WHEELS = np.array([[x, y] for x in (-0.46, 0.46) for y in (-0.293, 0.293)])
STEEL = "a2aba9"
LIP = "bfc5bf"
ZINC = "959f9e"


def _chamfers(w, d, r, z):
    return np.array(
        [
            [-w + r, -d, z],
            [w - r, -d, z],
            [w, -d + r, z],
            [w, d - r, z],
            [w - r, d, z],
            [-w + r, d, z],
            [-w, d - r, z],
            [-w, -d + r, z],
            [-w + r, -d, z],
        ]
    )


def roll_container(t, levels=None):
    """Nominal 1.25 by 0.86 m galvanized hopper. Four individual casters."""
    h = np.zeros(4) if levels is None else np.asarray(levels, dtype=float)
    if h.shape != (4,) or not np.isfinite(h).all():
        raise ValueError("Expected four caster supports")
    # At bumps, keep the wheel forks below a common, level bottom.
    body = t.move(0.0, 0.0, np.max(h))
    x, y = WHEELS.T
    z = h + 0.095
    t.stroke("Rubber", (x, y - 0.027, z), (x, y + 0.027, z), 0.095, "242927", 16, cap=True)
    t.stroke("Metal", (x, y - 0.032, z), (x, y + 0.032, z), 0.061, STEEL, 12, cap=True)
    t.stroke("Bright", (x, y - 0.048, z), (x, y + 0.048, z), 0.017, LIP, 6, cap=True)
    for sign in (-1, 1):
        t.rect("Iron", x, y + 0.038 * sign, z + 0.049, 0.055, 0.009, 0.119, "657270")
    t.rect("Metal", x, y, z + 0.114, 0.083, 0.105, 0.019, ZINC)
    t.stroke("Metal", (x, y, z + 0.121), (x, y, np.max(h) + 0.252), 0.031, ZINC, 8, cap=False)
    body.rect("Iron", x, y, 0.244, 0.201, 0.166, 0.022, "767e7a")
    body.rect("Metal", 0, 0, 0.265, 0.993, 0.638, 0.029, "899591")
    rings = [
        (0.497, 0.322, 0.036, 0.262),
        (0.526, 0.348, 0.043, 0.292),
        (0.544, 0.363, 0.041, 0.453),
        (0.573, 0.403, 0.045, 1.078),
        (0.598, 0.426, 0.062, 1.102),
        (0.6, 0.428, 0.06, 1.123),
    ]
    a = _chamfers(*rings[0])
    for b, c in zip(rings[1:], ("75807e", "899490", STEEL, ZINC, LIP)):
        q = _chamfers(*b)
        body.panel("Metal", a[:-1].T, a[1:].T, q[1:].T, q[:-1].T, c)
        a = q
    # Drawn ribs follow the taper instead of projecting through a box.
    for sign in (-1, 1):
        at = np.array([-0.382, -0.232, 0.232, 0.382])
        body.stroke(
            "Metal", (at * 0.94, sign * 0.364, 0.469), (at, sign * 0.395, 0.961), 0.017, LIP, 8, cap=True
        )
        body.rect("Iron", 0.0, sign * 0.401, 0.787, 0.237, 0.016, 0.122, "344740")
        body.rect("Trim", 0.0, sign * 0.411, 0.787, 0.195, 0.006, 0.066, "d6d6c7")
        body.stroke(
            "Bright", (sign * 0.611, -0.286, 1.029), (sign * 0.611, 0.286, 1.029), 0.014, LIP, 8, cap=True
        )
        body.stroke(
            "Metal",
            (sign * 0.552, [-0.244, 0.244], 1.029),
            (sign * 0.612, [-0.244, 0.244], 1.029),
            0.018,
            ZINC,
            7,
        )
        body.stroke(
            "Metal", (sign * 0.536, 0.052, 0.664), (sign * 0.624, 0.052, 0.664), 0.037, ZINC, 9, cap=True
        )
    body.rect("Rubber", 0.0, 0.0, 1.13, 1.174, 0.826, 0.021, "343d3a")
    # Stiffened, rolled lid, hinge and pull.
    v = np.linspace(-0.42, 0.42, 10)
    z = 1.151 + 0.064 * (1.0 - (v / 0.42) ** 2)
    body.panel(
        "Metal",
        (-0.599, v[:-1], z[:-1]),
        (0.599, v[:-1], z[:-1]),
        (0.599, v[1:], z[1:]),
        (-0.599, v[1:], z[1:]),
        "abb4b0",
    )
    for sign in (-1, 1):
        body.panel(
            "Metal",
            (sign * 0.599, v[:-1], 1.129),
            (sign * 0.599, v[1:], 1.129),
            (sign * 0.599, v[1:], z[1:]),
            (sign * 0.599, v[:-1], z[:-1]),
            ZINC,
        )
        body.rect("Metal", 0.0, sign * 0.422, 1.144, 1.196, 0.015, 0.02, LIP)
        body.curve("Bright", v3(sign * 0.338, v, z), 0.005, LIP, 6)
    body.stroke("Iron", (-0.574, 0.403, 1.137), (0.574, 0.403, 1.137), 0.02, "646b66", 9)
    body.curve(
        "Bright",
        v3([-0.124, -0.124, 0.124, 0.124], [-0.291, -0.291, -0.291, -0.291], [1.169, 1.208, 1.208, 1.169]),
        0.011,
        "c3c5bb",
        8,
    )


def bag_dispenser(t, kind):
    t.turning("Metal", 0.0, 0.0, -0.14, [(0.0, 0.053), (1.424, 0.042), (1.449, 0.001)], "616b63", n=9)
    t.rect("Iron", 0.0, -0.083, 1.006, 0.291, 0.148, 0.363, "385541")
    t.rect("Trim", 0.0, -0.09, 1.195, 0.322, 0.174, 0.036, "667e66")
    t.rect("Iron", 0.0, -0.154, 0.922, 0.213, 0.022, 0.056, "172825")
    t.rect("Trim", 0.0, -0.162, 1.078, 0.207, 0.008, 0.085, "e1dfd3")
    if kind != "Dispenser":
        t.rect("Metal", 0.0, -0.167, 0.494, 0.382, 0.276, 0.51, "3e5b48")
        t.rect("Trim", 0.0, -0.182, 0.759, 0.392, 0.312, 0.042, "487759")
        t.rect("Iron", 0.0, -0.312, 0.638, 0.269, 0.018, 0.141, "16241d")


def underground(t, attr):
    t.rect("Iron", 0.0, 0.0, -0.041, 1.057, 0.983, 0.097, "787f78")
    t.rect("Metal", 0.0, 0.0, 0.008, 1.002, 0.939, 0.014, "99a19e")
    t.turning(
        "Metal",
        0.0,
        0.0,
        0.008,
        [
            (0.0, 0.317),
            (0.041, 0.313),
            (0.071, 0.249),
            (0.958, 0.249),
            (1.019, 0.234),
            (1.056, 0.166),
            (1.071, 0.008),
        ],
        STEEL,
        n=20,
    )
    t.rect("Iron", 0.0, -0.226, 0.787, 0.293, 0.112, 0.327, "242c29")
    t.rect("Metal", 0.0, -0.292, 0.628, 0.321, 0.132, 0.029, "9fa7a4")
    t.rect("Metal", 0.0, -0.247, 0.959, 0.319, 0.16, 0.053, "a8b1aa")
    t.rect(
        "Trim",
        0.0,
        -0.251,
        0.49,
        0.188,
        0.012,
        0.076,
        "3e5353" if attr.get("auspraegung_1_txt") == "Clean_City" else "67695c",
    )
    t.turning("Bright", 0.0, 0.0, 0.106, [(0.0, 0.253), (0.037, 0.253)], "aab5b5", n=20)


def shark(t, attr):
    small = attr.get("dimension_txt") == "L70"
    scale = 0.843 if small else 1.0
    profile = [
        (0, 0.143),
        (0.137, 0.158),
        (0.173, 0.192),
        (0.912, 0.253),
        (1.015, 0.232),
        (1.073, 0.107),
        (1.087, 0.002),
    ]
    t.turning("Metal", 0, 0, -0.025, [(z, r * scale) for z, r in profile], "9a9fa1", n=18)
    t.rect("Iron", 0, -0.21 * scale, 0.807, 0.267 * scale, 0.077, 0.145, "202320")
    t.rect("Bright", 0, -0.241 * scale, 0.889, 0.298 * scale, 0.086, 0.032, LIP)
    t.rect("Trim", 0, -0.222 * scale, 0.549, 0.166 * scale, 0.022, 0.094, "395865")
    t.turning("Bright", 0, 0, 0.134, [(0, 0.195 * scale), (0.019, 0.195 * scale)], "aab2ad", n=18)
    variant = attr.get("auspraegung_1_txt")
    if variant == "Ascher":
        t.turning("Iron", 0, -0.064, 1.015, [(0, 0.078), (0.051, 0.063), (0.054, 0.007)], "545952", n=11)
    elif variant in ("Sackrollenhalter", "Dispenser_Dog"):
        t.rect("Iron", 0.194 * scale, -0.013, 0.563, 0.138, 0.217, 0.316, "586360")
        t.rect("Metal", 0.269 * scale, -0.011, 0.567, 0.013, 0.186, 0.268, "98a69d")
        t.rect("Iron", 0.279 * scale, -0.011, 0.486, 0.012, 0.147, 0.046, "222927")


def receptacle(t, attr, offsets=None):
    kind = attr.get("gefaesstyp_txt")
    if kind == "Container":
        roll_container(t, offsets)
    elif kind == "Abfallhai":
        shark(t, attr)
    elif kind in ("Dispenser", "Bravo", "Robidog"):
        bag_dispenser(t, kind)
    elif kind == "Unterflur":
        underground(t, attr)
    else:
        r = 0.164 if attr.get("dimension_txt") == "L35" else 0.223
        t.turning(
            "Iron",
            0,
            0,
            -0.034,
            [(0.0, r), (0.697, r * 1.034), (0.777, r * 0.914), (0.801, 0.008)],
            "535452",
            n=14,
        )
        t.turning(
            "Bright",
            0,
            0,
            0,
            [(0.053, r), (0.59, r * 1.061), (0.652, r * 1.118), (0.668, r)],
            "969b97",
            n=14,
        )
        t.rect("Metal", 0, 0.136, 0.851, 0.108, 0.073, 0.177, "636c67")
        t.rect("Metal", 0, 0, 0.932, r * 2.186, r * 1.804, 0.033, "747b78")
