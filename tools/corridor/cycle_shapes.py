"""Metric bicycle designs for parked street scenery, dimensions in metres.

Hub placement, paint, equipment and parking occupancy are design choices. The
city inventory describes where parking is provided, not individual bicycles.
"""

from math import cos, sin, pi

import numpy as np


KINDS = ("step", "touring", "electric", "road")
FRONT = 0.528
AXLE = 0.348
TYRE = "242829"
RIM = "c9c9c2"
BLACK = "292e30"
PAINT = "enamel"
GEAR = "696d6b"
BB = (-0.098, 0, 0.284)


def circle(x, y, z, radius, samples, shift=0):
    return [
        (x + radius * cos(t), y, z + radius * sin(t))
        for t in np.arange(samples) * (2 * pi / samples) + shift
    ]


def shell(g, material, tint, rings, *, smooth=True):
    """Join equal loops along the long axis of a seat, pedal or case."""
    n = len(rings[0])
    verts = np.asarray(rings).reshape(-1, 3)
    faces = []
    for j in range(1, len(rings)):
        for i in range(n):
            a = (j - 1) * n + i
            b = (j - 1) * n + (i + 1) % n
            faces.extend([(a, b, b + n), (a, b + n, a + n)])
    for i in range(1, n - 1):
        stop = len(verts) - n
        faces.extend([(0, i + 1, i), (stop, stop + i, stop + i + 1)])
    g.surface(material, tint, verts, faces, smooth)


def case(g, material, tint, centre, size):
    x, y, z = centre
    a, b, c = np.asarray(size) / 2
    rings = [
        [(x + u * a, y + v * b, z + w * c) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for w in (-1, 1)
    ]
    shell(g, material, tint, rings, smooth=False)


def wheel(g, x, kind):
    road = kind == "road"
    rubber = 0.014 if road else 0.022 if kind == "electric" else 0.019
    loop = g.rod
    loop("Rubber", TYRE, circle(x, 0, AXLE, AXLE - rubber, 48), rubber, 10, closed=True)
    radius = AXLE - 2 * rubber - 0.006
    hoop = BLACK if road else RIM
    loop("Bright", hoop, circle(x, 0, AXLE, radius, 40), 0.011, 6, closed=True)
    for sign in (-1, 1):
        band = "b79667" if kind in ("touring", "road") else "d0cec5"
        loop(
            "Trim",
            band,
            circle(x, sign * rubber * 0.90, AXLE, AXLE - 1.39 * rubber, 40),
            0.0027,
            4,
            closed=True,
        )
    hub = 0.037 if x < 0 and kind == "electric" else 0.021
    loop("Metal", GEAR, [(x, -0.055, AXLE), (x, 0.055, AXLE)], hub, 10)
    loop("Bright", RIM, [(x, -0.072, AXLE), (x, 0.072, AXLE)], 0.011)
    for i, p in enumerate(circle(x, 0, AXLE, radius - 0.003, 24)):
        side = (-1) ** i
        theta = i * pi / 12 + (-1) ** (i // 2) * pi / 2
        root = (x + hub * 0.86 * cos(theta), 0.037 * side, AXLE + hub * 0.86 * sin(theta))
        loop("Bright", GEAR if road else "afb1ae", [p, root], 0.0017, 3)
    if not road:
        theta = pi * 0.24 if x > 0 else pi * 0.79
        for t in (theta, theta + pi):
            a = (x + 0.193 * cos(t), 0.0, AXLE + 0.193 * sin(t))
            b = (x + 0.274 * cos(t), 0.0, AXLE + 0.274 * sin(t))
            loop("Lamp", "eea124", [a, b], 0.009, 5)
    if kind in ("electric", "road"):
        loop("Bright", RIM, circle(x, 0.043, AXLE, 0.072, 20), 0.006, 5, closed=True)
        for q in circle(x, 0.043, AXLE, 0.072, 6):
            loop("Metal", GEAR, [(x, 0.043, AXLE), q], 0.0045, 4)
        case(
            g,
            "Iron",
            BLACK,
            (x + (-0.028 if x > 0 else 0.043), 0.045, AXLE + 0.062),
            (0.057, 0.036, 0.034),
        )


def mudguard(g, x, kind):
    tail = x < 0
    angles = np.linspace(0.18, pi * 1.04, 22) if tail else np.linspace(1.06, pi - 0.18, 16)
    verts = []
    faces = []
    tint = "989e9d" if kind == "step" else BLACK
    for j, t in enumerate(angles):
        for v in (-1, -0.56, 0, 0.56, 1):
            r = AXLE + 0.019 - 0.009 * v**4
            verts.append([x + r * cos(t), 0.025 * v, AXLE + r * sin(t)])
        if not j:
            continue
        for k in range(4):
            a = (j - 1) * 5 + k
            faces.extend([(a, a + 1, a + 5), (a + 1, a + 6, a + 5)])
    g.surface("Metal", tint, verts, faces)
    for side in (-1, 1):
        for t in (pi - 0.15, 2.25) if tail else (pi - 0.35,):
            q = (x + 0.36 * cos(t), 0.024 * side, AXLE + 0.36 * sin(t))
            g.rod("Bright", RIM, [(x, 0.055 * side, AXLE), q], 0.003, 4)
    if tail:
        case(g, "Iron", BLACK, (-0.895, 0, 0.437), (0.021, 0.059, 0.054))
        case(g, "Lamp", "c93725", (-0.908, 0, 0.438), (0.013, 0.048, 0.036))


def frame(g, kind):
    road = kind == "road"
    tube = g.rod
    top = (-0.231, 0, 0.817 if road else 0.798)
    tube("Metal", PAINT, [BB, top], 0.0185, 10)
    neck = (0.312, 0, 0.843)
    base = (0.35, 0, 0.706)
    tube("Metal", PAINT, [base, neck], 0.022, 10)
    if kind == "step":
        tube(
            "Metal",
            PAINT,
            [
                base,
                (0.153, 0, 0.507),
                (0.081, 0, 0.45),
                (0.03, 0, 0.424),
                (-0.029, 0, 0.411),
                (-0.133, 0, 0.412),
            ],
            0.021,
            10,
        )
        tube(
            "Metal",
            PAINT,
            [(0.336, 0, 0.779), (0.118, 0, 0.563), (0.023, 0, 0.514), (-0.154, 0, 0.509)],
            0.0135,
        )
        tube("Metal", PAINT, [(0.084, 0, 0.451), BB], 0.017)
    else:
        tube(
            "Metal", PAINT, [(-0.225, 0, 0.782 if road else 0.747), (0.32, 0, 0.808)], (0.019, 0.022), 10
        )
        tube("Metal", PAINT, [BB, base], 0.023 if not road else 0.028, 10)
    if kind == "electric":
        tube("Iron", BLACK, [(-0.006, 0, 0.356), (0.263, 0, 0.611)], (0.048, 0.042), 10)
        tube("Trim", "6f7474", [(0.009, -0.042, 0.371), (0.232, -0.038, 0.587)], 0.006, 4)
        tube("Iron", "454644", [(-0.098, -0.059, 0.283), (-0.098, 0.059, 0.283)], 0.075, 12)
    for sign in (-1, 1):
        rear = (-FRONT, 0.057 * sign, AXLE)
        tube("Metal", PAINT, [BB, (-0.267, 0.046 * sign, 0.313), rear], (0.015, 0.012, 0.01))
        tube(
            "Metal", PAINT, [(-0.211, 0, 0.742), (-0.30, 0.042 * sign, 0.62), rear], (0.013, 0.01, 0.009)
        )
        fork = [
            (0.351, 0.015 * sign, 0.705),
            (0.383, 0.047 * sign, 0.668),
            (0.465, 0.054 * sign, 0.414),
            (0.488, 0.055 * sign, 0.37),
            (FRONT, 0.056 * sign, AXLE),
        ]
        tube("Metal", BLACK if road else PAINT, fork, (0.021, 0.019, 0.015, 0.014, 0.012))
        tube("Trim", "ede7d3", [(0.39, 0.047 * sign, 0.648), (0.398, 0.048 * sign, 0.62)], 0.0197)
    for z in [0.726, 0.758]:
        x = 0.35 - (z - 0.706) * 0.277
        tube("Metal", "d6ded8", [(x, 0, z), (x - 0.003, 0, z + 0.011)], 0.0227)
    # A narrow head badge and an inset light.
    if not road:
        a = (0.382, 0, 0.771)
        tube("Iron", BLACK, [(0.331, 0, 0.755), a, (0.42, 0, 0.765)], (0.009, 0.031, 0.029))
        tube("Lamp", "f7f4db", [(0.421, 0, 0.765), (0.428, 0, 0.764)], (0.027, 0.024))
    return top, neck


def transmission(g, kind):
    bx, _, bz = BB
    y = -0.069
    ring = 0.099 if kind == "road" else 0.088
    g.rod("Metal", GEAR, [(bx, -0.089, bz), (bx, 0.087, bz)], 0.023)
    g.rod("Metal", RIM, circle(bx, y, bz, ring, 26), 0.009, 5, closed=True)
    for end in circle(bx, y, bz, ring, 5):
        g.rod("Iron", BLACK, [(bx, y, bz), end], (0.013, 0.007), 5)
    for j in range(4):
        d = -0.048 - 0.006 * j
        g.rod(
            "Metal",
            GEAR if j % 2 else "858989",
            [(-FRONT, d + 0.0018, AXLE), (-FRONT, d - 0.0018, AXLE)],
            0.053 - 0.006 * j,
            16,
        )
    for i in range(16):
        t = i * pi / 8
        a = (bx + 0.083 * cos(t), y - 0.007, bz + 0.083 * sin(t))
        b = (bx + 0.091 * cos(t), y - 0.007, bz + 0.091 * sin(t))
        g.rod("Bright", RIM, [a, b], 0.0028, 4)
    for sign in (-1, 1):
        path = [(-FRONT, y, AXLE + 0.035 * sign), (bx, y, bz + ring * sign)]
        if kind == "road" and sign < 0:
            path = [
                (-FRONT, y, AXLE - 0.035),
                (-0.471, y, 0.281),
                (-0.471, y, 0.248),
                (-0.447, y, 0.225),
                path[-1],
            ]
        g.rod("Iron", "514d43", path, 0.0045, 4)
        t = 0.71 + KINDS.index(kind) * 1.115 + sign * pi / 2
        x, z = bx + 0.164 * cos(t), bz + 0.164 * sin(t)
        g.rod("Metal", GEAR, [(bx, 0.085 * sign, bz), (x, 0.099 * sign, z)], (0.015, 0.011), 6)
        g.rod("Bright", RIM, [(x, 0.099 * sign, z), (x, 0.176 * sign, z)], 0.006, 6)
        case(g, "Rubber", BLACK, (x, 0.149 * sign, z), (0.076, 0.084, 0.019))
        case(g, "Lamp", "e99e36", (x - 0.038, 0.151 * sign, z), (0.006, 0.045, 0.011))
    if kind == "step":
        g.rod("Metal", "a4aaa7", [(-FRONT, y, 0.395), (-0.087, y, 0.382)], 0.018)
    if kind == "road":
        g.rod(
            "Iron",
            BLACK,
            [(-FRONT, -0.081, AXLE), (-0.491, -0.081, 0.281), (-0.451, -0.081, 0.243)],
            0.012,
        )
        for a, d in ((-0.491, 0.281), (-0.451, 0.243)):
            g.rod("Iron", GEAR, [(a, -0.079, d), (a, -0.063, d)], 0.021)
            g.rod("Bright", RIM, [(a, -0.088, d), (a, -0.069, d)], 0.006, 6)


def seat(g, kind, top):
    z = 1.004 if kind == "road" else 0.912 if kind == "step" else 0.957
    joint = (-0.257, 0.0, z - 0.025)
    g.rod("Metal", GEAR, [(-0.257, -0.026, z - 0.032), (-0.257, 0.026, z - 0.032)], 0.013)
    for s in (-1, 1):
        g.rod("Bright", RIM, [(-0.257, 0.025 * s, z - 0.032), (-0.257, 0.031 * s, z - 0.032)], 0.006, 6)
    g.rod("Bright", GEAR if kind == "road" else RIM, [top, joint], 0.014, 9)
    g.rod("Iron", BLACK, [top, (top[0] - 0.003, 0.0, top[2] + 0.016)], 0.022)
    for sign in (-1, 1):
        g.rod(
            "Metal",
            GEAR,
            [
                (-0.344, sign * 0.033, z + 0.009),
                (-0.262, sign * 0.018, z - 0.039),
                (-0.177, sign * 0.012, z - 0.004),
            ],
            0.004,
            5,
        )
    width = 0.955 if kind == "road" else 1.15
    design = [
        (-0.389, 0.034, 0.026, 0.016),
        (-0.36, 0.072, 0.02, 0.023),
        (-0.317, 0.078, 0.012, 0.028),
        (-0.257, 0.044, 0.001, 0.022),
        (-0.2, 0.021, 0, 0.014),
        (-0.144, 0.019, 0.005, 0.016),
        (-0.13, 0.007, 0.004, 0.008),
    ]
    rings = [
        [(x, width * w * cos(t), z + h + d * sin(t)) for t in np.arange(10) * pi / 5]
        for x, w, h, d in design
    ]
    shell(g, "Rubber", "82492f" if kind == "step" else BLACK, rings)


def cockpit(g, kind, neck):
    road = kind == "road"
    z = 0.933 if road else 1.075 if kind == "step" else 1.014
    x = 0.402 if road else 0.358
    metal = BLACK if road else RIM
    g.rod("Bright", metal, [neck, (0.29, 0, z - 0.034), (x, 0, z)], 0.015)
    g.rod("Metal", BLACK, [(x, -0.028, z), (x, 0.028, z)], 0.02)
    for side in (-1, 1):
        if road:
            path = [
                (x, 0, z),
                (x, 0.187 * side, z),
                (0.425, 0.204 * side, z),
                (0.488, 0.207 * side, z - 0.025),
                (0.509, 0.208 * side, z - 0.054),
                (0.508, 0.211 * side, z - 0.099),
                (0.478, 0.214 * side, z - 0.127),
                (0.359, 0.216 * side, z - 0.147),
            ]
            g.rod("Rubber", BLACK, path, 0.016)
            g.rod(
                "Iron",
                GEAR,
                [
                    (0.488, 0.207 * side, z - 0.025),
                    (0.516, 0.207 * side, z + 0.005),
                    (0.526, 0.207 * side, z - 0.038),
                    (0.51, 0.209 * side, z - 0.096),
                ],
                (0.016, 0.016, 0.008, 0.005),
            )
            lever = path[3]
        else:
            rise = 0.065 if kind == "step" else 0.033
            shift = 0.16 if kind == "step" else 0.05
            lever = (x - shift * 0.41, 0.189 * side, z + rise * 0.89)
            grip = (x - shift, 0.293 * side, z + rise)
            g.rod(
                "Metal",
                metal,
                [(x, 0, z), (x, 0.076 * side, z), (x - 0.01, 0.116 * side, z + rise * 0.68), lever, grip],
                0.0115,
            )
            g.rod("Rubber", "8b4f32" if kind == "step" else BLACK, [lever, grip], (0.016, 0.019))
            g.rod(
                "Iron",
                GEAR,
                [
                    lever,
                    (lever[0] + 0.036, 0.182 * side, z + rise - 0.056),
                    (grip[0] + 0.06, 0.28 * side, z + rise - 0.067),
                ],
                (0.012, 0.008, 0.004),
                6,
            )
            g.rod(
                "Bright",
                RIM,
                [(lever[0], 0.187 * side, lever[2]), (lever[0] - 0.004, 0.194 * side, lever[2])],
                0.0175,
            )
        path = [
            lever,
            (0.31 if kind == "step" else 0.404, 0.164 * side, z - 0.066),
            (0.36 if kind == "step" else 0.436, 0.109 * side, z - 0.099),
            (0.36 if kind == "step" else 0.408, 0.063 * side, z - 0.158),
            (0.352, 0.039 * side, 0.764),
        ]
        if side > 0:
            path += [(0.385, 0.057, 0.661)]
            if kind in ("electric", "road"):
                path += [(0.486, 0.062, 0.401)]
        elif kind == "step":
            path += [
                (0.126, -0.019, 0.536),
                (0.028, -0.023, 0.477),
                (-0.24, -0.045, 0.421),
                (-0.48, -0.061, 0.345),
            ]
        else:
            path += [(-0.207, -0.024, 0.722 if kind != "road" else 0.767), (-0.29, -0.05, 0.626)]
            if kind in ("road", "electric"):
                path += [(-0.465, -0.065, 0.401)]
        g.rod("Rubber", BLACK, path, 0.0033, 5)
    if not road:
        bell_z = z + 0.061
        g.rod("Iron", BLACK, [(x - 0.008, 0.118, z + 0.028), (x - 0.008, 0.118, bell_z)], 0.007)
        g.rod(
            "Bright",
            RIM,
            [(x - 0.008, 0.118, bell_z + d) for d in [0, 0.01, 0.017, 0.021]],
            (0.022, 0.019, 0.014, 0.006),
        )
    if kind == "electric":
        case(g, "Iron", BLACK, (x - 0.015, -0.071, z + 0.023), (0.072, 0.052, 0.032))
        case(g, "Trim", "565e5f", (x - 0.014, -0.071, z + 0.04), (0.06, 0.04, 0.004))


def carrier(g, kind):
    # Separate luggage rail, carriers and attachments survive close inspection.
    for sign in (-1, 1):
        g.rod(
            "Iron",
            BLACK,
            [
                (-FRONT, 0.064 * sign, AXLE),
                (-0.719, 0.063 * sign, 0.754),
                (-0.37, 0.063 * sign, 0.754),
                (-0.283, 0.046 * sign, 0.724),
                (-0.215, 0.018 * sign, 0.763),
            ],
            0.006,
            6,
        )
        g.rod("Iron", BLACK, [(-FRONT, 0.064 * sign, AXLE), (-0.487, 0.063 * sign, 0.754)], 0.0055, 5)
    for x in np.linspace(-0.719, -0.371, 5):
        g.rod("Iron", BLACK, [(x, -0.063, 0.754), (x, 0.063, 0.754)], 0.0055, 5)
    case(g, "Iron", BLACK, (-0.714, 0, 0.731), (0.019, 0.125, 0.052))
    case(g, "Lamp", "c62b1f", (-0.729, 0, 0.731), (0.013, 0.114, 0.039))
    case(g, "Trim", "d3d7ce", (-0.736, 0, 0.74), (0.004, 0.089, 0.004))
    if kind == "touring":
        base = [
            (-0.682, -0.063),
            (-0.419, -0.063),
            (-0.399, -0.086),
            (-0.399, -0.196),
            (-0.419, -0.217),
            (-0.682, -0.217),
            (-0.701, -0.194),
            (-0.701, -0.088),
        ]
        base = base[::-1]
        rings = []
        for z, scale in ((0.411, 0.69), (0.464, 0.84), (0.707, 1), (0.767, 0.96), (0.786, 0.82)):
            rings.append([(-0.55 + (x + 0.55) * scale, -0.14 + (y + 0.14) * scale, z) for x, y in base])
        shell(g, "Rubber", "aa492f", rings)
        for x in (-0.63, -0.46):
            g.rod(
                "Rubber",
                BLACK,
                [(x, -0.064, 0.752), (x, -0.061, 0.786), (x, -0.206, 0.786), (x, -0.216, 0.685)],
                0.012,
                5,
            )
        case(g, "Rubber", BLACK, (-0.55, -0.216, 0.717), (0.297, 0.019, 0.067))
        case(g, "Trim", "d1c9b2", (-0.681, -0.143, 0.531), (0.023, 0.1, 0.036))
        for x in (-0.626, -0.483):
            case(g, "Rubber", "333c3d", (x, -0.228, 0.697), (0.036, 0.008, 0.083))
            case(g, "Metal", "a6a699", (x, -0.233, 0.693), (0.032, 0.004, 0.023))
            case(g, "Rubber", "202020", (x, -0.236, 0.693), (0.019, 0.002, 0.008))
        for y in (-0.405, -0.697):
            g.rod("Iron", "643525", [(y * 0.732 - 0.145, -0.184, 0.431), (y, -0.203, 0.71)], 0.004, 5)
    if kind != "step":
        return
    for side in (-1, 1):
        g.rod(
            "Bright",
            GEAR,
            [
                (FRONT, 0.064 * side, AXLE),
                (0.615, 0.112 * side, 0.803),
                (0.431, 0.108 * side, 0.803),
                (0.367, 0.022 * side, 0.857),
                (0.301, 0.024 * side, 0.89),
            ],
            0.006,
            5,
        )
    outline = [
        (-0.118, -0.153),
        (0.118, -0.153),
        (0.142, -0.119),
        (0.142, 0.119),
        (0.118, 0.153),
        (-0.118, 0.153),
        (-0.142, 0.119),
        (-0.142, -0.119),
    ]
    for h in np.linspace(0.804, 1.012, 6):
        ring = [(0.581 + x * (0.83 + h - 0.804), y * (0.83 + h - 0.804), h) for x, y in outline]
        g.rod("Iron", BLACK, ring, 0.005 if h > 1 else 0.0025, 5, closed=True)
    for a, b in zip(outline, outline[1:] + outline[:1]):
        count = 5 if np.linalg.norm(np.subtract(b, a)) > 0.16 else 1
        for t in np.arange(count) / count:
            x, y = np.add(a, np.subtract(b, a) * t)
            g.rod(
                "Iron",
                BLACK,
                [(0.581 + x * 0.83, y * 0.83, 0.802), (0.581 + x * 1.038, y * 1.038, 1.012)],
                0.0028,
                4,
            )
    for u in np.arange(-3, 4) * 0.026:
        g.rod("Iron", BLACK, [(0.58 + u, -0.129, 0.803), (0.58 + u, 0.129, 0.803)], 0.0027, 4)


def bicycle(g, kind):
    if kind not in KINDS:
        raise ValueError(kind)
    for x in (-FRONT, FRONT):
        wheel(g, x, kind)
        if kind != "road":
            mudguard(g, x, kind)
        if kind == "touring":
            mid = 0.412 if x > 0 else -0.285
            h = 0.64 if x > 0 else 0.557
            axis = (mid - 0.007 if x > 0 else mid + 0.01, 0, h + 0.071)
            for s in (-1, 1):
                a = (mid, 0.022 * s, h)
                p = (mid + 0.018, 0.053 * s, h + 0.055)
                g.rod("Iron", "636767", [axis, p, a], 0.008, 6)
                g.rod("Bright", RIM, [(mid - 0.026, 0.05 * s, h + 0.027), p], 0.006, 5)
                case(g, "Rubber", BLACK, (mid, 0.017 * s, h), (0.041, 0.014, 0.016))
    top, neck = frame(g, kind)
    transmission(g, kind)
    seat(g, kind, top)
    cockpit(g, kind, neck)
    if kind != "road":
        carrier(g, kind)
