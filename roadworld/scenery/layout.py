"""Deterministic set dressing along a user-designed centreline, in metres."""

import math

import numpy as np

from .geometry import (
    Alignment,
    Assembly,
    CEMENT,
    DECK,
    MOUNTAIN,
    NEEDLES,
    ROCK,
    SEA,
    STRIPE,
    WINDOW,
    paint,
)

STONE = paint("aeb7ba", CEMENT)
RIM = paint("dbe1e1", CEMENT)
ZINC = paint("59707e", rough=0.33, metal=0.56)
SHADE = paint("31434c")
PAINT = paint("25889c", STRIPE, 0.34, 0.22)
WHITE = paint("ecefe9", rough=0.32, metal=0.22)


def _pavement(b, r):
    s = np.linspace(-50, r.length + 70, math.ceil((r.length + 120) * 1.8) + 1)

    def ribbon(t0, h0, t1, h1, color):
        st, tt = np.meshgrid(s, [t0, t1], indexing="ij")
        hh = np.broadcast_to([h0, h1], st.shape)
        b.grid(r.point(st, tt, hh), color, np.stack((st, tt if t0 != t1 else hh), axis=-1))

    for side in (-1, 1):
        half = r.half
        ribbon(0, 0, half * side, 0, paint("61656b", DECK, 0.77))
        # The narrow bands are modelled as part of the parapet profile.
        outline = [
            (0, 0),
            (0, 0.14),
            (0.104, 0.365),
            (0.12, 0.43),
            (0.12, 0.462),
            (0.12, 0.56),
            (0.12, 1.045),
            (0.09, 1.06),
            (0.09, 1.18),
            (0.41, 1.18),
            (0.43, -0.81),
            (0.22, -0.98),
        ]
        for j, color in enumerate((SHADE, STONE, STONE, ZINC, PAINT, STONE, ZINC, RIM, RIM, STONE, ZINC)):
            x, y = outline[j]
            u, v = outline[j + 1]
            ribbon(side * (half + x), y, side * (half + u), v, color)
        ribbon(0, -1.34, side * (half + 0.22), -0.98, STONE)
        posts = np.arange(-40, r.length + 69, 7)
        b.posts(
            r.point(posts, side * (half + 0.095), 0.67),
            r.point(posts, side * (half + 0.092), 0.865),
            0.045,
            paint("fce878", rough=0.21),
            sides=4,
        )
        for x in np.arange(-23, r.length + 44, 14):
            b.prop(
                "light", r.point(x, side * (half + 0.12), 1.14), r.k * np.clip(x, 0, r.length), [1, -side, 1]
            )
        # End markers distinguish the supported test length from distant context.
        for x in (0.0, r.length):
            t = side * (half + 0.21)
            b.posts(r.point(x, t, 1.0), r.point(x, t, 2.1), 0.038, ZINC)
            for j in range(4):
                b.posts(
                    r.point(x, t, 1.62 + 0.12 * j),
                    r.point(x, t, 1.74 + 0.12 * j),
                    0.092,
                    paint("ed7046") if j % 2 else WHITE,
                    sides=5,
                )
    # Deck piers are set outside the contact and survey assets.
    for x in np.arange(-34, r.length + 66, 18):
        b.posts(r.point(x, 0, -28), r.point(x, 0, -2.5), 1.32, STONE, end=1.12, sides=14)
        for side in (-1, 1):
            b.posts(
                r.point(x, 0, -5.3), r.point(x, side * r.half * 0.66, -0.83), 0.86, STONE, end=1.14, sides=8
            )


def _stays(b, r):
    """Tapered paired pylons and radial stainless stays, offset from the lane."""
    height = 12 + r.half * 1.38
    fan = min(23.0, 0.195 * r.length)
    for s in (0.32 * r.length, 0.79 * r.length):
        for side in (-1, 1):

            def axis(h):
                # All supports stay outside the clear roadway.
                return r.point(s + 0.068 * h, side * (r.half + 1.13 + 0.173 * h), h)

            b.posts(axis(-1.1), axis(height), 1.0, WHITE, end=0.34, sides=8)
            b.posts(axis(-18), axis(-0.55), 0.85, STONE, end=1.23, sides=10)
            b.posts(axis(1) + [-0.65, 0, 0], axis(height - 0.53) + [-0.26, 0, 0], 0.147, PAINT, end=0.08)
            b.posts(axis(height), axis(height + 0.32), 0.34, paint("ed6d56", rough=0.2), end=0.29)
            for sign in (1, -1):
                u = np.linspace(0.18, 1, 10)
                start = axis(height * (0.38 + 0.61 * u))
                end = r.point(s + sign * fan * u, side * (r.half + 0.47), 0.71)
                b.posts(start, end, 0.049, paint("92b1c2", rough=0.27, metal=0.57))
                b.posts(end, end + (start - end) * 0.1, 0.086, ZINC, end=0.065)
        # An inclined transverse portal leaves the view down the road open.
        for level, offset, radius in ((height * 0.74, 0, 0.36), (height * 0.775, 0.36, 0.092)):
            a = r.point(s + 0.068 * level + offset, -(r.half + 1.13 + 0.173 * level), level)
            c = r.point(s + 0.068 * level + offset, r.half + 1.13 + 0.173 * level, level)
            b.posts(a, c, radius, WHITE)


def _relief(rng, shape, bands):
    """Periodic relief, with detail on several length scales and no seam."""
    import cv2

    h, w = shape
    z = np.zeros(shape, np.float32)
    for rows, columns, weight in bands:
        field = rng.standard_normal((rows, columns)).astype(np.float32)
        # Include neighbours beyond both ends before interpolation.
        source = cv2.copyMakeBorder(field, 0, 0, 2, 2, cv2.BORDER_WRAP)
        a, t = np.meshgrid(
            np.linspace(2, columns + 2, w, dtype=np.float32), np.linspace(0, rows - 1, h, dtype=np.float32)
        )
        z += cv2.remap(source, a, t, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) * weight
    return z


def _ridges(b, r, style, sea):
    anchor = r.point(r.length * 0.5)
    # Foothills, wooded ridge, distant peaks. Heights are also stored as a
    # local weathering coordinate independent of camera position.
    for i, rad in enumerate((315.0, 565.0, 958.0)):
        n = (594, 766, 970)[i]
        loft = (0.127, 0.198, 0.293)[i] if style == "alpine" else (0.054, 0.089, 0.126)[i]
        a = np.linspace(0, math.tau, n + 1)
        angle = a - (1.1 if style == "sound" else 0.43)
        if style == "alpine":
            envelope = 0.87 + 0.19 * np.cos(2 * angle) + 0.175 * np.cos(5 * a + 2)
        else:
            envelope = 0.81 + 0.48 * np.sin(angle + 0.4) + 0.27 * np.cos(a * 3 + 0.26)
            envelope *= 0.88 if style == "harbor" else 1.0
        station, t = np.meshgrid(np.linspace(0, 1, 26), a, indexing="ij")
        mass = _relief(
            b.rng,
            station.shape,
            [
                (4, 9, 0.19),
                (5, 19, 0.133),
                (7, 41, 0.068),
                (9, 81, 0.045),
                (14, 160, 0.026),
                (18, 320, 0.015),
                (23, 620, 0.009),
                (26, 1120, 0.005),
            ],
        )
        crest = np.sin(1.65 * station) ** 1.51
        envelope[-1] = envelope[0]
        z = sea - 8 + loft * rad * crest * (envelope[None] + mass)
        z[:, -1] = z[:, 0]
        depth = rad * (0.485 + 0.58 * station + 0.039 * np.sin(t * 7 + station * 3))
        xyz = np.stack((anchor[0] + depth * np.cos(t), anchor[1] + depth * np.sin(t), z), axis=-1)
        b.grid(
            xyz,
            paint(["284439", "415951", "505c62"][i], MOUNTAIN),
            np.stack((z / rad, np.full_like(z, float(i))), -1),
        )


def _valley(b, r):
    """Tree line and bedrock under an elevated road on a rising flank."""

    def bed(x, y):
        s, dist = r.nearest(x, y)
        p = r.point(s)
        a = np.clip(s, 0, r.length) * r.k
        side = (y - p[..., 1]) * np.cos(a) - (x - p[..., 0]) * np.sin(a)
        # Keep terrain lower than the shoulders, including inside tight bends.
        d = np.maximum(0, dist - r.half - 1.0)
        undulation = (
            1.7 * np.sin(x * 0.043 + y * 0.14)
            + 1.8 * np.cos(y * 0.074 - x * 0.082)
            + 0.56 * np.sin(x * 0.41 - y * 0.27)
            + 0.36 * np.cos(y * 0.86 + x * 0.28)
        )
        slope = 0.125 + 0.19 * np.tanh(side * 0.08) + 0.16 * np.sin(0.057 * s + 1.3)
        return r.grade * s - 3.1 + np.minimum(d, 87) * slope + undulation * np.minimum(1.0, d * 0.13)

    x, y = np.mgrid[-158 : r.length + 166 : 2.07, -223:221:2.11]
    b.grid(np.stack([x, y, bed(x, y)], axis=2), paint("575d40", ROCK))
    for j in range(265):
        s = b.rng.uniform(-18, r.length + 42)
        dist = b.rng.uniform(r.half + 4.2, r.half + 20)
        side = 1 if j % 3 else -1
        x, y = r.point(s, side * dist)[:2]
        if r.nearest(x, y)[1] < r.half + 3.0:
            continue
        height = b.rng.uniform(1.0, 4.0)
        b.prop(
            "rock",
            (x, y, bed(x, y) - 0.48),
            b.rng.uniform(0, 6.28),
            [height * 0.86, height * 0.76, height],
            b.rng.uniform(0.62, 1.0),
            ROCK,
        )
    # Vary stand density and keep a long view down the bend.
    center = r.point(0.5 * r.length)
    x, y = b.rng.uniform(-128, 136, (1410, 2)).T
    x += center[0]
    y += center[1]
    z = bed(x, y)
    s, distance = r.nearest(x, y)
    high = middle = 0
    for i in np.argsort(distance):
        dist = distance[i]
        if dist < r.half + 5.0:
            continue
        yaw = b.rng.uniform(0, math.tau)
        gain = b.rng.uniform(0.66, 1.22)
        h = b.rng.uniform(6.7, 16.7)
        pos = (x[i], y[i], z[i] - 0.44)
        if dist < r.half + 22.0 and high < 76:
            high += 1
            b.prop("spruce", pos, yaw, [h * 0.84, h * 0.84, h], gain, NEEDLES)
        elif dist < 61 and middle < 309:
            middle += 1
            b.prop("pine", pos, yaw, [h * 0.91, h * 0.91, h], gain, NEEDLES)
        else:
            # Serrated lower branches retain the individual tree silhouette.
            u = np.linspace(0, math.tau, 9) + yaw
            shape = np.array([0.12, 0.05, 0.17, 0.09, 0.14, 0.06, 0.11, 0.02, 0.07, 0.001])
            t = np.array([0.17, 0.28, 0.3, 0.44, 0.45, 0.64, 0.65, 0.81, 0.82, 1.0])
            radius = h * shape[:, None] * b.rng.uniform(0.65, 1.21, (10, 9))
            vertical = h * (t[:, None] + b.rng.normal(0, 0.018, (10, 9)))
            radius[:, -1] = radius[:, 0]
            vertical[:, -1] = vertical[:, 0]
            vertices = np.stack((radius * np.cos(u), radius * np.sin(u), vertical), axis=-1)
            color = paint("2e5142", NEEDLES)
            color[:3] = (color[:3] * gain).astype(np.uint8)
            b.grid(vertices + pos, color)


def _tower(b, x, y, base, width, depth, height, heading, tint):
    c, s = math.cos(heading), math.sin(heading)
    footprint = np.array(
        [
            [-0.48, -0.5],
            [0.4, -0.5],
            [0.5, -0.41],
            [0.5, 0.38],
            [0.37, 0.5],
            [-0.4, 0.5],
            [-0.5, 0.4],
            [-0.5, -0.44],
            [-0.48, -0.5],
        ]
    )
    xy = footprint @ np.array([[width * c, width * s], [-depth * s, depth * c]])
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]

    def band(offset, lo, hi, mat):
        xyz = np.array([np.column_stack((xy * (1 + offset), np.full(len(xy), z))) for z in (lo, hi)])
        uv = np.stack(np.meshgrid(u, [lo, hi]), axis=-1)
        b.grid(xyz + [x, y, base], mat, uv)

    palette = ["638698", "667f93", "8798a7", "73879e", "496a80"]
    facade = paint(palette[tint], WINDOW, 0.29, 0.32)
    band(0, 0, height, facade)
    for z in np.arange(0, height, [12.1, 38.0, 17.0, 5.7, 29.0][tint]):
        band(0.022, z, z + (0.72 if tint in (2, 3) else 0.38), WHITE if tint != 1 else ZINC)
    if tint in (1, 4):
        for i in (0, 2, 4, 6):
            a, bottom = xy[i], xy[i + 1]
            for t in (0.2, 0.4, 0.6, 0.8):
                location = (a * (1 - t) + bottom * t) * 1.005 + [x, y]
                b.posts((*location, base), (*location, base + height + 0.85), 0.124, WHITE, sides=4)
    band(0.025, height - 0.85, height + 0.22, STONE)
    top = np.column_stack((xy[:-1], np.full(8, height + 0.22))) + [x, y, base]
    b.add(top, [[0, i, i + 1] for i in range(1, 7)], ZINC)
    b.posts(top - [0, 0, height], top, 0.125, WHITE, sides=4)
    center = np.array([x, y, base + height])
    b.posts(center, center + [0, 0, 3.7], 0.29 * min(width, depth), STONE, sides=4)
    b.posts(center + [0, 0, 3.69], center + [0, 0, 3.85], 0.3 * min(width, depth), SHADE, sides=4)
    if tint in (0, 3):
        band(0.13, 0.16, height * 0.13, ZINC)
        band(0.135, height * 0.13, height * 0.13 + 0.85, WHITE)
    if tint < 2:
        b.posts(center, center + [0, 0, 12.4], 0.31, WHITE, end=0.035)


def _port(b, r, sea):
    # Orthogonal quays separated from the viaduct by a shipping channel.
    center = r.point(0.52 * r.length)[:2]
    heading = 0.32
    c, s = math.cos(heading), math.sin(heading)
    for ix in range(-5, 11):
        for iy in range(-9, 10):
            loc = center + np.array([ix * 33.0 - iy * 1.9, iy * 28.0]) @ np.array([[c, s], [-s, c]])
            x, y = loc
            _, distance = r.nearest(x, y)
            if distance < 34 or (ix > 1 and iy in (-1, 0, 1)) or b.rng.random() < 0.17:
                continue
            foot = np.array([x, y, sea])
            corners = foot + np.array(
                [[-17, -14.3, 3], [17, -14.3, 3], [17, 14.3, 3], [-17, 14.3, 3]]
            ) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
            b.quad(*corners, STONE)
            for k in range(4):
                a, other = corners[k - 1], corners[k]
                b.quad(a, other, other - [0, 0, 3.1], a - [0, 0, 3.1], SHADE)
            width, depth = b.rng.uniform(12, 23, 2)
            height = b.rng.uniform(30, 148) * min(1, distance / 111.0)
            if (iy + ix) % 4 == 2:
                height *= 0.52
            if ix == 5 and iy == 2:
                height = 178.0
            _tower(b, x, y, sea + 3, width, depth, height, heading, int(b.rng.integers(5)))


def _coast(b, r, sea, beacon=True):
    b.quad(
        (-2000, -2000, sea),
        (2000, -2000, sea),
        (2000, 2000, sea),
        (-2000, 2000, sea),
        paint("147594", SEA, 0.16, 0.24),
    )
    for i in range(11 if beacon else 0):
        s = b.rng.uniform(0, r.length + 110)
        side = -1 if i % 2 else 1
        t = side * b.rng.uniform(28, 144)
        if i == 0 and beacon:
            s, t = r.length * 0.83, -45
        center = r.point(s, t)[:2]
        _, dist = r.nearest(*center)
        if dist < 24:
            continue
        radius = b.rng.uniform(12, 23) if i else 18
        radius = min(radius, dist - 12)
        a, u = np.meshgrid(np.linspace(0, math.tau, 48), np.linspace(0, 1, 9), indexing="ij")
        ang = a + b.rng.random() * 13.0
        rr = radius * (1 - u) * (1 + 0.09 * np.sin(4 * ang) + 0.13 * np.cos(5 * ang))
        z = (
            sea
            - 1
            + radius * 0.57 * (1 - np.exp(-u * 3))
            + np.sin(ang * 4 + u * 5) * (1 - u)
            + b.rng.normal(0, 0.5, u.shape)
        )
        z[:, -1] = sea - 1 + radius * 0.545
        z[-1] = z[0]
        z[:, 0] = sea - 2.1
        xyz = np.stack((center[0] + rr * np.cos(a), center[1] + 0.78 * rr * np.sin(a), z), axis=-1)
        b.grid(xyz, paint("676b5d", ROCK))
        if i == 0 and beacon:
            b.prop("beacon", (*center, z[0, -1] - 0.67), 0.2, 0.83)
        for t in b.rng.uniform(0, math.tau, 11):
            pos = (*(center + radius * 0.83 * np.array([math.cos(t), 0.78 * math.sin(t)])), sea + 0.23)
            b.prop("rock", pos, t, b.rng.uniform(1.3, 4.5), b.rng.uniform(0.64, 1.04), ROCK)
    for j in range(13):
        s = b.rng.uniform(5, r.length + 80)
        t = (-1 if j % 2 == 0 else 1) * b.rng.uniform(13, 136)
        xy = r.point(s, t)[:2]
        if r.nearest(*xy)[1] > 10:
            b.prop("sail", (*xy, sea), b.rng.uniform(-1, 1), b.rng.uniform(0.63, 1.35))


def assemble(parameters, style, seed):
    r = Alignment(parameters)
    b = Assembly(np.random.default_rng(seed))
    _pavement(b, r)
    sea = -15.0 + min(0, r.length * r.grade)
    _ridges(b, r, style, sea)
    if style == "sound":
        _coast(b, r, sea)
        _stays(b, r)
    elif style == "alpine":
        _valley(b, r)
    elif style == "harbor":
        _coast(b, r, sea, False)
        _port(b, r, sea)
    else:
        raise ValueError("unknown scenery type")
    _approach(b, r, sea, style)
    return b.mesh()


def _approach(b, r, sea, style):
    # The contact route is finite. Give its visible continuation a believable
    # destination instead of leaving an unsupported deck hanging over the bay.
    for first in (False, True):
        sign = -1 if first else 1
        entry = -32 if first else r.length + 44
        tail = -50 if first else r.length + 70
        half = r.half + 1.23

        def point(s, t, z):
            return r.point(s, t, z + np.abs(t) * 0.012)

        for side in (-1, 1):
            edge = side * half
            b.quad(
                point(entry, edge, 0),
                point(entry, edge, 5.98),
                point(tail, edge, 5.98),
                point(tail, edge, 0),
                SHADE,
            )
            b.quad(
                point(entry, edge, -1),
                point(entry, edge, 6.0),
                point(entry, side * (half + 3), 6.0),
                point(entry, side * (half + 3), -1),
                STONE,
            )
            for k in range(6):
                s = entry + sign * 2.85 * k
                b.posts(point(s, edge, 1.1), point(s, edge, 6.03), 0.12, WHITE)
                b.posts(point(s, edge * 0.87, 6.3), point(s + sign * 1.61, edge * 0.87, 6.3), 0.068, WHITE)
        arc = np.linspace(0, math.pi, 26)
        u, alpha = np.meshgrid([entry, tail], arc, indexing="ij")
        b.grid(point(u, half * np.cos(alpha), 5.91 + 2.95 * np.sin(alpha)), SHADE)
        u, alpha = np.meshgrid([0.0, 1.0], arc, indexing="ij")
        b.grid(point(entry, (half + u * 0.71) * np.cos(alpha), 5.89 + (2.95 + u * 0.86) * np.sin(alpha)), RIM)
        b.quad(
            point(tail, -half, 0),
            point(tail, half, 0),
            point(tail, half, 9),
            point(tail, -half, 9),
            paint("182837"),
        )
        if style == "harbor":
            # Glazed structure wrapping the last span. The dark underside keeps
            # it visually distinct from the open viaduct.
            side = half + 6
            bounds = [(entry, -side), (entry, side), (tail, side), (tail, -side)]
            for key, (x, y) in enumerate(bounds):
                x0, y0 = bounds[key - 1]
                n = math.hypot(x - x0, y - y0)

                def facade(z0, z1, finish):
                    b.quad(
                        point(x0, y0, z0),
                        point(x, y, z0),
                        point(x, y, z1),
                        point(x0, y0, z1),
                        finish,
                        [[0, z0], [n, z0], [n, z1], [0, z1]],
                    )

                facade(sea - 15, -0.2, STONE)
                facade(9.5, 12.5, WHITE)
                facade(12.5, 24.4, paint("57758a", WINDOW, 0.23, 0.36))
                facade(24.4, 25.2, WHITE)
                if key != 1:
                    facade(-0.2, 9.5, ZINC)
                b.posts(point(x, y, 0), point(x, y, 25.4), 0.36, WHITE, sides=5)
            b.quad(*(point(x, y, 25.19) for x, y in bounds), ZINC)
            b.quad(*(point(x, y, 9.51) for x, y in bounds), SHADE)
            for direction in (-1, 1):
                t = direction * half
                rim = direction * side
                b.quad(
                    point(entry, t, 0),
                    point(entry, rim, 0),
                    point(entry, rim, 9.5),
                    point(entry, t, 9.5),
                    STONE,
                )
            continue
        # Model a cut into the hillside with a closed arched portal.
        left = np.linspace(-45, -half - 2, 21)
        right = -left[::-1]
        t = np.r_[left, np.linspace(-half - 1, half + 1, 28), right]
        aft = np.sin(np.linspace(0, math.pi / 2, 24))
        v, u = np.meshgrid(t, aft)
        jitter = _relief(b.rng, v.shape, [(3, 9, 1.7), (9, 23, 1.32), (22, 43, 0.61)])
        height = (1 - u**2) * (
            (17.0 - (v * 0.098) ** 2) + jitter + 3.7 * np.sin(u * 5 + v * 0.098)
        ) + u**2 * (sea - 12)
        height -= np.maximum(0, np.abs(v) - 26) * 1.9
        s = entry + sign * (4 + u * 57)
        height[0] = np.maximum(height[0], 11.0 - np.maximum(0, np.abs(t) - half))
        b.grid(point(s, v, height), paint("69765e", ROCK))
        # Front face above the mouth. Its bottom follows the semicircle.
        start = np.where(
            np.abs(t) < half + 1, 6 + 3.38 * np.sqrt(np.maximum(0, 1 - (t / (half + 1)) ** 2)), sea - 10.0
        )
        surface = np.linspace(0, 1, 7)[:, None]
        y = np.broadcast_to(t, (7, len(t)))
        excess = np.maximum(0, np.abs(t) - half - 1)
        s = entry + sign * (
            surface * 4
            - excess * 0.31 * (1 - surface)
            - np.sin(math.pi * surface)
            * np.minimum(1, excess * 0.07)
            * (3.0 + np.sin(t) * 1.5 + b.rng.normal(0, 1.2, y.shape))
        )
        z = start + (height[0] - start) * surface
        b.grid(point(s, y, z), paint("626959", ROCK))
        b.quad(
            point(entry, half, sea - 10),
            point(entry, half, 0),
            point(entry, -half, 0),
            point(entry, -half, sea - 10),
            STONE,
        )
        # Rock interlock around the bridge seat.
        for side in (-1, 1):
            for k in range(56):
                y0 = b.rng.uniform(half + 2.0, 35.0)
                x0 = entry - sign * (0.38 * (y0 - half) + b.rng.uniform(-1.7, 2.7))
                z0 = b.rng.uniform(sea, 7.0 - 0.013 * y0**2)
                size = b.rng.uniform(3.1, 7.4)
                b.prop(
                    "rock",
                    point(x0, side * y0, z0),
                    b.rng.uniform(-math.pi, math.pi),
                    [size * 0.71, size * 0.95, size * 1.52],
                    b.rng.uniform(0.71, 1.08),
                    ROCK,
                )
        # Evergreen ridge line.
        for k in range(27):
            j = b.rng.integers(5, len(t) - 5)
            p = point(entry + sign * 4, t[j], height[0, j] - 0.56)
            b.prop("pine", p, b.rng.uniform(0, math.tau), b.rng.uniform(3.1, 7.8), 0.9, NEEDLES)
