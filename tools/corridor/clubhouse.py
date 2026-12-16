"""Swiss Re Klubhaus on the lake side of Alfred-Escher-Strasse 85.

LoD2 supplies the footprint, access gallery and roof volumes. The 2024
class-6 returns and 2025 textured mesh resolve exposed slab edges outside
of that footprint, plus a sunken roof court. Mullions, lighting, furniture
and planting only illustrate depth behind the glazing. Not an interior
survey or a source of LiDAR returns. See examples/zurich.
"""

from __future__ import annotations

import math
import numpy as np

from .construction import colour
from .frontage import sampling_grid
from .joinery import Frame, between
from .planting import hedge


def _room(t, left, right, top, *, z, depth, glass, seed, seats=False):
    """Two distinct depths behind each sheet, one mesh per material."""
    width = right - left
    middle = (right + left) * 0.5
    h = top - z
    n = round(width / 1.443)
    cuts = np.linspace(left, right, n + 1)
    centres = between(cuts)
    step = width / n
    i = np.arange(n)
    status = (i * 17 + seed * 13) % 37
    t.rect("Glass", middle, depth, (z + top) / 2, width, 0.123, h, glass)
    t.rect("Trim", middle, depth * 0.456, top - 0.176, width, depth + 0.127, 0.278, "c0bba9")
    t.rect("Lamp", centres[::2], depth * 0.587, top - 0.343, 0.912, 0.041, 0.032, "e9e5d7")
    t.rect("Trim", cuts[::3], depth * 0.66, z + 0.5 * h, 0.066, depth * 0.596, h, "8a8e86")
    t.rect("Metal", middle, 0.0, np.array([top - 0.067, z + 0.068]), width, 0.187, 0.131, "455357")
    t.rect("Metal", cuts, 0.0, z + 0.5 * h, 0.057, 0.181, h, "293639")
    t.rect("Bright", cuts, -0.103, z + 0.5 * h, 0.024, 0.033, h, "8c9b9b")
    t.rect("Metal", middle, -0.023, z + 0.719 * h, width, 0.117, 0.041, "50595a")
    t.rect("Iron", centres, -0.064, top - 0.147, step - 0.053, 0.097, 0.129, "394346")
    a, b = cuts[:-1] + 0.019, cuts[1:] - 0.019
    tint = colour("81969a") * (0.84 + 0.31 * (status / 36.0))[:, None]
    t.panel("Glazing", (a, -0.018, z), (b, -0.018, z), (b, -0.018, top), (a, -0.018, top), tint)
    # Continuous screens can be raised independently on the upper floors.
    shade = (status % 8 < 3) | (i == 0)
    if not seats:
        d = (h - 0.43) * np.where(status[shade] % 5 == 1, 0.821, 0.205 + 0.469 * status[shade] / 36.0)
        t.rect("Shade", centres[shade], 0.235, top - 0.164 - d / 2, step - 0.079, 0.042, d, "c4c5ba")
        t.rect("Metal", centres[shade], 0.222, top - 0.166 - d, step - 0.052, 0.055, 0.046, "8d928e")
    if seats:
        # Tables are visible only through the front. Leave the public
        # promenade and the route entirely free of decorative seating.
        xs = centres[1:-1:2]
        t.stroke("Iron", (xs, 1.026, z), (xs, 1.026, z + 0.723), 0.049, "555552", 6)
        t.rect("Timber", xs, 1.026, z + 0.748, 1.38, 0.784, 0.059, "9f8467")
        for sign in (-1.0, 1.0):
            a = xs + sign * 0.929
            t.rect("Trim", a, 1.023, z + 0.436, 0.437, 0.409, 0.04, "b99471")
            t.rect("Trim", a + sign * 0.211, 1.023, z + 0.654, 0.047, 0.42, 0.444, "997251")
            t.rect("Iron", a, 0.985, z + 0.209, 0.036, 0.244, 0.426, "49494a")
        t.stroke("Metal", (xs, 1.026, top - 0.105), (xs, 1.026, top - 0.804), 0.013, "454a48", 5)
        t.stroke("Lamp", (xs, 1.026, top - 0.804), (xs, 1.026, top - 1.034), 0.107, "e3d4bc", 9, top=0.184)
    return n


def _pavilion(t, w, seed):
    # Shadow gaps separate the fascia, rain lip and cast-concrete slab.
    for z, projection, thickness in [(4.036, 2.366, 0.306), (9.878, 2.429, 0.381), (13.405, -0.189, 0.579)]:
        total = w + 2 * projection
        mid = w / 2
        t.rect("Stone", mid, 1.85 - projection, z - 0.081, total - 0.029, 3.70, thickness, "babbb5")
        t.rect("Trim", mid, -projection, z, total, 0.126, thickness + 0.072, "e9e9e1")
        t.rect(
            "Metal",
            mid,
            -projection - 0.034,
            z + thickness / 2 + 0.042,
            total + 0.017,
            0.173,
            0.046,
            "bfc6c4",
        )
        t.rect(
            "Iron",
            mid,
            -projection + 0.029,
            z - thickness / 2 - 0.069,
            total - 0.152,
            0.064,
            0.038,
            "465250",
        )
        joints = np.linspace(-projection, projection + w, 1 + round(total / 2.504))[1:-1]
        t.rect("Metal", joints, -projection - 0.069, z, 0.014, 0.014, thickness + 0.014, "939c98")
    # The three bounding rectangles step in, independently of the direction
    # in which the road was captured. Positive Y always points indoors.
    levels = [
        (0.233, 3.851, 0.002, 2.82, "1f3030"),
        (4.187, 9.614, 0.093, 1.652, "2b3e42"),
        (10.047, 13.097, 1.652, 1.126, "485b61"),
    ]
    counts = []
    for k, (bottom, top, inset, depth, tone) in enumerate(levels):
        u = t.move(0.0, inset, 0.0)
        counts.append(
            _room(
                u, inset, w - inset, top, z=bottom, depth=depth, glass=tone, seed=seed + k * 7, seats=k == 1
            )
        )
        u.rect("Iron", w / 2, 0.052, bottom - 0.043, w - 2 * inset, 0.301, 0.116, "555b58")
    t.rect("Stone", w / 2, 0.241, -0.104, w, 0.663, 0.667, "979588")
    # Thin supports and paired fins under the two projecting tiers.
    cuts = np.linspace(0.028, w - 0.028, 9)
    t.stroke("Metal", (cuts, -0.713, 0.153), (cuts, -0.713, 3.803), 0.116, "969b94", 12)
    t.stroke("Metal", (cuts, -0.713, 3.684), (cuts, -0.713, 3.811), 0.186, "c1c3ba", 12)
    t.rect("Bright", cuts, -0.122, 6.912, 0.104, 0.206, 5.457, "b2bbb8")
    t.rect("Metal", cuts, -1.128, 9.518, 0.089, 2.286, 0.189, "9da39f")
    t.rect("Lamp", between(cuts), -1.19, 3.771, 0.376, 0.372, 0.025, "f2eacc")
    # Setback roof access, transparent balustrade with a capped handrail.
    rail = np.linspace(0.023, w - 0.023, 26)
    t.panel(
        "Glazing",
        (rail[:-1], -0.205, 10.062),
        (rail[1:], -0.205, 10.062),
        (rail[1:], -0.205, 10.987),
        (rail[:-1], -0.205, 10.987),
        "99abac",
    )
    t.rect("Metal", rail, -0.215, 10.512, 0.028, 0.025, 0.979, "8b9695")
    t.rect("Bright", w / 2, -0.22, 10.993, w, 0.041, 0.03, "bdc3bc")
    return counts


def _roof(t, span):
    # Vegetated roof wraps the glass court. Do not place a solid lid over
    # the lower terrace. The inner rectangle follows the top projection.
    x0, x1, y0, y1 = 11.568, 18.83, 12.981, 27.613
    a, b = 2.681, span - 2.522
    for u, v, s, e in [(a, x0, a, b), (x1, b, a, b), (x0, x1, a, y0), (x0, x1, y1, b)]:
        t.rect("Stone", (u + v) / 2, (s + e) / 2, 13.796, v - u, e - s, 0.341, "bbbfb8")
        t.rect("Grass", (u + v) / 2, (s + e) / 2, 13.969, v - u - 0.018, e - s - 0.018, 0.057)
    t.rect("Stone", 15.2, 20.226, 9.189, 7.318, 14.959, 0.314, "b6b8b5")
    for u, v, angle, w in [
        (x1, y0, 180.0, x1 - x0),
        (x0, y1, 0.0, x1 - x0),
        (x0, y0, 90.0, y1 - y0),
        (x1, y1, -90.0, y1 - y0),
    ]:
        q = t.move(u, v, 0.0, angle)
        q.bay(
            w / 2,
            0.043,
            11.615,
            w,
            4.491,
            bar=0.08,
            depth=0.094,
            mullions=round(w / 1.14),
            trim="c6ccc6",
            sill=False,
        )
        q.rect("Trim", w / 2, 0.098, 14.0, w + 0.129, 0.277, 0.218, "dadcd6")
    # East and west rows follow the lake road. Leave the interruption
    # visible at the centre and the missing module on the far side.
    for i, y in enumerate([4.231, 36.531]):
        panels = np.r_[np.linspace(4.44, 18.77, 9)[i:], np.linspace(22.288, 36.461, 9)]
        t.rect("Metal", panels, y, 14.154, 1.379, 2.443, 0.148, "8f9291")
        t.rect("Glass", panels, y, 14.228, 1.315, 2.345, 0.024, "324760")
        for r in [-0.608, 0.0, 0.608]:
            t.rect("Trim", panels, y + r, 14.245, 1.322, 0.017, 0.011, "9dabab")
        t.rect("Trim", panels, y + (-1.374 if i else 1.374), 14.15, 0.094, 0.374, 0.052, "d6d5c9")
    for xx, yy, dx, dy in [
        (20.946, 20.33, 2.939, 23.316),
        (15.655, 9.72, 8.812, 3.061),
        (15.655, 30.944, 8.812, 3.061),
    ]:
        t.rect("Timber", xx, yy, 14.017, dx, dy, 0.117, "aca195")
    t.rect("Paving", 15.19, 20.36, 10.052, 6.94, 14.087, 0.11)
    for x in [7.123, 8.862]:
        yy = np.linspace(12.694, 26.691, 4) + (1.78 if x > 8 else 0.0)
        t.rect("Bright", x, yy, 14.259, 0.577, 0.533, 0.517, "c3d2cf")
        t.rect("Glazing", x, yy, 14.545, 0.611, 0.575, 0.064, "93a19d")
    hedge(t, 15.6, 11.64, 13.954, 7.674, 0.51, 0.409, 73, density=22.0)
    hedge(t, 15.6, 28.97, 13.954, 7.674, 0.51, 0.409, 74, density=22.0)
    for i in range(4):
        u = t.move(span / 2, span / 2, 0.0, 90 * i).move(-span / 2, -span / 2, 0.0)
        u.rect("Trim", span / 2, 2.526, 13.855, span - 4.71, 0.306, 0.473, "e8e7dd")
        u.rect("Bright", span / 2, 2.526, 14.102, span - 4.706, 0.354, 0.049, "a7afad")
    t.rect("Wall", 29.513, 20.31, 15.891, 7.995, 20.87, 4.074, "c2c7be")
    t.rect("Grass", 29.513, 20.31, 17.919, 7.712, 20.617, 0.083)
    t.rect("Metal", 29.513, 28.825, 18.128, 7.442, 3.32, 0.503, "a6acad")
    xy = np.linspace(26.908, 32.115, 4)
    t.stroke("Iron", (xy, 28.825, 18.313), (xy, 28.825, 18.512), 0.782, "53595c", 16, cap=True)
    for sign in (-1, 1):
        t.stroke(
            "Bright",
            (xy - 0.724 * sign, 27.959, 18.56),
            (xy + 0.724 * sign, 29.69, 18.56),
            0.079,
            "c3cacc",
            5,
        )
    t.stroke("Wall", (24.904, 12.618, 14.001), (24.904, 12.618, 17.998), 2.756, "c6ccc4", 40, cap=True)
    t.stroke("Grass", (24.904, 12.618, 17.99), (24.904, 12.618, 18.04), 2.482, "777655", 40, cap=True)
    t.rect("Glass", 24.904, 12.618, 18.079, 1.28, 1.296, 0.124, "517389")
    t.rect("Trim", 25.502, 22.943, 17.926, 0.252, 15.646, 0.292, "e5e3dc")
    t.rect("Metal", 25.382, np.linspace(15.281, 30.619, 17), 16.137, 0.083, 0.068, 3.541, "9ba2a0")


class Clubhouse:
    def draw(self, b, base, proof):
        if b.key != "z45b11a88000032f2" or b.egid != 302047086:
            return False
        # Bind to the four measured corners, not an image or a camera pose.
        target = np.array([-649.999, -133.931, 4.611])
        vertices = np.concatenate([p[0] for p in b.walls])
        v = vertices[np.linalg.norm(vertices - target, axis=1).argmin()]
        ends = vertices[
            (vertices[:, 1] > v[1] + 39.0)
            & (abs(vertices[:, 0] - v[0]) < 3.1)
            & (abs(vertices[:, 2] - v[2]) < 0.01)
        ]
        if np.linalg.norm(v - target) > 0.012 or not len(ends):
            raise ValueError("Missing survey anchor for the lakeside pavilion")
        along = ends[0] - v
        w = float(np.linalg.norm(along))
        if not 40.60 < w < 40.66:
            raise ValueError("Changed survey width for the lakeside pavilion")
        t = Frame(base, v + [0.0, 0.0, 2.035], along)
        a = w / 2
        t.rect("Stone", a, a, -0.705, w, w, 1.862, "949387")
        t.rect("Stone", a, a, 4.053, w, w, 0.25, "bdbfbc")
        t.rect("Stone", a, a, 9.867, w, w, 0.361, "cacca9")
        t.rect("Wall", a, a, 4.873, w - 4.69, w - 4.69, 9.445, "2e3633")
        counts = []
        for k in range(4):
            frame = t.move(a, a, 0.0, 90 * k).move(-a, -a, 0.0)
            counts.append(_pavilion(frame, w, k * 7))
        _roof(t, w)
        # Covered passage to the adjacent block and the low terrace wall.
        side = t.move(w, 20.36, 0.0)
        side.rect("Stone", 14.434, 0.0, 0.347, 28.898, 5.273, 1.317, "afaea6")
        side.rect("Trim", 14.484, 0.0, 3.315, 28.947, 5.393, 0.283, "d8d8cf")
        side.rect("Metal", 14.45, 0.0, 3.47, 29.031, 5.432, 0.046, "8f9a98")
        for sign in (-1, 1):
            f = side.move(14.51, sign * 2.58, 0.0, 180.0 if sign == 1 else 0.0)
            f.bay(0.0, 0.018, 2.115, 28.979, 2.401, mullions=19, trim="bac0bb", sill=False, rail=0.0)
        t.rect("Grass", 35.234, -2.175, 4.002, 11.337, 4.544, 0.19, "a0aa6b")
        t.rect("Trim", 35.234, -4.455, 4.035, 11.381, 0.198, 0.152, "c0c1b8")
        t.rect("Iron", 35.234, -4.456, 3.881, 11.334, 0.218, 0.158, "414842")
        t.rect("Iron", 35.234, -1.425, 2.228, 11.359, 0.213, 3.668, "41433d")
        t.rect("Stone", np.linspace(29.677, 40.662, 4), -4.138, 2.004, 0.213, 0.293, 3.687, "aaaead")
        t.rect("Bright", np.linspace(29.802, 40.492, 48), -1.613, 2.204, 0.078, 0.192, 3.557, "636862")
        t.rect("Stone", 35.26, -6.376, 0.78, 10.817, 2.541, 0.551, "898980")
        t.rect("Stone", 7.174, -6.319, 0.708, 11.979, 2.48, 0.524, "939283")
        hedge(t, 35.255, -6.379, 1.019, 10.734, 2.28, 0.878, 346, density=34.0)
        hedge(t, 7.171, -6.298, 0.951, 11.951, 2.27, 0.918, 319, density=34.0)
        # Narrow green margin above the projecting canopy.
        hedge(t, 35.24, -4.065, 4.071, 11.132, 0.521, 0.331, 372, density=26.0)
        proof.setdefault("facades", []).append(
            dict(
                address="Alfred-Escher-Strasse 85 · Klubhaus",
                profile="pavilion",
                authored=True,
                origin_m=t.o.tolist(),
                width_m=w,
                grid=sampling_grid(
                    t.at(-2.84, 0.0, -0.66),
                    t.u,
                    t.z,
                    math.ceil((w + 5.68) / 0.068),
                    302,
                    0.068,
                    (-7.6, 4.681),
                ),
                details=dict(
                    model="cantilevered pavilion and roof court",
                    glazing=counts,
                    slab_levels_m=[4.04, 9.88, 13.4],
                    roof_panels=[18, 17],
                    sources=["swissSURFACE3D 2024 class 6", "Stadt Zürich 2025"],
                    interpreted=True,
                ),
            )
        )
        return True
