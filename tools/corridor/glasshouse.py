"""Double curtain wall of the office at Mythenquai 50.

Plan bounds and storey envelope come from the same municipal solid as the
roofs. The outer glazing follows the two pitches specified by Diener &
Diener, not the spacing between decimated vertices of the city solid.
Supports, amplitude, blind positions and inner partitions are illustrative.
"""

from __future__ import annotations

import math
import numpy as np
import shapely

from .buildings import _rings
from .construction import colour, strip_indices
from .joinery import Frame, between, v3
from .frontage import sampling_grid


def _glass(t, width, z0, z1, pitch, phase, amplitude):
    count = round(width / pitch)
    # Leave the measured corner returns in the mass. Every full wave in
    # the interior of the run has the same metric length.
    length = min(width - 0.014, count * pitch)
    u = np.linspace(-length / 2, length / 2, count * 12 + 1)
    a = u * 2.0 * np.pi / pitch + phase
    y = 0.237 + amplitude * np.sin(a)
    normal = v3(amplitude * (2 * np.pi / pitch) * np.cos(a), -1.0, 0.0) @ t.axes
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    points = np.stack([t.at(u, y, z0), t.at(u, y, z1)], axis=1).reshape(-1, 3)
    shade = colour("8bb7bb") * (0.896 + 0.087 * np.sin(a[:, None] + 0.21))
    t.b.add(
        "Ripple",
        points,
        strip_indices(len(u)),
        np.repeat(shade, 2, axis=0),
        normal=np.repeat(normal, 2, axis=0),
    )
    for z in (z0 + 0.005, z1 - 0.014):
        t.curve("Bright", v3(u, y, z), 0.013, "a1b5b9", 4)
    exposed = u[::12]
    depth = y[::12]
    for z in (z1 - 0.094, z0 + 0.112):
        t.rect("Bright", exposed, depth + 0.047, z, 0.056, 0.211, 0.094, "e0e2d9")
    t.stroke("Bright", (exposed, depth, z0), (exposed, depth, z1), 0.018, "cad3d1", 5)
    return count


def _floor(t, width, i, bottom, top, front=False):
    pitch = 2.4 if i < 4 else 1.2
    inner = 2.56 if front and i != 5 else 4.158 if front else 1.012
    cut = width * 0.5
    h = top - bottom
    centre = (bottom + top) * 0.5
    t.rect("Stone", 0, (inner + 0.683) * 0.5, top - 0.319, width, inner - 0.477, 0.507, "bcbdb3")
    t.rect("Trim", 0, 0.553, top - 0.085, width, 0.221, 0.17, "bdc3bd")
    t.rect("Metal", 0, 0.604, top - 0.211, width, 0.178, 0.084, "526367")
    t.rect("Metal", 0, 0.574, bottom + 0.091, width, 0.125, 0.181, "687a7c")
    if i == 0 and front:
        entry = 9.7
        for s in (-1, 1):
            t.rect(
                "Stone", s * (0.25 * width + entry * 0.5), 0.924, 1.001, cut - entry, 1.42, 2.248, "9b9c8d"
            )
            t.rect(
                "Stone", s * (0.25 * width + entry * 0.5), 0.825, 2.119, cut - entry, 1.57, 0.138, "b9beaf"
            )
        t.rect("Glass", 0.0, 4.158, 1.842, 19.377, 0.224, 3.782, "20383d")
        for c in (-3.0, 0.0, 3.0):
            t.rect("Bright", c, 3.958, 3.033, 2.679, 0.658, 0.184, "879093")
            t.rect("Bright", c + np.array([-0.927, 0.927]), 3.741, 1.526, 0.079, 0.084, 3.019, "969890")
            t.rect("Bright", c, 3.743, 1.356, 0.044, 0.066, 2.697, "c6c6c3")
        t.rect("Metal", 0, 1.383, 3.741, 24.91, 6.127, 0.372, "616b6c")
        t.rect("Trim", 0.0, -1.676, 3.866, 25.003, 0.118, 0.119, "abb3ac")
        t.rect("Lamp", np.arange(-10, 10.1, 2.0), -0.814, 3.543, 1.04, 0.067, 0.026, "fffee2")
        t.rect("Stone", 0.0, 1.69, 0.037, 19.447, 5.134, 0.239, "bfbfb9")
    if i != 0 or not front:
        cuts = np.linspace(-cut + 0.065, cut - 0.065, max(3, round(width / 1.496) + 1))
        x = between(cuts)
        p = cuts[1] - cuts[0]
        optic = np.array([colour(c) for c in ("304a53", "50666c", "445a5e", "38545b", "435355")])
        t.rect("Glass", x, inner, centre, p - 0.012, 0.106, h, optic[(np.arange(len(x)) * 19 + i * 3) % 5])
        t.rect("Metal", cuts, inner - 0.105, centre, 0.059, 0.181, h, "758082")
        t.rect("Metal", 0.0, inner - 0.116, top - 0.611, width, 0.105, 0.087, "778683")
        # The second skin and intervening deck are real geometry. Recess
        # depth is approximate, with increased depth on the top lake side.
        sel = x[(i + 2) % 4 :: 5]
        t.rect("Shade", sel, inner - 0.156, centre + 0.252, p - 0.149, 0.044, h - 0.982, "abb7b3")
        if front:
            t.rect("Stone", 0.0, inner * 0.5 + 0.31, bottom + 0.122, width, inner - 0.44, 0.155, "b3b8b4")
            supports = cuts[2::4]
            t.stroke("Bright", (supports, 1.044, bottom), (supports, 1.044, top), 0.078, "9ba9a9", 8)
            if i == 5:
                t.rect("Iron", 0.0, 0.886, bottom + 1.183, width, 0.049, 0.073, "647270")
    return _glass(
        t, width, bottom + 0.182, top - 0.178, pitch, 0.277 if i < 4 else -0.18, 0.19 if i < 4 else 0.116
    )


class Glasshouse:
    def __init__(self, terrain):
        self.terrain = terrain

    def draw(self, b, base, proof):
        if b.egid != 302061458 or b.key != "z5b489838e8bf000e":
            return False
        polygon = shapely.get_coordinates(b.footprint.minimum_rotated_rectangle)
        edges = np.diff(polygon, axis=0)
        length = np.linalg.norm(edges, axis=1)
        forward = edges[length.argmax()]
        if forward[1] < 0:
            forward = -forward
        width = float(length.max())
        depth = float(length.min())
        centre = np.mean(polygon[:4], axis=0)
        f = Frame(base, [*centre, 0.0], [*forward, 0.0])
        ground = self.terrain.land(
            f.at(np.linspace(-width * 0.4, width * 0.4, 9), -depth * 0.5 - 2.0, 0.0)[:, :2]
        )
        z0 = float(np.median(ground))
        f.o[2] = z0
        roof = next((r for r in b.roofs if len(r[0]) > 150), None)
        if roof is None or not (71.0 < width < 74.0 and 57.0 < depth < 60.0):
            raise ValueError("Changed survey at the glazed office")
        top = float(np.median(roof[0][:, 2])) - z0
        if not 23.0 < top < 27.0:
            raise ValueError("Unexpected parapet at the glazed office")
        for r in b.roofs:
            result = _rings(r)
            if result:
                t = result[-1]
                top_layer = float(np.mean(t[:, 2])) > z0 + top + 0.42
                base.triangles("Metal" if top_layer else "Gravel", t, "717576" if top_layer else "959890")
        f.rect("Wall", 0.0, 0.0, top + 0.666, width - 4.51, depth - 6.27, 1.258, "808583")
        f.rect("Wall", 0.0, 1.253, top * 0.483, width - 2.434, depth - 7.039, top, "344446")
        levels = np.linspace(0.158, top, 7)
        count = []
        for g, span, front in (
            (f.move(0, -depth / 2, 0), width, True),
            (f.move(0, depth / 2, 0, 180.0), width, False),
            (f.move(-width / 2, 0, 0, -90.0), depth, False),
            (f.move(width / 2, 0, 0, 90.0), depth, False),
        ):
            g.rect("Stone", 0.0, 0.928, -0.119, span, 1.293, 0.743, "acada0")
            count.append([_floor(g, span, i, levels[i], levels[i + 1], front) for i in range(6)])
        lower = f.at(-0.5 * (width + 2.0), -depth * 0.5, -0.66)
        proof["glasshouse"] = dict(
            width_m=width,
            depth_m=depth,
            parapet_m=top,
            grade_m=z0,
            pitch_m=[2.4] * 4 + [1.2] * 2,
            spans=count,
            amplitude_estimate_m=[0.19, 0.116],
            grid=sampling_grid(
                lower,
                f.u,
                f.z,
                math.ceil((width + 2.0) / 0.075),
                math.ceil((top + 2.3) / 0.075),
                0.075,
                (-6.0, 2.0),
            ),
        )
        return True
