"""A metric roadway as editable, deterministic input to the point-cloud pipeline.

All points are generated here. The check grid samples the same analytical
surface at offset positions, so it cannot validate a real survey.
"""

import math
import numpy as np

from .protocol import fields, number, RequestError

DEFAULTS = {"length_m": 132.0, "width_m": 12.0, "turn_deg": 42.0, "grade_pct": 1.5}
LIMITS = {"length_m": (80, 200), "width_m": (8, 16), "turn_deg": (-90, 90), "grade_pct": (-5, 5)}


def parameters(payload):
    fields(payload, DEFAULTS)
    return {k: number(payload.get(k, v), k, *LIMITS[k]) for k, v in DEFAULTS.items()}


def make_road(payload):
    options = parameters(payload)
    length = options["length_m"]
    half = options["width_m"] * 0.5
    grade = options["grade_pct"] * 0.01
    curvature = math.radians(options["turn_deg"]) / length

    def shape(s, t=0.0, height=0.0):
        # Signed horizontal curvature. Sinc handles the straight limit too.
        a = curvature * s
        x = s * np.sinc(a / np.pi) - t * np.sin(a)
        y = s * np.sinc(a / (2 * np.pi)) * np.sin(a * 0.5) + t * np.cos(a)
        z = s * grade - 0.012 * np.abs(t) + height
        return np.column_stack(np.broadcast_arrays(x, y, z)).astype(np.float32)

    clouds = []
    colors = []

    def add(s, t, h, rgb):
        xyz = shape(s, t, h)
        clouds.append(xyz)
        colors.append(np.broadcast_to(np.asarray(rgb, dtype=np.uint8), xyz.shape))

    # The surface, painted lane boundaries, parapets and overhead lights are
    # present in the input coordinates, not composited into any camera image.
    s, t = np.mgrid[0:length:0.085, -half:half:0.085].reshape(2, -1)
    paint = ((np.abs(np.abs(t) - 1.78) < 0.09) & (s % 7 < 3.15)) | (np.abs(np.abs(t) - half + 0.33) < 0.095)
    road = np.broadcast_to([68, 82, 99], (len(s), 3)).copy()
    road += (3 * np.sin(3 * s + t) + 2 * np.sin(s + 10 * t)).astype(int)[:, None]
    road[paint] = [234, 240, 244]
    road[np.abs(t) > half - 0.19] = [115, 137, 159]
    add(s, t, 0.0, road)
    for side in (-1, 1):
        s, h = np.mgrid[0:length:0.095, 0:1.18:0.078].reshape(2, -1)
        color = np.where((h < 0.3)[:, None], [64, 95, 116], [159, 186, 204])
        color[((s % 5) < 0.32) & (h > 0.45)] = [72, 107, 134]
        color[(h > 0.32) & (h < 0.48)] = [31, 141, 169]
        color[h > 1.07] = [229, 243, 248]
        add(s, side * (half + 0.12), h, color)
        # Inclined piers and lights on the outside of the travel lanes.
        s0, offset, z = np.mgrid[5:length:14, -0.13:0.14:0.063, 1.13:6.54:0.081].reshape(3, -1)
        add(
            s0 + offset + 0.17 * (z - 1.14), side * (half + 0.12 - 0.021 * (z - 1.14) ** 2), z, [77, 125, 159]
        )
        s0, offset, t = np.mgrid[5:length:14, -0.11:0.12:0.052, 0.49:2.23:0.081].reshape(3, -1)
        add(s0 + offset + 0.916, side * (half - t), 6.48 - 0.22 * (t - 0.49), [224, 237, 242])
        # Guardrail reflectors have a physical height and width.
        s0, offset, z = np.mgrid[2:length:7, -0.09:0.10:0.06, 0.66:0.89:0.05].reshape(3, -1)
        add(s0 + offset, side * (half + 0.02), z, [210, 234, 159])

    route = shape(np.linspace(0, length, math.ceil(length / 0.25) + 1))
    s, t = np.mgrid[0.47:length:0.93, -half + 0.41 : half - 0.41 : 0.74].reshape(2, -1)
    checks = shape(s, t)
    cloud = np.vstack(clouds)
    if not np.isfinite(cloud).all():
        raise RequestError("生成点云含有无效坐标。")
    return dict(points=cloud, route=route, rgb=np.vstack(colors), check_points=checks)
