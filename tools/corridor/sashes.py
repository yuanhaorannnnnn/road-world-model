"""Convert metric opening hypotheses to architecture without moving a solid.

The lightly extruded reveals and blinds are scenic details. Each recorded
centre is tied to one specific wall projection, not an entire city block.
"""

from __future__ import annotations

from hashlib import sha256
import numpy as np
import shapely

from .apertures import visible
from .wall_skin import cut, returns


def _swatches(pixels, bays, step):
    values = []
    for q in bays:
        x = int(q.x / step)
        y = len(pixels) - 1 - int(q.z / step)
        a, b = round(0.38 * q.width / step), round(0.38 * q.height / step)
        samples = pixels[y - b : y + b + 1, x - a : x + a + 1].reshape(-1, 3)
        dim = np.percentile(samples, 37, axis=0)
        bright = np.percentile(samples, 84, axis=0)
        values.append((dim, bright))
    px = np.asarray(values) / 255.0
    return np.square(px[:, 0]), np.square(px[:, 1])


def _draw(base, corner, axes, bays, pixels, step, distance, register, recessed):
    u, v = axes
    n = np.cross(u, v)
    dim, lit = _swatches(pixels, bays, step)
    xy = np.asarray([[q.x, q.z] for q in bays])
    pos = corner + xy @ axes
    w, h = np.asarray([[q.width, q.height] for q in bays]).T[:, :, None]
    # The side profile changes with construction period. This is a style
    # heuristic only. There is no assumption that a historic window remains.
    traditional = bool(register and register["built"] and register["built"] <= 1935)
    industrial = bool(register and register["use"] in (1251, 1252))
    modern = bool(register and register["built"] and register["built"] >= 1970)
    colour = np.clip(dim * [0.59, 0.73, 0.86], 0.012, 0.265)
    neutral = np.mean(lit, axis=1, keepdims=True)
    shade = np.clip(0.265 * lit + 0.131 * neutral + 0.025, 0.039, 0.37)
    lining = np.clip(0.31 + lit * 0.61, 0.27, 0.82) * [1.0, 0.957, 0.922]
    if traditional:
        frame = lining * 0.94
    elif modern or industrial:
        frame = shade
    else:
        frame = 0.48 * lining + 0.52 * shade
    # Stone casings stay proud of the facade. The jamb meets the opaque
    # glass on the inside. The setback is inferred, not a surveyed depth.
    inset = recessed[:, None] * (0.236 if traditional else 0.183)
    returns(base, pos, axes, w, h, inset, lining * 0.72)
    gap = 0.068 if traditional else 0.051
    half = 0.5 * gap

    def piece(material, x, y, z, width, thickness, height, tint, where=None):
        if material in ("Trim", "Glass", "Iron"):
            y = y - inset
        centres = pos + x * u + y * n + z * v
        xyz = np.broadcast_arrays(centres, width * u, thickness * n, height * v)
        if where is None:
            base.boxes(material, *xyz, tint)
        elif np.any(where):
            if isinstance(tint, np.ndarray) and tint.ndim == 2:
                tint = tint[where]
            base.boxes(material, *(a[where] for a in xyz), tint)

    piece("Glass", 0, 0.037, 0, w - 0.056, 0.046, h - 0.056, colour)
    # Two continuous verticals and the outer horizontal rails, butting
    # rather than coplanar around the corners.
    for sign in (-1, 1):
        piece("Trim", sign * (w / 2 - half), 0.069, 0, gap, 0.113, h, frame)
        piece("Trim", 0, 0.069, sign * (h / 2 - half), w - 2 * gap, 0.113, gap, frame)
    double = w[:, 0] >= 0.927
    piece("Trim", 0, 0.084, 0, 0.041, 0.043, h - 2 * gap, frame * 0.92, double)
    piece("Trim", 0, 0.084, h * 0.213, w - 2 * gap, 0.042, 0.041, frame * 0.91, h[:, 0] > 1.64)
    piece(
        "Stone", 0, 0.088 - inset * 0.5, -h * 0.5 - 0.023, w + 0.127, 0.224 + inset, 0.062, lining * 0.74
    )
    if distance > 58:
        return
    if industrial or traditional:
        for sign in (-1, 1):
            piece("Trim", sign * w * 0.25, 0.074, 0, 0.023, 0.025, h - 2 * gap, frame, w[:, 0] > 1.735)
        piece("Stone", 0, 0.089, h * 0.5 + 0.057, w + 0.168, 0.194, 0.118, lining * 0.87)
        if traditional:
            piece("Stone", 0, 0.115, h * 0.5 + 0.132, w + 0.242, 0.251, 0.041, lining)
            for sign in (-1, 1):
                piece(
                    "Stone", sign * (w * 0.5 + 0.044), 0.049, 0, 0.089, 0.102, h + 0.031, lining * 0.872
                )
    else:
        piece("Metal", 0, 0.076, h * 0.5 + 0.04, w + 0.088, 0.148, 0.086, lining * 0.665)
    if distance > 38:
        return
    # A second bead behind the powder-coated outer profile.
    for sign in (-1, 1):
        piece("Iron", sign * (w / 2 - gap - 0.012), 0.077, 0, 0.024, 0.025, h - 2 * gap, shade * 0.64)
    # A lit patch from the source suggests a lowered blind. We infer a
    # shallow cassette and horizontal slats, never an interior or occupant.
    raised = neutral[:, 0] > 0.235
    blind = np.minimum(h * 0.392, 0.53)
    slats = 9
    if not industrial and np.any(raised):
        for i in range(slats):
            piece(
                "Trim",
                0,
                0.118,
                h / 2 - 0.051 - blind * (i + 0.5) / slats,
                w - 2 * gap,
                0.016,
                0.857 * blind / slats,
                lining * 0.697,
                raised,
            )


class Fenestration:
    def __init__(self, terrain):
        self.terrain = terrain

    def grade(self, corner, axes, width):
        xy = corner + np.linspace(0.36, width + 0.09, 5)[:, None] * axes[0] + 1.1 * np.cross(*axes)
        grade = self.terrain.land(xy[:, :2]) - corner[2]
        return float(np.nanmedian(grade)) + 0.01 if np.isfinite(grade).any() else None

    def draw(self, builder, building, proof, photo, result, index):
        centre, original, _, domain, xyz = result
        pixels, _, observed, corner, axes, step = photo
        width, height = np.ptp((xyz - centre) @ axes.T, axis=0)
        if domain.area < 10 or width < 3.2 or height < 2.65 or abs(np.cross(*axes)[2]) > 0.07:
            return
        bottom = self.grade(corner, axes, width)
        if bottom is None:
            return
        u = (np.arange(observed.shape[1]) + 0.5) * step
        z = (np.arange(observed.shape[0])[::-1] + 0.5) * step
        coords = (corner - centre) @ original.T
        flip = np.sign(axes[0] @ original[0])
        surface = shapely.intersects_xy(domain, coords[0] + flip * u, coords[1] + z[:, None])
        bays = visible(pixels, observed, surface, step, bottom)
        proof["checked_planes"] = proof.get("checked_planes", 0) + 1
        if not bays:
            return
        section = cut(result, photo, bays) if building.distance <= 58 else None
        recessed = section.recessed if section is not None else np.zeros(len(bays), bool)
        _draw(
            builder,
            corner,
            axes,
            bays,
            pixels,
            step,
            building.distance,
            proof["parcel"]["registry"],
            recessed,
        )
        proof["inferred_recesses"] = proof.get("inferred_recesses", 0) + int(recessed.sum())
        proof["opening_candidates"] += len(bays)
        proof.setdefault("proposals", []).append(
            {
                "wall_index": index,
                "step_m": step,
                "origin_m": corner.tolist(),
                "axes": axes.tolist(),
                "grade_m": bottom,
                "shape": list(observed.shape),
                "observation_sha256": sha256(
                    np.where(observed[:, :, None], pixels, 0).tobytes()
                ).hexdigest(),
                "xzwh_m": [[round(v, 4) for v in (q.x, q.z, q.width, q.height)] for q in bays],
                "setback_mask": recessed.tolist(),
            }
        )
        return section, bays
