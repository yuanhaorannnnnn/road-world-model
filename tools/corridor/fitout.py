"""Joinery and shading layers. Decorative geometry stays in the visual model."""

from __future__ import annotations

import numpy as np

from .construction import colour
from .joinery import Frame


def _tone(tones, i):
    return np.array([colour(c) for c in tones])[i % len(tones)]


def fitted(t, x, y, z, w, h, **opts):
    """Sash, textile folds, shadows and a thin transparent exterior pane.

    The surface behind a sash is opaque. No rooms or activity inside a
    surveyed building are inferred from the curtains.
    """
    x, z, w, h = [a.ravel() for a in np.broadcast_arrays(x, z, w, h)]
    ids = np.rint(t.at(x, y, z) @ np.array([1.312, 2.056, 3.857])).astype(int)
    choice = opts.pop("glass", "3c4d50")
    bg = _tone(["2b393c", choice, "4b5958", "37484d", "283939", "3e4440", "273337"], ids)
    t.bay(x, y, z, w, h, glass=bg, **opts)
    # The drapes are closer to the back than the horizontal rail.
    a, b = w - 0.164, h - 0.171
    if min(a.min(), b.min()) <= 0.0:
        raise ValueError("Opening too small for an interior return")
    for sign in (-1.0, 1.0):
        sel = (ids + int(sign)) % 6
        side = 0.5 - (0.055 + 0.024 * (sel % 4))
        centres = x + sign * a * side
        extent = a * (1.0 - 2.0 * side)
        for start in range(6):
            u = centres + extent * ((start + 0.5) / 6.0 - 0.5)
            color = _tone(["93908a", "88847b", "666963", "b1a99b", "86827a", "646f71", "696b66"], ids + 1)
            if start % 2:
                color = color * 0.62
            curtain = (ids % 7) > 1
            if curtain.any():
                t.rect(
                    "Shade",
                    u[curtain],
                    y - 0.073,
                    z[curtain],
                    extent[curtain] / 6.0,
                    0.011 if start % 2 else 0.018,
                    b[curtain],
                    color[curtain],
                )
    # Thin reveal and weatherstrip. Distinct colour between glazing and
    # mullion especially at oblique angles on the east quay.
    t.rect("Iron", x, y - 0.085, z + b * 0.5, a, 0.042, 0.057, "313836")
    t.rect("Metal", x, y - 0.111, z - b * 0.5, a, 0.108, 0.023, "a29886")
    depth = y - 0.088
    t.panel(
        "Glazing",
        (x - a / 2, depth, z - b * 0.5),
        (x + a / 2, depth, z - b * 0.5),
        (x + a / 2, depth, z + b * 0.5),
        (x - a / 2, depth, z + b * 0.5),
        "9bafac",
    )


def drain(t, x, y, h):
    t.stroke("Metal", (x, y, 0.33), (x, y, h - 0.47), 0.064, "766f61", 9)
    t.stroke("Iron", (x, y, -0.327), (x, y, 1.47), 0.081, "444742", 9)
    for height in np.arange(0.475, h - 0.38, 2.113):
        t.stroke("Metal", (x, y, height), (x, y, height + 0.049), 0.084, "696458", 9)
        t.rect("Iron", x, y + 0.084, height, 0.202, 0.227, 0.037, "5a574c")
    t.stroke("Metal", (x, y, h - 0.47), (x, y - 0.135, h - 0.261), 0.064, "92866d", 9)


class QuayCanopy:
    """Folded skin on the measured projection at Utoquai 55, structure EO13."""

    def draw(self, building, builder, proof):
        if (building.key, building.egid, building.category) != ("z63524bf63ff90006", 158755, "EO13"):
            return False
        points = building.roofs[0][0][:-1]
        edges = np.roll(points, -1, axis=0) - points
        u = edges[np.linalg.norm(edges[:, :2], axis=1).argmax()].copy()
        u[2] = 0.0
        if u[1] > 0:
            u *= -1
        frame = Frame(builder, points.mean(axis=0), u)
        shape = frame.local(points)
        w, d, rise = np.ptp(shape, 0)
        if not (10.0 < w < 11.0 and 3.0 < d < 3.8 and 0.1 < rise < 0.4):
            return False
        # The front edge is lower than the plate on the wall. Only an
        # envelope is in the municipal solid. Profile inferred from mesh.
        t = frame.move(0, shape[:, 1].max(), shape[:, 2].max())
        pitch = w / 19
        ribs = np.arange(20) * pitch - w / 2
        x = np.linspace(-w / 2, w / 2, 39)
        edge = -d + 0.041 + 0.056 * (np.arange(len(x)) % 2)
        z = -(np.arange(len(x)) % 2) * 0.121
        for a, b, col in [(0.0, -0.104, "c7cfcc"), (-0.104, -0.209, "888c84")]:
            t.panel(
                "Bright",
                (x[:-1], -0.09, z[:-1] + a),
                (x[1:], -0.09, z[1:] + a),
                (x[1:], edge[1:], z[1:] - rise + a),
                (x[:-1], edge[:-1], z[:-1] - rise + a),
                col,
            )
            t.panel(
                "Metal",
                (x[:-1], edge[:-1], z[:-1] - rise + a),
                (x[1:], edge[1:], z[1:] - rise + a),
                (x[1:], edge[1:], z[1:] - rise + b),
                (x[:-1], edge[:-1], z[:-1] - rise + b),
                col,
            )
        t.stroke("Bright", (ribs, -0.081, 0.011), (ribs, -d + 0.037, -rise + 0.011), 0.021, "e6e2ce", 5)
        t.stroke("Metal", (ribs, -0.23, -0.168), (ribs, -d + 0.061, -rise - 0.143), 0.029, "757971", 6)
        t.rect("Iron", 0, -0.266, -0.09, w, 0.184, 0.334, "646961")
        t.rect("Metal", 0, -d + 0.56, -rise - 0.143, w, 0.08, 0.096, "a7ac9e")
        t.rect("Lamp", np.linspace(-4.0, 4.0, 8), -d + 0.531, -rise - 0.202, 0.481, 0.051, 0.025, "fff4d4")
        for i in (1, 5, 9, 14, 18):
            t.stroke("Metal", (ribs[i], -0.349, 1.45), (ribs[i], -d + 0.56, -rise), 0.023, "8c9087", 6)
            t.rect("Metal", ribs[i], -d + 0.56, -rise - 0.066, 0.081, 0.103, 0.216, "6a6a5e")
        proof["canopy"] = dict(
            width_m=round(float(w), 3),
            depth_m=round(float(d), 3),
            rise_m=round(float(rise), 3),
            interpreted_folds=19,
        )
        return True
