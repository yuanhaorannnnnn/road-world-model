"""Build actual recessed openings in the material of a polygonal wall.

The local origin is the top-left of a metric photograph. Model +Z points up
and model +Y points behind the face. A recess and an opaque back stop the
viewer at the glazing. Nothing here claims access to the interior.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import shapely

from .construction import colour, tessellate
from .joinery import spread, between
from .orders import extrude, gable


def _front(t, poly, layer, shade, y=0.0):
    # The image's downward Y is the opposite of the model's +Z.
    tri = tessellate(poly)
    if not len(tri):
        return
    a = tri[:, ::-1, :].reshape(-1, 2)
    t.b.triangles(layer, t.at(a[:, 0], y, -a[:, 1]), shade)


def _joints(t, solid, every, width, shade, direction="row", offset=0.004):
    x0, y0, x1, y1 = solid.bounds
    if direction == "row":
        v = np.arange(y0 + every, y1, every)
        if not len(v):
            return
        shape = shapely.box(x0, v, x1, v + width)
    else:
        v = np.arange(x0 + every, x1, every)
        if not len(v):
            return
        shape = shapely.box(v, y0, v + width, y1)
    mask = shapely.intersection(solid, shape)
    _front(t, shapely.union_all(mask), "Trim", shade, -offset)


def _field(t, s, poly, solid):
    x0, y0, x1, y1 = poly.bounds
    x = (x0 + x1) * 0.5
    w = x1 - x0
    u = s.finish
    dye = colour(s.paint)
    trim = colour(s.trim)
    layer = {"timber": "Timber", "sheet": "Trim", "ashlar": "Stone", "mill": "Wall"}.get(u, "Wall")
    _front(t, solid, layer, dye)
    # Spray courses are not allowed to fill a cut or a non-rectangular gable.
    start = s.datum - (
        1.64 if u in ("villa", "ashlar") else 0.543 if u not in ("ribbon", "office") else 0.304
    )
    if start < y1:
        toe = shapely.intersection(solid, shapely.box(x0, start, x1, y1 + 1e-4))
        if not toe.is_empty and toe.area > 0.002:
            _front(t, toe, "Stone", trim * 0.741, -0.012)
            _joints(t, toe, 1.047, 0.014, trim * 0.548, "column", 0.019)
    if u == "ashlar":
        _joints(t, solid, 0.569, 0.02, dye * 0.717)
        _joints(t, solid, 2.938, 0.014, dye * 0.818, "column", 0.006)
    elif u == "brick":
        _joints(t, solid, 0.117, 0.012, dye * 1.249)
    elif u in ("ribbon", "office", "flat"):
        _joints(t, solid, 1.454, 0.016, dye * 0.731, "column")
    elif u in ("mill", "sheet", "timber"):
        _joints(t, solid, 0.237 if u == "mill" else 0.156, 0.022, dye * 0.552, "column")
    # Limit the cornice to continuous clear space. Upper fragments retain
    # the actual geometry of the municipal roof.
    y = max(y0 + 0.051, min([op.bounds[1] for op in s.openings], default=y0 + 1.0) - 0.041)
    if y > y0 + 0.234 and poly.covers(shapely.box(x0 + 0.035, y0 + 0.014, x1 - 0.035, y0 + 0.217)):
        t.rect("Metal", x, -0.114, -y0 - 0.061, w + 0.023, 0.241, 0.109, trim * 0.732)
        t.rect("Trim", x, -0.084, -y0 - 0.144, w, 0.212, 0.086, s.trim)
        if u in ("villa", "ashlar", "stucco"):
            t.rect("Stone", x, -0.07, -y0 - 0.209, w - 0.006, 0.157, 0.049, trim * 0.894)
    # Horizontal sill courses run within clear spans between observed rows.
    if u in ("ashlar", "villa", "ribbon", "office", "brick", "stucco"):
        occupied = sorted((o.bounds[1], o.bounds[3]) for o in s.openings)
        end = s.datum
        for j, (a, b) in enumerate(occupied):
            end = b if j == 0 else max(end, b)
            if j + 1 == len(occupied) or occupied[j + 1][0] - end < 0.69:
                continue
            at = end + 0.354
            if not poly.covers(shapely.box(x0 + 0.012, at - 0.097, x1 - 0.012, at + 0.091)):
                continue
            if u in ("ashlar", "villa", "brick"):
                t.rect("Stone", x, -0.066, -at, w - 0.013, 0.181, 0.117, s.trim)
                t.rect("Trim", x, -0.126, -at + 0.074, w - 0.009, 0.228, 0.043, trim * 1.116)
            else:
                t.rect("Trim", x, -0.023, -at, w - 0.019, 0.063, 0.07, trim * 0.936)


def _recess(t, x, z, w, h, s):
    # Four explicit sides instead of a pane floating in front of an image.
    x0, x1 = x - 0.5 * w, x + 0.5 * w
    z0, z1 = z - 0.5 * h, z + 0.5 * h
    y = 0.274
    stone = colour(s.trim)
    t.panel("Stone", (x0, 0.0, z0), (x0, y, z0), (x0, y, z1), (x0, 0.0, z1), stone * 0.784)
    t.panel("Stone", (x1, 0.0, z1), (x1, y, z1), (x1, y, z0), (x1, 0.0, z0), stone * 0.784)
    t.panel("Trim", (x0, 0.0, z1), (x0, y, z1), (x1, y, z1), (x1, 0.0, z1), stone * 0.715)
    t.panel("Stone", (x0, 0.0, z0), (x1, 0.0, z0), (x1, y, z0), (x0, y, z0), stone * 0.954)


def _optics(ops, pixels, observed, step):
    values = []
    for op in ops:
        x0 = int((op.x - 0.372 * op.width) / step)
        x1 = int((op.x + 0.372 * op.width) / step) + 1
        y0 = int((op.y - 0.359 * op.height) / step)
        y1 = int((op.y + 0.359 * op.height) / step) + 1
        a = pixels[y0:y1, x0:x1][observed[y0:y1, x0:x1]]
        if len(a):
            lo, hi = np.percentile(a, [28, 77], axis=0)
            values.append([*lo, np.mean(hi)])
        else:
            values.append([69.0, 79.0, 81.0, 77.0])
    v = np.array(values) / 255.0
    light = np.clip(0.608 + 0.829 * v[:, 3], 0.59, 1.39)
    sampled = np.minimum(0.155, 0.621 * v[:, :3] ** 2)
    glass = sampled * [0.26, 0.325, 0.352] + colour("29434b") * 0.58 * light[:, None]
    return glass, light


def _fanlight(t, x, z, width, height, study):
    """Segmental brick heads inside a rectangular survey envelope."""
    r = width * 0.5
    crown = z + height * 0.5 - 0.036
    rise = min(0.26 * height, 0.291 * width)
    radius = (rise * rise + r * r) / (2.0 * rise)
    half = np.arcsin(r / radius)
    theta = np.linspace(-half, half, 21)
    xz = np.array([np.sin(theta), np.cos(theta)]).T
    centre = np.array([x, crown - radius])
    arch = centre + radius * xz
    # The brickwork covers the spandrels, the existing geometric jamb
    # remains visible through the arch instead of being cut away twice.
    poly = np.vstack((arch, [x + r, crown + 0.086], [x - r, crown + 0.086]))
    _front(t, shapely.Polygon(poly * [1.0, -1.0]), "Tile", study.paint, -0.018)
    t.curve("Iron", np.c_[arch[:, 0], np.full(len(arch), 0.071), arch[:, 1]], 0.042, study.frame)
    for j in range(len(theta) - 1):
        margin = 0.004 / radius
        a, b = theta[j] + margin, theta[j + 1] - margin
        u = np.array([[np.sin(a), np.cos(a)], [np.sin(b), np.cos(b)]])
        inner, outer = (centre + u * (radius + k) for k in (0.0, 0.18))
        xy = np.vstack((inner, outer[::-1]))
        extrude(
            t, xy, -0.114 - (j % 2) * 0.011, 0.159, "Tile", colour(study.trim) * (0.723 + 0.061 * (j % 5))
        )


def _casements(t, s, ops, pixels, observed, step):
    x = np.array([q.x for q in ops])
    z = np.array([-q.y for q in ops])
    w, h, k = ops[0].width, ops[0].height, ops[0].kind
    plain = k in ("pair", "sash", "single", "shutters", "blind", "shade", "terrace", "vault")
    traditional = s.finish in ("ashlar", "brick", "villa")
    trim = colour(s.trim)
    glass, light = _optics(ops, pixels, observed, step)
    _recess(t, x, z, w, h, s)
    if k in ("grille", "panel", "gate"):
        t.rect("Metal", x, 0.169, z, w, 0.138, h, colour(s.frame) * 0.843)
        zs = between(spread(-h * 0.5, h * 0.5, 0.087 if k == "grille" else 0.211))
        t.rect(
            "Metal",
            x[:, None],
            0.088,
            z[:, None] + zs,
            w - 0.043,
            0.054,
            h / len(zs) * 0.762,
            colour(s.frame) * 1.314,
        )
        if k == "gate":
            t.rect("Glass", x, 0.035, z + 0.218 * h, w - 0.063, 0.094, 0.306 * h, "304049")
            t.rect(
                "Bright",
                x[:, None] + between(spread(-w / 2, w / 2, 0.926)),
                0.004,
                z + 0.218 * h if len(x) == 1 else z[:, None] + 0.218 * h,
                0.054,
                0.076,
                h * 0.324,
                "939899",
            )
        return
    rail = 0.0 if k in ("slot", "wide", "blind", "single", "loggia", "oriel") or h < 1.476 else 0.723
    qty = {
        "single": 0,
        "slot": 0,
        "pair": 1,
        "shutters": 1,
        "wide": max(1, round(w / 1.12) - 1),
        "factory": max(2, round(w / 0.793) - 1),
        "portal": 1,
        "porch": 1,
    }.get(k, max(1, round(w / 1.128) - 1))
    if k == "oriel":
        t.rect("Wall", x, -0.321, z, w, 0.81, h, s.trim)
        t.rect("Trim", x, -0.362, z - 0.513 * h, w + 0.182, 0.943, 0.139, trim * 0.84)
        t.bay(
            x,
            -0.755,
            z,
            w - 0.055,
            h - 0.119,
            glass=glass,
            mullions=qty,
            trim=s.frame,
            rail=0.0,
            sill=False,
        )
        for side in (-1, 1):
            t.rect("Glass", x + side * w * 0.5, -0.326, z, 0.046, 0.509, h - 0.429, "2a4551")
        return
    base = 0.265
    t.bay(
        x,
        base,
        z,
        w + 0.004,
        h + 0.003,
        glass=glass,
        trim=s.frame,
        mullions=qty,
        rail=rail,
        sill=False,
        depth=0.168,
        bar=0.058 if w > 1.3 else 0.046,
    )
    if k == "factory":
        if s.finish == "brick" and h > w:
            for cx, cz in zip(x, z):
                _fanlight(t, cx, cz, w, h, s)
        lines = between(spread(-h * 0.48, h * 0.48, 0.773))
        t.rect("Metal", x[:, None], 0.136, z[:, None] + lines, w, 0.083, 0.045, s.frame)
    if plain and h > 1.03 and w > 0.641:
        # Recessed glass and drapery are distinct surfaces. Keep fabrics
        # behind the metal frame even at a grazing view.
        for side in (-1, 1):
            band = 0.13 + 0.084 * ((np.rint((x + z) * 8.0) % 4) / 3.0)
            tone = trim[None] * np.clip((light - 0.329) * 0.934, 0.127, 0.73)[:, None]
            dx = side * w * (0.434 - 0.5 * band)
            t.rect("Shade", x + dx, 0.189, z, w * band, 0.019, h - 0.158, tone)
            t.rect("Shade", x + dx + side * w * 0.023, 0.173, z, w * 0.018, 0.023, h - 0.183, tone * 0.58)
        t.panel(
            "Glazing",
            (x - w * 0.438, 0.164, z - h * 0.448),
            (x + w * 0.438, 0.164, z - h * 0.448),
            (x + w * 0.438, 0.164, z + h * 0.448),
            (x - w * 0.438, 0.164, z + h * 0.448),
            "a1b6b4",
        )
    if k not in ("portal", "porch", "display", "slot", "loggia"):
        t.rect("Stone", x, -0.041, z - h / 2 - 0.042, w + 0.152, 0.301, 0.086, trim * 0.862)
    if traditional and plain:
        t.rect("Trim", x, -0.056, z + h / 2 + 0.061, w + 0.263, 0.143, 0.128, s.trim)
        t.rect("Stone", x, -0.093, z + h / 2 + 0.143, w + 0.353, 0.213, 0.049, trim * 1.062)
        for side in (-1, 1):
            t.rect("Trim", x + side * (w / 2 + 0.049), -0.028, z, 0.096, 0.087, h + 0.089, trim * 0.959)
        if k == "vault":
            for cx, cz in zip(x, z):
                gable(t, cx, -0.168, cz + h / 2 + 0.144, w + 0.379, 0.43)
    if k == "shutters":
        width = min(w * 0.462, 0.762)
        dz = between(spread(-h / 2 + 0.063, h / 2 - 0.063, 0.104))
        for side in (-1, 1):
            mid = x + side * (w / 2 + width * 0.5 + 0.087)
            t.rect("Trim", mid, -0.087, z, width, 0.085, h, "466556")
            t.rect(
                "Trim",
                mid[:, None],
                -0.137,
                z[:, None] + dz,
                width - 0.077,
                0.026,
                h / len(dz) * 0.63,
                "6b8374",
            )
    if k in ("portal", "porch", "display"):
        t.rect("Iron", x, -0.024, z + h / 2 + 0.101, w + 0.22, 0.235, 0.202, s.frame)
        for sign in (-1, 1):
            t.rect("Trim", x + sign * (w / 2 + 0.09), -0.04, z, 0.181, 0.173, h + 0.23, s.trim)
        if k != "display":
            for sign in (-1, 1):
                t.stroke(
                    "Bright",
                    (x + sign * 0.119, 0.059, z - 0.608),
                    (x + sign * 0.119, 0.059, z + 0.187),
                    0.021,
                    "aa9867",
                    6,
                )
            # Carry raised sills back to the estimated ground line.
            # Only shallow entrance steps are suggested at this scale.
            for op in ops:
                edge = op.y + h / 2
                rise = max(0.054, s.datum - edge)
                t.rect(
                    "Stone",
                    op.x,
                    -0.183,
                    -edge - 0.5 * rise - 0.221,
                    w + 0.273,
                    0.772,
                    rise + 0.419,
                    trim * 0.691,
                )
                t.rect("Stone", op.x, -0.194, -edge - 0.011, w + 0.369, 0.854, 0.107, trim * 0.867)
                runs = min(3, max(0, round(rise / 0.155) - 1))
                for j in range(1, runs + 1):
                    hi = rise * (1 - j / (runs + 1))
                    t.rect(
                        "Stone",
                        op.x,
                        -0.504 - 0.258 * (j - 0.5),
                        -s.datum + 0.5 * hi - 0.208,
                        w + 0.299,
                        0.263,
                        hi + 0.413,
                        trim * 0.76,
                    )
                    t.rect(
                        "Trim",
                        op.x,
                        -0.558 - 0.258 * (j - 0.5),
                        -s.datum + hi - 0.018,
                        w + 0.336,
                        0.334,
                        0.041,
                        trim * 0.91,
                    )
        if k == "porch":
            t.rect("Metal", x, -0.746, z + h / 2 + 0.117, w + 0.739, 1.802, 0.104, "495556")
            t.rect("Trim", x, -1.639, z + h / 2 + 0.136, w + 0.766, 0.085, 0.133, "978b76")
            for side in (-1, 1):
                xx = x + side * w * 0.459
                t.stroke(
                    "Metal",
                    (xx, -0.063, z + h / 2 + 0.679),
                    (xx, -1.376, z + h / 2 + 0.199),
                    0.024,
                    s.frame,
                    6,
                )
    if k in ("terrace", "loggia"):
        for cx, cz in zip(x, z):
            t.balcony(
                cx,
                0.061,
                cz - h / 2 - 0.092,
                w + 0.772,
                1.222,
                wrought=traditional,
                tint=s.frame,
                stone=s.trim,
            )
    if k == "shade":
        for cx, cz in zip(x, z):
            t.blind(
                cx, -0.054, cz + h / 2, w + 0.102, h, drop=0.77, depth=0.641, first=s.trim, edge=0.123
            )
    if k == "blind":
        positions = between(spread(-h * 0.5, h * 0.5, 0.126))
        t.rect(
            "Shade",
            x[:, None],
            0.072,
            z[:, None] + positions,
            w - 0.081,
            0.018,
            h / len(positions) * 0.923,
            s.trim,
        )
        t.rect("Metal", x, 0.047, z + h * 0.5 - 0.033, w - 0.071, 0.066, 0.073, s.frame)


def carve(t, s, polygon, cuts, pixels, observed, step, *, prisms=None):
    from .oriels import facing

    _field(t, s, polygon, cuts)
    kinds = defaultdict(list)
    measured = defaultdict(list)
    for i, op in enumerate(s.openings):
        if prisms and i in prisms:
            measured[prisms[i]].append(op)
        else:
            kinds[op.kind, op.width, op.height].append(op)
    for shape, ops in measured.items():
        glass, _ = _optics(ops, pixels, observed, step)
        facing(t, s, shape, ops, glass)
    for ops in kinds.values():
        _casements(t, s, ops, pixels, observed, step)
