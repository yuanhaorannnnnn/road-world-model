"""Rote Fabrik, Seestrasse 407. A change of roof, not a new footprint.

The municipal solid has a wide lower studio roof. The 2025 mesh instead
resolves a taller and narrower pair of studios, glazed ridges and photovoltaic
rows. Retain the source solid in the survey and build this interpretation
in the street layer. The studios are not an interior model.
"""

from __future__ import annotations
import math

import numpy as np

from .buildings import _rings
from .clinker import facing
from .construction import UP, colour, unit
from .fitout import drain
from .frontage import sampling_grid
from .joinery import Frame, between
from .mill_roof import trays
from .orders import archlight

KEY = "z45b11b2b00004592"
EGID = 2371928
DECK = 7.646
TOP = 13.684
X0, X1 = -16.793, -5.991
Y0, Y1 = 0.093, 25.934
LINTEL = 7.812


def bind(building, builder):
    """Recover the long Seestrasse wall and verify the connected volumes."""
    p = building.walls[38][0]
    corner = p[np.argmax(p[:, 1])].copy()
    corner[2] = p[:, 2].min() + 4.93
    far = p[np.argmin(p[:, 1])].copy()
    far[2] = corner[2]
    face = Frame(builder, corner, unit(far - corner))
    if not np.allclose(face.u, [0.44965, -0.89321, 0], atol=0.001):
        raise ValueError("Unexpected street alignment of the mill")
    limits = (
        (38, [0, 0, -4.93], [40.579, 0, 7.65]),
        (34, [-16.626, -0.467, -4.93], [-10.03, -0.463, 10.679]),
        (21, [-17.192, 25.872, -4.93], [-0.005, 25.893, 10.679]),
        (37, [-0.005, 25.824, -4.93], [40.598, 25.872, 7.651]),
    )
    for j, low, high in limits:
        q = face.local(building.walls[j][0])
        if not np.allclose([q.min(0), q.max(0)], [low, high], atol=0.013):
            raise ValueError(f"Unexpected geometry at the mill, wall {j}")
    return face


def _section(t, w, h, tag, details, profile="silk-mill", clip=(-2.45, 2.16)):
    step = 0.06 if w < 20 else 0.074
    return dict(
        address="Rote Fabrik · " + tag,
        profile=profile,
        origin_m=t.o.tolist(),
        authored=True,
        width_m=float(w),
        details=details,
        grid=sampling_grid(
            t.at(-0.15, 0, -0.22),
            t.u,
            t.z,
            math.ceil((w + 0.31) / step),
            math.ceil((h + 0.52) / step),
            step,
            clip,
        ),
    )


def _studio(t):
    width, length = X1 - X0, Y1 - Y0
    sign = [
        ("ROTE", width / 2, 3.849, 1.26, 1.394, 0.104),
        ("FABRIK", width / 2, 1.986, 1.26, 1.394, 0.104),
    ]
    # The light centres are read in four orthogonal projections of the 2025
    # city mesh. One bay is solid on the courtyard, two on the shed side.
    specs = (
        ("Seestrasse · Atelier", X0, Y0, 0, width, (), sign),
        ("Hof · Atelier", X0, Y1, -90, length, (2.926, 12.871, 17.875, 22.822), ()),
        ("Halle · Atelier", X1, Y0, 90, length, (2.869, 7.871, 22.894), ()),
        ("See · Atelier", X1, Y1, 180, width, (2.877,), ()),
    )
    sections = []
    for title, x, y, angle, w, offsets, inscription in specs:
        f = t.move(x, y, LINTEL, angle)
        cuts = [(u, z, 3.468, 1.679) for u in offsets for z in (0.987, 4.321)]
        if angle == 90:
            cuts.extend((15.458, z, 0.855, 0.441) for z in (1.254, 4.633))
        details = facing(f, w, TOP - LINTEL, cuts, inscription=inscription)
        details.update(type="2025 studio interpretation", floor_count=2, model_cap_m=TOP)
        for z, d, h, shade in (
            (0.004, 0.11, 0.069, "7b3b2e"),
            (TOP - LINTEL + 0.008, 0.159, 0.097, "b0ada2"),
        ):
            f.rect("Metal", w / 2, 0.008, z, w + 0.115, d, h, shade)
        f.rect("Metal", w / 2, 0.141, TOP - LINTEL - 0.094, w, 0.232, 0.265, "aea9a1")
        f.rect("Metal", w / 2, 0.106, TOP - LINTEL + 0.059, w + 0.041, 0.309, 0.045, "c1b7a9")
        f.rect(
            "Iron",
            np.arange(0.914, w - 0.481, 1.462),
            0.083,
            TOP - LINTEL + 0.089,
            0.015,
            0.299,
            0.019,
            "7e786e",
        )
        sections.append(_section(f, w, TOP - LINTEL, title, details, "clinker"))
    t.rect("Stone", (X0 + X1) / 2, (Y0 + Y1) / 2, TOP - 0.281, width, length, 0.149, "aaa199")
    t.rect(
        "Tile",
        (X0 + X1) / 2,
        (Y0 + Y1) / 2,
        (LINTEL + DECK) / 2,
        width,
        length,
        LINTEL - DECK + 0.015,
        "8c4133",
    )
    return sections


def _brick(t, w, h, n, *, sealed=False, doors=()):
    """Historic base. Sealed fields face the road. Return windows look into the courts."""
    count = int(round((h - 0.408) / 0.096))
    pitch = (h - 0.408) / count
    z = (np.arange(count) + 0.5) * pitch + 0.156
    tone = np.array([colour(c) for c in ("993c2b", "a8422c", "aa4431", "a94732", "a6442f")])
    t.rect(
        "Tile",
        w / 2,
        -0.038,
        z,
        w - 0.003,
        0.089,
        pitch - 0.009,
        tone[((np.arange(count) * 13 + 7) ^ np.arange(count)) % len(tone)],
    )
    t.rect("Stone", w / 2, -0.11, 0.035, w, 0.224, 0.452, "7b7169")
    lines = np.linspace(0.131, w - 0.131, n + 1)
    u = between(lines)
    span = (w - 0.262) / n
    t.rect("Tile", lines, -0.124, h * 0.5, 0.318, 0.297, h, "ad4c33")
    t.rect("Tile", lines, -0.147, h - 0.793, 0.566, 0.334, 0.632, "ac4b30")
    t.rect("Tile", lines, -0.194, h - 0.758, 0.455, 0.316, 0.151, "882e21")
    t.rect("Stone", w / 2, -0.162, h - 4.291, w, 0.333, 0.178, "ba9680")
    t.rect("Tile", w / 2, -0.164, h - 4.108, w, 0.389, 0.059, "69281f")
    t.rect("Tile", w / 2, -0.166, h - 0.153, w + 0.073, 0.445, 0.239, "a4422b")
    t.rect("Metal", w / 2, -0.174, h - 0.025, w + 0.178, 0.492, 0.067, "8d8c87")
    t.rect("Tile", np.arange(0.197, w - 0.1, 0.302), -0.168, h - 0.386, 0.181, 0.454, 0.255, "b55038")
    for j, x in enumerate(u):
        if sealed or j in doors:
            clear = span - 0.746
            # Recessed red infill. No transparent windows in the closed street panels.
            for low, high in ((0.339, h - 4.575), (h - 3.887, h - 0.842)):
                height = high - low
                t.rect("Tile", x, -0.081, (low + high) / 2, clear, 0.036, height, "883528")
                above = np.arange(low + 0.059, high - 0.012, 0.085)
                t.rect(
                    "Tile",
                    x,
                    -0.104,
                    above,
                    clear - 0.083,
                    0.018,
                    0.078,
                    tone[((np.arange(len(above)) + 7) * 3) % len(tone)] * 0.849,
                )
                t.rect("Tile", x, -0.166, [low, high], clear + 0.29, 0.177, 0.156, "b34e36")
                t.rect(
                    "Tile",
                    x + np.array([-0.5, 0.5]) * clear,
                    -0.146,
                    (low + high) / 2,
                    0.183,
                    0.16,
                    height,
                    "a7472c",
                )
            if j in doors:
                t.bay(
                    x,
                    -0.146,
                    1.496,
                    min(2.468, clear),
                    2.972,
                    mullions=1,
                    rail=0.805,
                    sill=False,
                    glass="422321",
                    trim="7e291f",
                )
                for side in (-1, 1):
                    t.rect("Metal", x + side * 0.128, -0.306, 1.21, 0.047, 0.057, 0.512, "69433a")
                t.rect("Metal", x, -0.401, 3.122, clear + 0.331, 0.596, 0.081, "765441")
        else:
            width = min(1.678, span - 0.683)
            archlight(t, x, -0.103, h - 3.827, h - 0.992, width, tint="332c2a", stone="b45338", bars=3)
            archlight(t, x, -0.103, 0.505, h - 4.76, width, tint="453132", stone="b04f33", bars=3)
        if j % 4 == 1:
            drain(t, x - span * 0.5, -0.361, h)
    return dict(type="Rote Fabrik B", spans=n, closed_fields=sealed, entrances=list(doors))


# Numerical positions are the street-survey registration on the original
# walls. No changes to those coordinates or to the ground triangles.
WALLS = {
    24: ("Innenhof", 8.457, 3.17, 3, False, ()),
    29: ("Westhof", 5.205, 3.60, 2, False, ()),
    32: ("Westtor", 5.841, 4.03, 2, False, ()),
    34: ("Nord", 6.596, 4.91, 2, True, ()),
    36: ("Hof", 10.03, 4.96, 3, True, ()),
    38: ("Seestrasse", 40.579, 4.93, 12, True, (2, 8)),
    40: ("Südost", 10.838, 4.79, 3, False, ()),
    41: ("Südflügel", 13.627, 3.27, 4, False, ()),
}


def fit_face(base, t, points, normal, first, width, grade):
    u = unit(np.cross(UP, normal))
    if u @ first < 0:
        u = -u
    bottom = points[np.argmin(points @ u)].copy()
    bottom[2] = points[:, 2].min() + grade
    w = np.ptp(points @ u)
    if abs(w - width) >= 0.012:
        raise ValueError("Mill wall changed width")
    return Frame(base, bottom, u), w, float(t.o[2] + DECK - bottom[2])


class SilkMill:
    def draw(self, building, base, proof):
        if building.key != KEY:
            return False
        if building.egid != EGID:
            raise ValueError("The register id for the studio no longer matches the solid")
        t = bind(building, base)
        entries = []
        # Original survey walls up to the adjoining hall's roof, retaining
        # all the measured corners, recesses, and the sloping city datum.
        for i, rings in enumerate(building.walls):
            if min(rings[0][:, 2]) >= t.o[2] + DECK - 0.01:
                continue
            lower = [r.copy() for r in rings]
            for ring in lower:
                ring[:, 2] = np.minimum(ring[:, 2], t.o[2] + DECK)
            plane = _rings(lower)
            if plane is None:
                raise ValueError("Unexpected mill wall after clipping")
            base.triangles("Tile", plane[-1], "823e30")
            if i not in WALLS:
                continue
            name, width, grade, n, closed, doors = WALLS[i]
            axis = -t.v if i in (24, 29, 32) else t.u if i in (34, 36, 38) else t.v
            f, w, h = fit_face(base, t, rings[0], plane[2], axis, width, grade)
            detail = _brick(f, w, h, n, sealed=closed, doors=doors)
            detail["wall"] = i
            entries.append(_section(f, w, h, name, detail))
        caps = 0
        for rings in building.roofs:
            face = _rings(rings)
            if face and face[3].area > 245:
                xyz = face[-1].copy()
                xyz[:, 2] = t.o[2] + DECK
                if face[2][2] < 0:
                    xyz = xyz.reshape(-1, 3, 3)[:, ::-1, :].reshape(-1, 3)
                base.triangles("Stone", xyz, "b5a99a")
                caps += 1
        if caps != 2 or len(entries) != len(WALLS):
            raise ValueError("Roof or walls do not match the registered mill")
        entries.extend(_studio(t))
        panels = trays(t, DECK, TOP - 0.2065)
        receipt = {
            "method": "studio-2025",
            "wall": 38,
            "origin_m": t.o.round(6).tolist(),
            "right": t.u.round(9).tolist(),
            "former_deck_m": 10.679,
            "parapet_m": TOP,
            "extent_m": [X0, Y0, X1, Y1],
            "module_count_model": panels,
            "ridges": 3,
        }
        proof["roof_interpretation"] = receipt
        for entry in entries:
            entry["details"]["roof"] = receipt
        proof["facades"] = entries
        return True
