"""Bind surveyed secondary volumes to the correct opening on the host wall.

Some EO03 solids are measured projecting bays on the same EGID, in
separate GLB blocks. Others are unrelated structures, including overhangs.
Only bind a co-oriented rectangular volume abutting this wall and containing
one or more complete, pre-registered oriel openings. The original body is
retained. Applied glazing and trim sit outside its real front face.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Projection:
    key: str
    left: float
    right: float
    top: float
    bottom: float
    depth: float

    def accepts(self, opening):
        a, b, c, d = opening.bounds
        return self.left < a < c < self.right and self.top < b < d < self.bottom

    def receipt(self, indices):
        return dict(
            part=self.key,
            cuts=indices,
            extent_m=[round(float(v), 5) for v in (self.left, self.top, self.right, self.bottom)],
            projection_m=round(float(self.depth), 5),
        )


def projected(frame, key, coords):
    local = frame.local(coords) * np.array([1.0, 1.0, -1.0])
    lo, hi = local.min(0), local.max(0)
    # Allow centimetric noise in an imported planar outline. This is a
    # topology test for a cuboid, not an absolute accuracy claim.
    if abs(hi[1]) > 0.035 or lo[1] > -0.248 or np.min(hi - lo) < 0.2:
        return None
    if np.max(np.minimum(np.abs(local - lo), np.abs(hi - local))) > 0.035:
        return None
    corners = np.unique(local > (lo + hi) * 0.5, axis=0)
    if len(corners) != 8:
        return None
    return Projection(key, lo[0], hi[0], lo[2], hi[2], -lo[1])


class Attachments:
    def __init__(self, inventory):
        self.by_egid = defaultdict(list)
        for item in inventory:
            if item.egid and item.category == "EO03" and item.walls:
                self.by_egid[item.egid].append((item.key, np.vstack([ring[0] for ring in item.walls])))

    def resolve(self, study, frame):
        result = {}
        if not any(op.kind == "oriel" for op in study.openings):
            return result
        for key, coords in self.by_egid.get(study.egid, ()):
            shape = projected(frame, key, coords)
            if shape is None:
                continue
            for i, op in enumerate(study.openings):
                if op.kind != "oriel" or not shape.accepts(op):
                    continue
                if i in result:
                    raise ValueError("More than one surveyed volume occupies the oriel")
                result[i] = shape
        return result


def facing(t, s, projection, ops, glass):
    """Finish the actual prism from top to bottom, including both cheeks."""
    left, right = projection.left, projection.right
    top, bottom = -projection.top, -projection.bottom
    width = right - left
    x, depth = (left + right) * 0.5, projection.depth
    z, height = (top + bottom) * 0.5, top - bottom
    t.rect("Wall", x, -depth - 0.022, z, width + 0.033, 0.062, height, s.paint)
    for edge, delta in ((top, -1.0), (bottom, 1.0)):
        t.rect("Trim", x, -depth * 0.5, edge + 0.064 * delta, width + 0.245, depth + 0.292, 0.132, s.trim)
        t.rect(
            "Metal", x, -depth * 0.5, edge + 0.016 * delta, width + 0.309, depth + 0.349, 0.039, "766b55"
        )
    for side in (-1, 1):
        at = x + side * (width * 0.5)
        t.rect("Wall", at, -depth * 0.5, z, 0.054, depth, height, s.paint)
        t.rect("Stone", at, -depth - 0.045, z, 0.097, 0.145, height - 0.176, s.trim)
    for op, tint in zip(ops, glass, strict=True):
        level = -op.y
        t.bay(
            op.x,
            -depth - 0.056,
            level,
            op.width,
            op.height,
            trim=s.frame,
            glass=tint,
            mullions=max(1, round(op.width / 0.816) - 1),
            bar=0.063,
            sill=False,
            rail=0.767,
            depth=0.101,
        )
        t.rect(
            "Stone",
            x,
            -depth * 0.5,
            level - op.height * 0.5 - 0.045,
            width + 0.184,
            depth + 0.337,
            0.105,
            s.trim,
        )
        t.rect(
            "Bright",
            x,
            -depth - 0.189,
            level - op.height * 0.5 - 0.014,
            width + 0.221,
            0.047,
            0.035,
            "a88d62",
        )
        for side in (-1, 1):
            root = x + side * (width * 0.5 + 0.035)
            wall = t.move(root, -depth * 0.5, 0, side * 90)
            wall.bay(
                0.0,
                -0.003,
                level,
                depth * 0.702,
                op.height,
                trim=s.frame,
                glass=tint,
                mullions=0,
                bar=0.056,
                sill=False,
                rail=0.767,
                depth=0.084,
            )
