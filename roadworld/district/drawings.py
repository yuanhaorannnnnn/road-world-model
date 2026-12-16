"""Verify optional authored opening geometry in the survey image frame."""

from __future__ import annotations
from hashlib import sha256
from math import ceil
import json

import numpy as np

from .package import _number


SCHEMA = "roadworld.reveals.v1"
KINDS = frozenset(
    (
        "sash",
        "single",
        "pair",
        "wide",
        "gate",
        "display",
        "portal",
        "porch",
        "shade",
        "blind",
        "oriel",
        "shutters",
        "terrace",
        "panel",
        "grille",
        "loggia",
        "vault",
        "factory",
        "slot",
    )
)


def signature(grid, patch):
    # Bind the exact observed RGBA image to the metric frame. Round only
    # frame coefficients, as in the persisted survey drawing coordinates.
    chart = {k: np.asarray(a, dtype=float).round(6).tolist() for k, a in grid.items()}
    wire = json.dumps([chart, patch], sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return sha256(wire).hexdigest()


def pixels_in_box(x, y, w, h, step):
    """Half-open intervals. A texel belongs iff its centre is in the cut."""
    return tuple(ceil(v / step - 0.5) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2))


def validate(row, mask=None):
    note = row.get("details")
    if row.get("profile") != "drawing":
        if isinstance(note, dict) and "cuts" in note:
            raise ValueError("Unregistered window coordinates")
        return 0
    grid = row["grid"]
    width, height = grid["size"]
    step = grid["spacing_m"]
    if (
        not isinstance(note, dict)
        or note.get("plan") != SCHEMA
        or signature(grid, row["pixel_sha256"]) != note.get("grid_sha256")
        or type(note.get("wall")) is not int
        or note["wall"] < 0
        or not all(_number(note.get(k)) for k in ("gross_m2", "solid_m2", "down_m"))
        or not 0 < note["solid_m2"] <= note["gross_m2"] <= width * height * step * step + 0.00001
        or not 0 < note["down_m"]
        or not _number(row.get("grade_in_grid_m"))
        or not _number(note.get("ground_below_image_m", 0.0))
        or abs(max(0.0, note["down_m"] - height * step) - note.get("ground_below_image_m", 0.0)) > 0.000002
        or abs(height * step - note["down_m"] - row["grade_in_grid_m"]) > 0.000002
        or not isinstance(note.get("cuts"), list)
        or len(note["cuts"]) > 512
    ):
        raise ValueError("Unbound or stale opening drawing")
    previous = []
    area = 0.0
    for aperture in note["cuts"]:
        if (
            not isinstance(aperture, list)
            or len(aperture) != 7
            or not all(_number(q) for q in aperture[:4])
        ):
            raise ValueError("Invalid opening")
        x, y, w, h, kind, count, n = aperture
        if (
            not isinstance(kind, str)
            or kind not in KINDS
            or min(w, h) <= 0.24
            or x - w / 2 < 0
            or x + w / 2 > width * step
            or y - h / 2 < 0
            or y + h / 2 > height * step
            or type(count) is not int
            or type(n) is not int
            or not 0 <= count <= n
            or n < 1
        ):
            raise ValueError("Opening lies outside its frame")
        if any(
            abs(x - a) < (w + c) / 2 + 0.018 and abs(y - b) < (h + d) / 2 + 0.018 for a, b, c, d in previous
        ):
            raise ValueError("Drawing contains overlapping openings")
        left, top, right, bottom = pixels_in_box(x, y, w, h, step)
        if (right - left) * (bottom - top) != n or (
            mask is not None and int(mask[top:bottom, left:right].sum()) != count
        ):
            raise ValueError("Opening coverage changed")
        previous.append((x, y, w, h))
        area += w * h
    if abs(note["gross_m2"] - note["solid_m2"] - area) > 0.000003:
        raise ValueError("Wrong wall area after cutting")
    _validate_bays(note)
    return len(previous)


def _validate_bays(note):
    linked = set()
    parts = set()
    bays = note.get("measured_bays", [])
    if not isinstance(bays, list) or len(bays) > len(note["cuts"]):
        raise ValueError("Invalid associated projecting volumes")
    for bay in bays:
        if (
            not isinstance(bay, dict)
            or not isinstance(bay.get("part"), str)
            or not bay["part"]
            or bay["part"] in parts
            or not _number(bay.get("projection_m"))
            or bay["projection_m"] <= 0
            or not isinstance(bay.get("extent_m"), list)
            or len(bay["extent_m"]) != 4
            or not all(_number(v) for v in bay["extent_m"])
            or not isinstance(bay.get("cuts"), list)
            or not bay["cuts"]
        ):
            raise ValueError("Invalid measured oriel")
        parts.add(bay["part"])
        left, top, right, bottom = bay["extent_m"]
        for i in bay["cuts"]:
            if type(i) is not int or not 0 <= i < len(note["cuts"]) or i in linked:
                raise ValueError("Orphan or duplicated projecting window")
            linked.add(i)
            x, y, w, h, kind, _, _ = note["cuts"][i]
            if kind != "oriel" or not (
                left < x - 0.5 * w < x + 0.5 * w < right and top < y - 0.5 * h < y + 0.5 * h < bottom
            ):
                raise ValueError("Opening extends past its surveyed projecting volume")
