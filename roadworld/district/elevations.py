"""Validate optional, paired orthographic elevations without opening image data.

The authenticated catalogue binds both images and the exact building block.
The heavier check of pixel masks and two input registers runs at compile time
and via tools.verify_district. The web server never imports GIS or Blender.
"""

from __future__ import annotations

from math import dist
import re

from .package import DIGEST, _number, _vector
from .drawings import validate as check_drawing


SCHEMA = "roadworld.elevation-projection.v1"
KEY = re.compile("[a-zA-Z0-9-]{1,132}")
GROUPS = ("projection", "illustration")


def _grid(g, scale):
    w, h = g["size"]
    x, y = g["right"], g["up"]
    if (
        not _vector(g["corner_m"], 3)
        or not _vector(x, 3)
        or not _vector(y, 3)
        or max(
            abs(sum(a * b for a, b in zip(c, d)) - t) for c, d, t in ((x, x, 1.0), (y, y, 1.0), (x, y, 0.0))
        )
        > 1e-6
        or type(w) is not int
        or type(h) is not int
        or min(w, h) < 1
        or max(w, h) * scale > 8192
        or not _number(g["spacing_m"])
        or not 0 < g["spacing_m"] < 10
        or not _vector(g["depth_m"], 2)
        or not -200 < g["depth_m"][0] < g["depth_m"][1] < 200
    ):
        raise ValueError("Invalid metric elevation grid")
    return w * h


def _pose(pose):
    if (
        not _vector(pose["eye"], 3)
        or not _vector(pose["target"], 3)
        or dist(pose["eye"], pose["target"]) < 0.1
        or not _number(pose["lens"])
        or pose["lens"] <= 0
    ):
        raise ValueError("Invalid street visit")


def _framing(info):
    _pose(info["initial"])
    for key in ("original", "selected"):
        samples = [info[name] for name in (key + "_clear", key + "_in_frame", "grid_samples")]
        a, b, c = samples
        if any(type(v) is not int for v in samples) or c <= 0 or not 0 <= a <= b <= c:
            raise ValueError("Invalid street framing samples")
    if "detail" in info:
        crop = info["detail"]
        _pose(crop["visit"])
        if (
            not _vector(crop["size_m"], 2)
            or min(crop["size_m"]) <= 0
            or type(crop["clear"]) is not int
            or type(crop["grid_samples"]) is not int
            or not 0 < crop["clear"] <= crop["grid_samples"]
        ):
            raise ValueError("Invalid detail camera")


def validate_book(doc, add):
    book = doc["elevations"]
    render = book["render"]
    scale = render["scale"]
    rows = book["items"]
    if (
        book["schema"] != SCHEMA
        or book["shared_source"] is not True
        or book["method"] != "municipal-mesh"
        or not _vector(book["origin"], 3)
        or book["origin"] != doc["origin"]
        or render["camera"] != "orthographic"
        or render["domain"] != "building block"
        or not isinstance(render["engine"], str)
        or not render["engine"].strip()
        or type(scale) is not int
        or not 1 <= scale <= 4
        or type(render["samples"]) is not int
        or not 1 <= render["samples"] <= 4096
        or not _number(render["altitude_deg"])
        or not -90 <= render["altitude_deg"] <= 90
        or not isinstance(rows, list)
        or not rows
    ):
        raise ValueError("Invalid elevation book or coordinate frame")
    for k in ("register", "models"):
        if book[k]["key"] != f"elevations/{k}.json":
            raise ValueError("Unexpected elevation register")
        add(book[k], ".json")
    blocks = {b["key"]: b["sha256"] for b in doc["layers"]["buildings"]}
    used = set()
    previous = 0.0
    for row in rows:
        key = row["id"]
        if (
            not isinstance(key, str)
            or not KEY.fullmatch(key)
            or key in used
            or row["modelled"] is not True
            or any(not isinstance(row[k], str) or not row[k].strip() for k in ("gid", "address", "profile"))
            or type(row["egid"]) is not int
            or row["egid"] <= 0
            or not _number(row["station_m"])
            or not previous <= row["station_m"] <= doc["meta"]["survey_length_m"]
            or not _number(row["width_m"])
            or row["width_m"] <= 0
            or row["block_key"] not in blocks
            or row["block_sha256"] != blocks[row["block_key"]]
            or not DIGEST.fullmatch(row["pixel_sha256"])
        ):
            raise ValueError("Invalid or stale building registration")
        used.add(key)
        previous = row["station_m"]
        if (
            type(row["samples"]) is not int
            or row["samples"] != _grid(row["grid"], scale)
            or type(row["occupied"]) is not int
            or not 0 < row["occupied"] <= row["samples"]
            or not _vector(row["corner_error_px"], 4)
            or any(not 0 <= v <= 0.01 for v in row["corner_error_px"])
            or not _number(row["sun_deg"])
            or not 0 <= row["sun_deg"] <= 360
        ):
            raise ValueError("Invalid elevation projection")
        check_drawing(row)
        _pose(row["visit"])
        if "framing" in row:
            _framing(row["framing"])
        if row["projection"]["sha256"] == row["illustration"]["sha256"]:
            raise ValueError("Missing distinct illustration")
        for kind in GROUPS:
            image = row[kind]
            if image["key"] != f"elevations/{key}-{kind}.png":
                raise ValueError("Unbound elevation image")
            add(image, ".png")
