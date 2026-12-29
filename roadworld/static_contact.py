"""Declarative static collision assets in the road coordinate frame."""
from dataclasses import dataclass
import json
import math

import numpy as np


@dataclass(frozen=True)
class Fixture:
    id: str
    kind: str
    position: tuple
    half_extents: tuple
    yaw: float


def contact_files(manifest):
    """v2 requires static assets. v1 readers must never silently drop them."""
    version = manifest["schema_version"]
    contact = manifest["contact"]
    if version == 1 and "static" not in contact:
        return set()
    spec = contact.get("static")
    if version != 2 or not isinstance(spec, dict) or set(spec) != {"shell", "boxes", "inactive_ids"}:
        raise ValueError("unsupported road package version or static contact descriptor")
    paths = (spec["shell"], spec["boxes"])
    if not all(isinstance(p, str) and p for p in paths) or len(set(paths + (contact["mesh"],))) != 3:
        raise ValueError("expected distinct static contact assets")
    return set(paths)


def _text(s):
    return isinstance(s, str) and s.isprintable() and bool(s.strip())


def _number(x):
    return type(x) in (int, float) and math.isfinite(x) and abs(x) < 1e30


def _vector(v):
    return isinstance(v, list) and len(v) == 3 and all(_number(x) for x in v)


def boxes(rows, inactive):
    if not isinstance(rows, list) or not isinstance(inactive, list) or not all(map(_text, inactive)):
        raise ValueError("expected arrays of boxes and inactive IDs")
    skip = set(inactive)
    seen = set()
    result = []
    for row in rows:
        if not isinstance(row, dict) or not _text(row.get("id")) or not _text(row.get("kind")):
            raise ValueError("expected fixture id and kind")
        key = row["id"]
        if (key in seen or not _vector(row.get("center_m")) or not _vector(row.get("size_m"))
                or min(row["size_m"]) <= 0 or not _number(row.get("yaw_rad"))):
            raise ValueError(f"duplicate or invalid fixture {key}")
        seen.add(key)
        if key not in skip:
            result.append(Fixture(key, row["kind"], tuple(row["center_m"]),
                                  tuple(x * .5 for x in row["size_m"]), row["yaw_rad"]))
    if not skip <= seen or len(skip) != len(inactive):
        raise ValueError("unknown or duplicate inactive fixture")
    return tuple(result)


def attach(package, spec, vertices, triangles):
    """Read files already bound by _check_road_files. Coverage remains road-only."""
    fixed = boxes(json.loads((package / spec["boxes"]).read_bytes()), spec["inactive_ids"])
    with np.load(package / spec["shell"], allow_pickle=False) as data:
        points, faces = data["vertices"], data["triangles"]
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind != "f"
            or not np.isfinite(points).all() or np.any(np.abs(points) >= 1e30)
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or not len(faces) or faces.min() < 0 or faces.max() >= len(points)
            or len(vertices) + len(points) > 2**32):
        raise ValueError("invalid static collision shell")
    return (np.vstack((vertices, points)),
            np.vstack((triangles, faces.astype("i8") + len(vertices))).astype("u4"), fixed)
