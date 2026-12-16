"""A co-located building transect. Heights are local metres above city origin.

Only the last column describes the shipped model. A topmost triangle in a
photo mesh is not necessarily part of the building. Do not fill a gap in
one source using another source, even at the end of a courtyard.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import math
import re

import numpy as np


SCHEMA = "roadworld.roof-profiles.v1"
COLUMNS = "s x y solid aerial return return_dx return_dy model".split()
SIZE = 512
ACCURACY = 1e-6
STEP = 0.25
RADIUS = 0.4
NAME = "buildings/roof-profiles.bin"
POINT = re.compile(r"swisssurface3d_2024_[0-9]{4}-[0-9]{4}_[a-zA-Z0-9_.-]+\.(laz|zip)")
DIGEST = re.compile("[0-9a-f]{64}")
COVERAGE = "solid aerial return model paired common".split()


def counts(rows):
    a, b, c, d = np.isfinite(rows[:, [3, 4, 5, 8]]).T
    return [int(u.sum()) for u in (a, b, c, d, b & d, a & b & c & d)]


def _position(xy, row):
    if not isinstance(xy, list) or len(xy) != 2:
        return False
    a, b = row["bounds_m"]
    return all(
        type(q) in (int, float) and math.isfinite(q) and a[i] - 0.015 <= q <= b[i] + 0.015
        for i, q in enumerate(xy)
    )


def validate(header, buildings):
    """Check the small catalogue without fetching image or profile assets."""
    if not (
        header["schema"] == SCHEMA
        and header["columns"] == COLUMNS
        and header["coverage"] == COVERAGE
        and header["key"] == NAME
        and header["encoding"] == "float64-le"
        and header["step_m"] == STEP
        and header["radius_m"] == RADIUS
        and header["mesh_level"] == 14
        and header["classification"] == 6
        and type(header["rows"]) is int
        and 2 <= header["rows"] <= 900000
        and header["rows"] * len(COLUMNS) * 8 == header["bytes"]
        and isinstance(header["lines"], list)
        and isinstance(header["sources"], dict)
        and DIGEST.fullmatch(header["sha256"])
    ):
        raise ValueError("Invalid roof profile header")
    keys = header["sources"]
    if (
        not any(POINT.fullmatch(k) for k in keys)
        or "mesh" not in keys
        or not any(k.startswith("roof-") and k.endswith(".meta.json") for k in keys)
        or not all(isinstance(d, str) and DIGEST.fullmatch(d) for d in keys.values())
    ):
        raise ValueError("Invalid roof sources")
    lookup = {b["id"]: b for b in buildings}
    index = 0
    unique = set()
    principals = set()
    for line in header["lines"]:
        identity = line["id"]
        label = line["tag"]
        n = line["count"]
        feature = (identity, label)
        if not (
            identity in lookup
            and feature not in unique
            and isinstance(label, str)
            and re.fullmatch(r"span|section-[1-9][0-9]?", label)
            and type(n) is int
            and n >= 2
            and type(line["start"]) is int
            and line["start"] == index
            and _position(line["a"], lookup[identity])
            and _position(line["b"], lookup[identity])
            and isinstance(line["hits"], list)
            and len(line["hits"]) == len(COVERAGE)
            and all(type(v) is int and 0 <= v <= n for v in line["hits"])
            and type(line["multiple"]) is int
            and 0 <= line["multiple"] <= line["hits"][1]
        ):
            raise ValueError("Invalid roof profile link")
        a, b, c, d, matched, common = line["hits"]
        length = math.dist(line["a"], line["b"])
        at, delta = line["peak"]
        if not (
            length > 0
            and n == math.ceil(length / STEP) + 1
            and (
                (not matched and at is None and delta is None)
                or (
                    matched
                    and type(at) is int
                    and 0 <= at < n
                    and type(delta) in (int, float)
                    and math.isfinite(delta)
                )
            )
            and max(0, d + b - n) <= matched <= min(b, d)
            and max(0, a + c + matched - 2 * n) <= common <= min(a, c, matched)
        ):
            raise ValueError("Inconsistent roof profile extent or coverage")
        if label == "span":
            principals.add(identity)
        unique.add(feature)
        index += n
    if index != header["rows"] or principals != set(lookup):
        raise ValueError("Incomplete roof profiles")


def unpack(header, buildings, raw):
    validate(header, buildings)
    if len(raw) != header["bytes"] or sha256(raw).hexdigest() != header["sha256"]:
        raise ValueError("Changed roof samples")
    data = np.frombuffer(raw, "<f8").reshape(header["rows"], len(COLUMNS))
    if not np.all(np.isfinite(data[:, :3])) or np.isinf(data).any():
        raise ValueError("Invalid coordinates in roof profile")
    lidar = np.isfinite(data[:, 5:8])
    if not (lidar[:, 0] == lidar[:, 1]).all() or not (lidar[:, 0] == lidar[:, 2]).all():
        raise ValueError("Missing return location")
    if np.any(np.hypot(data[:, 6], data[:, 7]) > RADIUS + 1e-8):
        raise ValueError("Return outside search radius")
    for row in header["lines"]:
        n = row["count"]
        part = data[row["start"] : row["start"] + n]
        xy = np.linspace(row["a"], row["b"], n)
        s = np.linspace(0.0, math.dist(row["a"], row["b"]), n)
        if not np.allclose(xy, part[:, 1:3], atol=1e-8, rtol=0.0) or not np.allclose(
            s, part[:, 0], atol=1e-8, rtol=0.0
        ):
            raise ValueError("Changed roof transect coordinates")
        if counts(part) != row["hits"] or peak(part) != row["peak"]:
            raise ValueError("Roof coverage does not match source samples")
    return data


def report(header, data):
    """The optional manual cuts never inflate automatic observation counts."""
    summary = Counter()
    keep = np.zeros(len(data), dtype=bool)
    for row in header["lines"]:
        if row["tag"] != "span":
            continue
        keep[row["start"] : row["start"] + row["count"]] = True
        summary.update(dict(zip(COVERAGE, row["hits"])))
    automatic = data[keep]
    note = dict(
        automatic_points=len(automatic), extra_points=len(data) - len(automatic), hits=dict(summary)
    )
    for name, j in (("model_minus_aerial", 8), ("solid_minus_aerial", 3)):
        yes = np.isfinite(automatic[:, [j, 4]]).all(axis=1)
        residual = automatic[yes, j] - automatic[yes, 4]
        note[name] = {"n": len(residual)}
        if len(residual):
            note[name].update(
                mean_m=float(residual.mean()),
                median_abs_m=float(np.median(abs(residual))),
                p95_abs_m=float(np.percentile(abs(residual), 95)),
                max_abs_m=float(abs(residual).max()),
            )
    return note


def peak(rows):
    delta = rows[:, 8] - rows[:, 4]
    if not np.isfinite(delta).any():
        return [None, None]
    i = int(np.nanargmax(abs(delta)))
    return [i, round(float(delta[i]), 6)]


def validate_views(header, items, add):
    """A unique image pair for each solid. All views use a north-up square."""
    references = header["plates"]
    records = {row["id"]: row for row in items}
    if not isinstance(references, list) or len(references) != len(records):
        raise ValueError("Missing building views")
    for plate in references:
        gid = plate["id"]
        if gid not in records or plate["key"] != "buildings/sky-" + gid + ".jpg":
            raise ValueError("Roof view assigned to a different solid")
        record = records.pop(gid)
        a, b = np.array(record["bounds_m"])[:, :2]
        region = plate["region"]
        if (
            not isinstance(region, list)
            or len(region) != 3
            or not all(type(q) in (int, float) and math.isfinite(q) for q in region)
            or not 1.0 <= region[2] <= 10000.0
            or not isinstance(plate["sha256"], str)
            or not DIGEST.fullmatch(plate["sha256"])
            or type(plate["valid"]) is not int
            or not 0 <= plate["valid"] <= SIZE * SIZE
            or type(plate["bytes"]) is not int
            or not 0 < plate["bytes"] <= 8000000
        ):
            raise ValueError("Invalid roof photograph")
        lo, side = np.array(region[:2]), region[2]
        xy = np.array([p for poly in record["footprint_m"] for p in poly[0]])
        expected = max(0.075 * SIZE, np.ptp(xy, axis=0).max() * 1.32 + 6.2)
        if not (
            math.isclose(expected, side, abs_tol=0.001)
            and np.allclose(lo + side / 2, (xy.min(0) + xy.max(0)) / 2, atol=0.001, rtol=0)
            and np.all(lo <= b)
            and np.all(lo + side >= a)
        ):
            raise ValueError("Incorrect aerial origin or scale")
        add(plate, ".jpg")
    record = header["crossings"]
    if not (
        header["size"] == SIZE
        and record["encoding"] == "uint32-prefix-float64-le"
        and record["key"] == "buildings/roof-crossings.bin"
        and record["merge_m"] == ACCURACY
        and type(record["entries"]) is int
        and isinstance(record["sha256"], str)
        and DIGEST.fullmatch(record["sha256"])
        and 0 <= record["entries"] <= 7000000
        and record["bytes"] == (header["rows"] + 1) * 4 + record["entries"] * 8
    ):
        raise ValueError("Invalid intersection index")
    add(record, ".bin")


def stack(header, field, raw):
    desc = header["crossings"]
    if len(raw) != desc["bytes"] or sha256(raw).hexdigest() != desc["sha256"]:
        raise ValueError("Changed roof intersections")
    prefix = np.frombuffer(raw, "<u4", count=len(field) + 1).astype(np.int64)
    freq = np.diff(prefix)
    values = np.frombuffer(raw, "<f8", offset=4 * len(prefix))
    if prefix[0] or prefix[-1] != len(values) or np.any(freq < 0) or not np.isfinite(values).all():
        raise ValueError("Invalid ray offsets or heights")
    ok = freq > 0
    if not np.array_equal(ok, np.isfinite(field[:, 4])) or not np.array_equal(
        values[prefix[:-1][ok]], field[ok, 4]
    ):
        raise ValueError("Top crossing differs from the retained aerial observation")
    same = np.ones(max(0, len(values) - 1), dtype=bool)
    if len(values):
        same[prefix[1:][ok][:-1] - 1] = False
        if (np.diff(values)[same] >= -ACCURACY).any():
            raise ValueError("Non-descending or duplicate intersections")
    for line in header["lines"]:
        n = freq[line["start"] : line["start"] + line["count"]]
        if line["multiple"] != int((n > 1).sum()):
            raise ValueError("Changed profile intersection count")
    return freq, values
