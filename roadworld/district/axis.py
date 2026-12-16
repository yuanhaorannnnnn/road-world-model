"""Auditable vertical samples along the supplied survey curves.

They do not define the driving route or extend its physics domain. In the
optional binary table NaN means unobserved. X, Y and all heights are local.
"""

from __future__ import annotations
import math
import numpy as np

SCHEMA = "roadworld.axis-sections.v1"
COLUMNS = "s x y ground fringe structures aerial contact".split()
STRIDE = 8 * len(COLUMNS)
STEP = 0.5


def _real(v):
    return type(v) in (int, float) and math.isfinite(v)


def validate(header, branches):
    if not (
        isinstance(header, dict)
        and header.get("schema") == SCHEMA
        and header.get("columns") == COLUMNS
        and header.get("step_m") == STEP
        and header.get("encoding") == "float64-le"
        and type(header.get("rows")) is int
        and type(header.get("bytes")) is int
        and header["rows"] * STRIDE == header["bytes"]
        and isinstance(branches, list)
        and branches
    ):
        raise ValueError("Invalid survey sample table")
    expected, names = 0, set()
    for branch in branches:
        if not isinstance(branch, dict):
            raise ValueError("Expected survey branch")
        length = branch.get("length")
        n = branch.get("count")
        name = branch.get("name")
        if not (
            isinstance(name, str)
            and name.strip()
            and name not in names
            and type(branch.get("begin")) is int
            and branch["begin"] == expected
            and _real(length)
            and 0 < length < 1e7
            and type(n) is int
            and n == math.ceil(length / STEP) + 1
            and all(
                type(branch.get(k)) is int and 0 <= branch[k] <= n
                for k in ("mesh_hits", "supplement_hits", "photographic_hits", "support_hits")
            )
            and branch["mesh_hits"] + branch["supplement_hits"] <= n
        ):
            raise ValueError("Invalid survey branch span or coverage")
        expected += n
        names.add(name)
    if expected != header["rows"]:
        raise ValueError("Incomplete survey section table")


def counts(field):
    """Only count supplementary asphalt where the ground tile is missing."""
    ground, edge, structures, photo, support = np.isfinite(field[:, 3:]).T
    return dict(
        mesh_hits=int(ground.sum()),
        supplement_hits=int((~ground & (edge | structures)).sum()),
        photographic_hits=int(photo.sum()),
        support_hits=int(support.sum()),
    )


def unpack(header, branches, raw):
    validate(header, branches)
    if len(raw) != header["bytes"]:
        raise ValueError("Truncated survey table")
    values = np.frombuffer(raw, dtype="<f8").reshape(-1, len(COLUMNS))
    if not np.isfinite(values[:, :3]).all() or np.isinf(values).any():
        raise ValueError("Invalid survey positions or heights")
    for branch in branches:
        start = branch["begin"]
        part = values[start : start + branch["count"]]
        st = np.arange(len(part)) * STEP
        st[-1] = branch["length"]
        if not np.array_equal(st, part[:, 0]) or np.any(
            np.linalg.norm(np.diff(part[:, 1:3], axis=0), axis=1) > np.diff(st) + 1.0e-7
        ):
            raise ValueError("Discontinuous municipal stations")
        if any(branch[k] != v for k, v in counts(part).items()):
            raise ValueError("Survey counts disagree with samples")
    return values
