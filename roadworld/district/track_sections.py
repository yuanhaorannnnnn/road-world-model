"""Read a rail cross-section without importing the GIS or rendering stack.

Coordinates and heights are in the district's local metre frame. Plus and
minus refer to the stored normal, independent of the direction of a vehicle.
"""

from __future__ import annotations

import math

import numpy as np


SCHEMA = "roadworld.track-comparison.v1"
INDEX = "roadworld.track-reference.v1"
GAUGES = {"VBZ": 1.0, "SBB": 1.435}
COLUMNS = (
    "x y z nx ny width_m dz_m "
    "minus_m plus_m minus_hits plus_hits source part section axis_hits axis_m"
).split()
HALF_CUT = 1.0
DTYPE = np.dtype("<f8")


def validate(summary):
    n = summary["rows"]
    if (
        summary["schema"] != SCHEMA
        or type(n) is not int
        or n < 1
        or summary["columns"] != COLUMNS
        or summary["half_cut_m"] != HALF_CUT
        or summary["gauges"] != GAUGES
        or summary["index"]["bytes"] < 2
        or summary["table"]["bytes"] != len(COLUMNS) * n * DTYPE.itemsize
    ):
        raise ValueError("Unbound track comparison")
    counts = summary["systems"]
    total = 0
    for key, group in counts.items():
        if (
            key not in GAUGES
            or not math.isfinite(group["length_m"])
            or group["length_m"] <= 0
        ):
            raise ValueError("Invalid track system")
        stats = [
            group[k]
            for k in ("rows", "unobserved", "ambiguous", "matched", "no_reference")
        ]
        if (
            any(type(v) is not int or v < 0 for v in stats)
            or not stats[0]
            or stats[0] != sum(stats[1:])
            or group["expected_m"] != GAUGES[key]
        ):
            raise ValueError("Track counts do not reconcile")
        total += stats[0]
    if total != n:
        raise ValueError("Unaccounted track sections")


def unpack(summary, raw):
    validate(summary)
    if len(raw) != summary["table"]["bytes"]:
        raise ValueError("Truncated track sections")
    return np.frombuffer(raw, dtype=DTYPE).reshape(-1, len(COLUMNS))
