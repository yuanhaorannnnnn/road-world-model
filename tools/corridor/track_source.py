"""Types in the municipal survey are the authority for both rails and wires.

The centre lines are horizontal. A hidden line locates a continuation, but
carries no information about the structure above it or its vertical path.
"""

from __future__ import annotations

from dataclasses import dataclass

import shapely
from shapely.geometry import shape

from .construction import parts


@dataclass(frozen=True)
class Alignment:
    key: str
    operator: str
    hidden: bool
    path: shapely.LineString

    @property
    def tram(self):
        return self.operator == "VBZ"

    def clipped(self, region, *, minimum=0):
        for part in parts(self.path.intersection(region)):
            if (
                part.geom_type == "LineString"
                and part.length > 0
                and part.length >= minimum
            ):
                yield part


def alignments(records, local):
    """Keep the original linear reference, including direction and operator."""
    seen = set()
    for record in records:
        props = record["properties"]
        if props.get("art") != 32:
            continue
        key = record["id"]
        owner = props.get("name")
        kind = props["linienart_txt"]
        if owner not in ("VBZ", "SBB") or kind not in (None, "verdeckte_Linie"):
            raise ValueError(
                f"Unknown track classification for {key}: {owner!r}, {kind!r}"
            )
        path = local(shape(record["geometry"]))
        if (
            key in seen
            or path.geom_type != "LineString"
            or not path.is_valid
            or path.is_empty
            or path.length <= 0
        ):
            raise ValueError(f"Invalid survey axis {key}")
        seen.add(key)
        yield Alignment(key, owner, kind == "verdeckte_Linie", path)


def post_exclusion(tracks):
    """Visual reserve for invented masts, not a surveyed operating envelope."""
    area = shapely.union_all(
        [r.path.buffer(1.65 if r.tram else 2.03) for r in tracks if not r.hidden]
    )
    shapely.prepare(area)
    return area
