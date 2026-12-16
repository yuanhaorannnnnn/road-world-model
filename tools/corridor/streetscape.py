"""Clip the optional side-street scenery to the acquired municipal bounds.

The editable apron is independent of the road, physical support and
projected lane observations. Never infer geometric coverage from the
axis-aligned envelope of all downloaded files taken together.
"""

from __future__ import annotations
import json
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

import numpy as np
import shapely
from shapely.ops import substring


def window(root, layer):
    boxes = []
    for path in sorted((Path(root) / "sources").glob(layer + "-*.meta.json")):
        row = json.loads(path.read_bytes())
        args = {k.lower(): v[0] for k, v in parse_qs(urlsplit(row["url"]).query).items()}
        bbox = args["bbox"].split(",")
        if (
            len(bbox) != 5
            or bbox[4].upper() != "EPSG:2056"
            or args.get("srsname", "").upper() != "EPSG:2056"
        ):
            raise ValueError(f"Expected LV95 envelope for {path.name}")
        x, y, X, Y = map(float, bbox[:4])
        if not np.all(np.isfinite([x, y, X, Y])) or x >= X or y >= Y:
            raise ValueError("Invalid cadastral bounds")
        boxes.append(shapely.box(x, y, X, Y))
    if not boxes:
        raise ValueError(f"No {layer} source envelopes")
    return shapely.union_all(boxes)


class Extension:
    def __init__(self, root, spine):
        path = Path(root) / "mesh" / "context.json"
        self.enabled = path.is_file()
        self.region = None
        self.receipt = None
        if not self.enabled:
            return
        raw = path.read_bytes()
        plan = json.loads(raw)
        if not isinstance(plan, dict) or set(plan) != {"schema", "radius_m", "setback_m"}:
            raise ValueError("Expected a side-street extent in metres")
        radius = plan["radius_m"]
        taper = plan["setback_m"]
        if (
            plan["schema"] != "roadworld.visual-context.v1"
            or any(type(v) not in (int, float) for v in (radius, taper))
            or not 0 < radius < taper < spine.length * 0.5
        ):
            raise ValueError("Invalid extent of the optional street context")
        self.receipt = {**plan, "sha256": sha256(raw).hexdigest()}
        self.half_width = radius
        self.axis = substring(spine, taper, spine.length - taper)
        self.region = window(root, "av").intersection(window(root, "roof"))
        if not self.region.area:
            raise ValueError("No common cadastral and roof coverage")

    def grow(self, core, reach):
        if not self.enabled:
            return core
        # buildings, street cut and visual ground need the same centreline
        # but slight overlaps so no slit opens between adjacent materials.
        distance = self.half_width + reach - 51.0
        apron = self.axis.buffer(distance).intersection(
            self.region.buffer(-max(0.0, 54.0 - reach), quad_segs=2)
        )
        return core.union(apron)
