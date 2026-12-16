"""Join the public *building* register to the measured solids by EGID.

Only attributes relevant to a reconstruction are retained. Dates and counts
describe a register edition. In particular GASTW can include heated basement
and attic floors. It is never used to impose a visible storey count.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


def read(path, selected, expected):
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Changed building register")
    wanted = {int(v) for v in selected if v}
    rows = {}

    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            egid = int(row["EGID"])
            if egid not in wanted:
                continue
            if egid in rows:
                raise ValueError(f"Ambiguous registered building {egid}")
            xy = [float(row[k]) for k in ("GKODE", "GKODN")]
            if not all(math.isfinite(x) for x in xy):
                raise ValueError("Invalid building location")

            def integer(name):
                return int(row[name]) if row[name] else None

            rows[egid] = {
                "xy_lv95": xy,
                "use": integer("GKLAS"),
                "kind": row["GKLASLang"],
                "built": integer("GBAUJ"),
                "removed": integer("GABBJ"),
                "status": integer("GSTAT"),
                "storeys": integer("GASTW"),
            }
    return rows


class Register:
    def __init__(self, site, origin, inventory):
        self.site = site
        self.origin = origin
        self.identities = {b.egid for b in inventory if b.category.startswith("BB")}
        self.dataset = None
        self.entries = {}
        self.addresses = defaultdict(set)
        path = site.root / "sources" / "gebau-register.json"
        if path.is_file():
            receipt = json.loads(path.read_bytes())
            self.entries = read(site.data / "BAU550OD5501.csv", self.identities, receipt["sha256"])
            self.dataset = dict(
                dataset=receipt["homepage"],
                sha256=receipt["sha256"],
                license=receipt["license"],
                url=receipt["metadata"]["url"],
                edition=receipt["metadata"]["last_modified"][:10],
            )
        if any(site.data.glob("address-*.geojson")):
            for f in site.features("address"):
                props = f["properties"]
                raw = str(props.get("gwr_egid", ""))
                if raw.isdigit() and int(raw) in self.identities and props.get("adresse"):
                    self.addresses[int(raw)].add(props["adresse"])

    def describe(self, b):
        """Position the record from its solid, even when the register differs."""
        from shapely.geometry import Point
        import numpy as np

        anchor = b.footprint.representative_point()
        boundary = b.footprint.convex_hull
        xy = np.array([anchor.x, anchor.y])
        survey = self.site.spine.project(Point(xy + self.origin[:2]))
        grade = self.site.axis.at(survey) - self.origin[:2]
        vertices = np.vstack([p[0] for p in b.walls + b.roofs + b.bottom])
        entry = self.entries.get(b.egid)
        residual = None
        if entry:
            residual = b.footprint.distance(Point(np.subtract(entry["xy_lv95"], self.origin[:2])))
        return dict(
            addresses=sorted(self.addresses[b.egid]),
            registry=entry,
            registry_offset_m=None if residual is None else round(residual, 3),
            survey_m=round(survey, 3),
            anchor_m=xy.round(3).tolist(),
            approach_m=grade.round(3).tolist(),
            bounds_m=np.asarray([vertices.min(axis=0), vertices.max(axis=0)]).round(3).tolist(),
            hull_m=np.asarray(boundary.exterior.coords)[:-1].round(3).tolist(),
            area_m2=round(b.footprint.area, 2),
        )
