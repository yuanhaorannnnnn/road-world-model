"""Optional hand-drawn cuts on a measured, oriented wall.

A schedule is bound to a single solid, wall and raster (including its mask).
Coordinates are in metres from the *top left of the image*, independent of
DPI, the GLB atlas or a viewport. They are architectural interpretations,
not independent observations. No geometry may be invented on a changed wall.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import itertools
from pathlib import Path
import re

import numpy as np

from roadworld.district.drawings import KINDS, SCHEMA, signature, pixels_in_box
from .frontage import masked_pixels, sampling_grid


FINISHES = {"ashlar", "stucco", "brick", "ribbon", "sheet", "timber", "office", "mill", "villa", "flat"}


def registration(grid, pixels, observed):
    patch = sha256(masked_pixels(pixels, observed).tobytes()).hexdigest()
    return patch, signature(grid, patch)


@dataclass(frozen=True)
class Opening:
    x: float
    y: float
    width: float
    height: float
    kind: str

    def __post_init__(self):
        if (
            self.kind not in KINDS
            or not np.isfinite([self.x, self.y, self.width, self.height]).all()
            or min(self.width, self.height) <= 0.24
        ):
            raise ValueError("Invalid opening on drawing")

    @property
    def bounds(self):
        return (
            self.x - self.width / 2,
            self.y - self.height / 2,
            self.x + self.width / 2,
            self.y + self.height / 2,
        )


@dataclass(frozen=True)
class Study:
    gid: str
    egid: int
    wall: int
    address: str
    signature: str
    finish: str
    paint: str
    trim: str
    frame: str
    datum: float
    openings: tuple[Opening, ...]

    def __post_init__(self):
        if (
            not self.gid
            or not self.address
            or self.egid < 1
            or self.wall < 0
            or not re.fullmatch("[a-f0-9]{64}", self.signature)
            or self.finish not in FINISHES
            or not np.isfinite(self.datum)
            or self.datum <= 0.0
            or not all(re.fullmatch("[0-9a-f]{6}", s) for s in (self.paint, self.trim, self.frame))
        ):
            raise ValueError(f"Invalid drawing for {self.gid} wall {self.wall}")
        for a, b in itertools.combinations(self.openings, 2):
            if (
                abs(a.x - b.x) < (a.width + b.width) / 2 + 0.018
                and abs(a.y - b.y) < (a.height + b.height) / 2 + 0.018
            ):
                raise ValueError(f"Overlapping cuts in {self.gid}-{self.wall}: {a} / {b}")


def _key(r):
    return r["gid"], int(r["wall"])


def _read(path):
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if None in r or any(k is None for k in r.values()):
                raise ValueError(f"Incomplete record in {path.name}")
            yield r


def _series(row, field):
    nums = tuple(map(float, row[field].split()))
    if not nums or len(nums) > 96 or not np.all(np.diff(nums) > 0):
        raise ValueError(f"Expected an ordered run of opening centres: {field}")
    return nums


def geometry(s, polygon):
    """Intersect the cladding with the exact municipal polygon including holes."""
    import shapely

    holes = []
    for op in s.openings:
        rectangle = shapely.box(*op.bounds)
        if not polygon.covers(rectangle):
            raise ValueError(f"Cut crosses boundary of {s.gid}-{s.wall}: {op}")
        holes.append(rectangle)
    cut = polygon.difference(shapely.union_all(holes)) if holes else polygon
    expected = polygon.area - sum(op.width * op.height for op in s.openings)
    if abs(expected - cut.area) > 1.0e-5 or not cut.is_valid or cut.is_empty:
        raise ValueError("Opening layout does not partition the registered wall")
    return cut


class Drawings:
    def __init__(self, root):
        root = Path(root)
        ledger, groups = root / "elevations.csv", root / "openings.csv"
        state = sha256(b"roadworld.drawings.v1")
        for path in (ledger, groups):
            state.update(sha256(path.read_bytes()).digest())
        self.digest = state.hexdigest()
        self.planes = {}
        self.inventory = defaultdict(set)
        items = defaultdict(list)
        for row in _read(groups):
            k = _key(row)
            across, down = _series(row, "across_m"), _series(row, "down_m")
            if len(across) * len(down) + len(items[k]) > 512:
                raise ValueError(f"Too many cuts on {k}")
            for x, y in itertools.product(across, down):
                items[k].append(Opening(x, y, float(row["width_m"]), float(row["height_m"]), row["kind"]))
        for r in _read(ledger):
            k = _key(r)
            if k in self.planes:
                raise ValueError(f"Repeated drawing {k}")
            plane = Study(
                k[0],
                int(r["egid"]),
                k[1],
                r["address"],
                r["signature"],
                r["finish"],
                r["paint"],
                r["trim"],
                r["frame"],
                float(r["grade_down_m"]),
                tuple(items.pop(k, ())),
            )
            self.planes[k] = plane
            self.inventory[k[0]].add(k[1])
        if items:
            raise ValueError(f"Unmatched window schedule {next(iter(items))}")

    def complete(self, building, proof):
        if building.key not in self.inventory:
            return
        used = {r["details"]["wall"] for r in proof.get("facades", []) if r["profile"] == "drawing"}
        if used != self.inventory[building.key]:
            raise ValueError(f"Not all drawings bound to {building.key}")

    def emit(self, builder, building, wall, result, photo, clip, proof, *, attachments=None):
        s = self.planes.get((building.key, wall))
        if s is None:
            return False
        from shapely.affinity import affine_transform
        from .joinery import Frame
        from .reveals import carve

        centre, original, _, domain, _ = result
        pixels, _, obs, corner, axes, step = photo
        h, w = obs.shape
        area = h * step
        grid = sampling_grid(corner, *axes, w, h, step, clip)
        patch, sig = registration(grid, pixels, obs)
        if s.egid != building.egid or s.signature != sig:
            raise ValueError(f"Drawing and wall do not match {s.gid}-{wall}")
        if axes[1, 2] < 0.999999 or abs(axes[0, 2]) > 1.0e-5:
            raise ValueError(f"Drawing on a non-vertical wall {s.gid}-{wall}")
        # Convert the source polygon's own local Cartesian plane to the
        # top-left origin and downward Y used by the two schedule files.
        A = axes @ original.T
        offset = (centre - corner) @ axes.T
        polygon = affine_transform(domain, [*A[0], *-A[1], offset[0], area - offset[1]])
        cuts = geometry(s, polygon)
        t = Frame(builder, corner + axes[1] * area, axes[0])
        prisms = attachments.resolve(s, t) if attachments else {}
        surfaces = [
            item.receipt([i for i, ref in prisms.items() if item == ref])
            for item in dict.fromkeys(prisms.values())
        ]
        carve(t, s, polygon, cuts, pixels, obs, step, prisms=prisms)
        records = []
        for op in s.openings:
            a, b, c, d = pixels_in_box(op.x, op.y, op.width, op.height, step)
            sample = obs[b:d, a:c]
            records.append([op.x, op.y, op.width, op.height, op.kind, int(sample.sum()), int(sample.size)])
        proof.setdefault("facades", []).append(
            dict(
                address=s.address,
                profile="drawing",
                authored=True,
                grid=grid,
                origin_m=t.at(0.0, 0.0, -s.datum).tolist(),
                width_m=float(polygon.bounds[2] - polygon.bounds[0]),
                height_m=float(polygon.bounds[3] - polygon.bounds[1]),
                patch_sha256=patch,
                book_sha256=self.digest,
                pattern=s.finish,
                details=dict(
                    wall=wall,
                    grid_sha256=sig,
                    finish=s.finish,
                    paint=s.paint,
                    trim=s.trim,
                    frame=s.frame,
                    plan=SCHEMA,
                    down_m=s.datum,
                    ground_below_image_m=round(max(0.0, s.datum - area), 6),
                    measured_bays=surfaces,
                    cuts=records,
                    gross_m2=round(polygon.area, 6),
                    solid_m2=round(cuts.area, 6),
                ),
            )
        )
        return True
