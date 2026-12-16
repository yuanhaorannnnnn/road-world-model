"""The lower Utoquai walk. Fit capped seats to returns near civic anchors.

The lighting layer records luminaires, not mast origins. Dense aligned
points along this quay and in cut seating sections are interpreted as
low mounted lights. Their shape and brightness are deliberately unmeasured.
The input is the visual crop. No output is used in the contact or paint fits.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import math

import numpy as np
from scipy.spatial import cKDTree
import shapely

from .construction import colour, unit, vertical
from .joinery import Frame

# Bounds of this particular two-level public walk, LV95.
WALK = (2683485.0, 1246309.0, 2683748.0, 1246873.0)
TILE = "swisssurface3d_2024_2683-1246"
BEARING = np.array([0.386, -0.922])


def _inside(points, origin):
    e, n = (np.asarray(points) + np.asarray(origin)[:2]).T
    x, y, u, v = WALK
    return (x < e) & (e < u) & (y < n) & (n < v)


def _source(root, origin):
    path = Path(root) / (TILE + ".npy")
    receipt = json.loads(path.with_suffix(".json").read_bytes())
    with path.open("rb") as f:
        digest = sha256()
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(buf)
    if (
        digest.hexdigest() != receipt["output_sha256"]
        or receipt["schema"] != "roadworld.point-crop.v1"
        or not receipt["source"].startswith(TILE + "_")
    ):
        raise ValueError("Unexpected visual crop for the lower walk")
    points = np.load(path, mmap_mode="r")
    lo, hi = np.array(WALK).reshape(2, 2) - origin[:2]
    keep = (
        (points["x"] > lo[0] - 4)
        & (points["x"] < hi[0] + 4)
        & (points["y"] > lo[1] - 4)
        & (points["y"] < hi[1] + 4)
        & (points["z"] > 405.98 - origin[2])
        & (points["z"] < 408.24 - origin[2])
    )
    p = points[keep]
    return np.column_stack([p["x"], p["y"], p["z"]]).astype(float), receipt


@dataclass(frozen=True)
class Seat:
    raw: np.ndarray
    xy: np.ndarray
    forward: np.ndarray
    width: float
    top: float
    land: float
    count: int
    loss: float

    def along(self, others, sign):
        # Leave a small expansion joint. No additional seat is created
        # in an unmeasured gap between entries.
        delta = others - self.xy
        s = delta @ (self.forward * sign)
        lateral = delta @ self.normal
        used = (s > 0.4) & (abs(lateral) < 0.78)
        if not used.any():
            return 1.111
        return float(min(1.514, 0.5 * np.min(s[used]) - 0.016))

    @property
    def normal(self):
        return np.array([-self.forward[1], self.forward[0]])


def fit(anchor, forward, raw):
    """Search only the local section. Require a raised, roughly level patch
    with support along the seat, differentiated from the inner path grade.
    """
    axes = np.array([forward, [-forward[1], forward[0]]])
    x, y = ((raw[:, :2] - anchor) @ axes.T).T
    floor = raw[(abs(x) < 1.2) & (y > 1.24) & (y < 2.26), 2]
    if not len(floor):
        return None
    z = float(np.median(floor))
    keep = (abs(x) < 0.92) & (abs(y) < 1.31) & (raw[:, 2] > z + 0.193) & (raw[:, 2] < z + 0.65)
    cand = raw[keep, 2]
    if len(cand) < 5:
        return None
    keep &= abs(raw[:, 2] - np.median(cand)) < 0.104
    if keep.sum() < 5 or np.ptp(x[keep]) < 0.68:
        return None
    left, right = np.percentile(y[keep], [5.0, 95.0])
    width = float(np.clip((right - left) * 1.212, 0.523, 0.834))
    top = float(np.median(raw[keep, 2]))
    loss = float(np.median(np.abs(raw[keep, 2] - top)))
    xy = anchor + axes[1] * np.clip((left + right) * 0.5, -0.422, 0.422)
    return Seat(anchor, xy, forward, width, top, z, int(keep.sum()), loss)


def _axis(i, positions, tree):
    neighbours = tree.query_ball_point(positions[i], 4.51)
    group = positions[neighbours] - positions[i]
    direction = unit(BEARING)
    if len(group) > 1:
        _, vec = np.linalg.eigh(group.T @ group)
        direction = vec[:, -1]
        if direction @ BEARING < 0:
            direction = -direction
    return direction


class QuaySeats:
    def __init__(self, street, items, root):
        self.origin = street.origin
        self.boundary = street.water.boundary
        self.rows = {}
        self.seats = {}
        self.receipt = None
        if root is None:
            return
        sample = [
            (xy, oid)
            for xy, attr, oid in items
            if (attr.get("sitzbankmodelle") or "").startswith("ohne")
            and _inside(xy, self.origin)
            and self.boundary.distance(shapely.Point(xy)) < 0.906
        ]
        if not sample:
            return
        positions = np.array([a for a, _ in sample])
        neighbours = cKDTree(positions)
        points, self.receipt = _source(root, self.origin)
        index = cKDTree(points[:, :2])
        for j, (xy, oid) in enumerate(sample):
            nearby = index.query_ball_point(xy, 2.8)
            fitment = fit(xy, _axis(j, positions, neighbours), points[nearby])
            if fitment is None:
                continue
            self.rows[oid] = fitment
        if not self.rows:
            return
        anchors = np.array([seat.xy for seat in self.rows.values()])
        for oid, seat in self.rows.items():
            left = seat.along(anchors, -1)
            right = seat.along(anchors, 1)
            loc = seat.xy + seat.forward * (right - left) * 0.5
            self.seats[oid] = (loc, seat, left + right)

    def draw(self, site, xy, oid):
        if oid not in self.seats or shapely.intersects_xy(site.keepout, *xy):
            return False
        center, seat, length = self.seats[oid]
        # Coordinate of the tagged record stays distinct from the centre
        # of the stone cap derived from the scan.
        b = site.record("seats", xy, [oid], "backless quay seat inferred from raised laser section")
        base = seat.land
        t = Frame(b, np.r_[center, base], vertical(seat.forward))
        h = seat.top - base
        width = seat.width
        note = site.log[-1]
        note["crest"] = dict(
            centre_m=[*center.round(4), round(seat.top, 4)],
            rise_m=round(h, 4),
            width_m=round(width, 4),
            length_m=round(length, 4),
            samples=seat.count,
            median_deviation_m=round(seat.loss, 5),
            forward=seat.forward.round(6).tolist(),
            crop_sha256=self.receipt["output_sha256"],
        )
        # Foundation tied into the revetment. Keep the stone edge and
        # timber/aggregate top independent of the lake under the structure.
        bottom = min(-0.473, site.street.height.sea - base - 0.073)
        cap = h - 0.099
        t.rect(
            "Stone", 0.0, 0.0, (cap + bottom) * 0.5, length - 0.049, width - 0.053, cap - bottom, "9e9183"
        )
        t.rect("Iron", 0.0, 0.0, cap + 0.007, length - 0.03, width - 0.031, 0.02, "554f4b")
        t.rect("Stone", 0.0, 0.0, h - 0.041, length, width, 0.081, "cdbdaf")
        t.rect("Trim", 0.0, 0.0, h - 0.013, length + 0.005, width + 0.012, 0.019, "d5c8ba")
        # Thin inset timber strips, with expansion gaps.
        count = max(3, round((width - 0.112) / 0.091))
        q = (width - 0.112) / count
        y = (np.arange(count) - 0.5 * (count - 1)) * q
        tone = colour("a18c79") * np.random.default_rng(int(oid.split(".")[-1])).uniform(
            0.79, 1.17, (count, 1)
        )
        t.rect("Timber", 0.0, y, h + 0.007, length - 0.079, q - 0.005, 0.018, tone)
        for side in (-1, 1):
            t.stroke(
                "Metal",
                (side * (length / 2.0 - 0.095), y, h + 0.013),
                (side * (length / 2.0 - 0.095), y, h + 0.017),
                0.006,
                "948e80",
                6,
                cap=True,
            )
        return True

    def choose_light(self, p, angle):
        if not self.receipt or not _inside(p, self.origin):
            return False
        return (
            self.boundary.distance(shapely.Point(p)) < 0.985
            and abs(math.degrees(angle) % 180.0 - 112.7) < 3.0
        )

    def inset(self, site, p, axis, ids):
        b = site.record(
            "edge light", p, ids, "low-mounted lighting inferred; position of light record preserved"
        )
        candidates = []
        for key, (centre, seat, length) in self.seats.items():
            delta = p - centre
            x, y = delta @ seat.forward, delta @ seat.normal
            if abs(x) < length * 0.5 + 0.16 and abs(y) < seat.width * 0.5 + 0.46:
                candidates.append((abs(y) + max(0.0, abs(x) - length * 0.5), key, x))
        if candidates:
            _, key, x = min(candidates)
            loc, seat, length = self.seats[key]
            pos = (
                loc
                + seat.forward * np.clip(x, -length * 0.5 + 0.271, length * 0.5 - 0.271)
                + seat.normal * (seat.width * 0.5 - 0.011)
            )
            h = seat.top - 0.154
            # On the pavement side of the cap, not an extra column.
            t = Frame(b, np.r_[pos, h], vertical(seat.forward))
            t.rect("Iron", 0.0, 0.0, 0.0, 0.512, 0.037, 0.064, "52514b")
            t.rect("Metal", 0.0, 0.017, 0.0, 0.489, 0.009, 0.052, "998c79")
            t.rect("Lamp", 0.0, 0.023, 0.0, 0.458, 0.006, 0.032, "eae6d3")
            site.log[-1].update(seat=key, model_m=t.o.round(4).tolist())
        else:
            ground = site.skin.height(p) if site.skin is not None else np.nan
            if not np.isfinite(ground):
                ground = site.xyz(p)[2]
            t = Frame(b, np.r_[p, float(ground)], vertical(axis))
            t.rect("Metal", 0.0, 0.0, -0.006, 0.721, 0.071, 0.023, "6a6863")
            t.rect("Lamp", 0.0, 0.0, 0.006, 0.67, 0.036, 0.004, "d6d5c9")
            site.log[-1].update(model_m=t.o.round(4).tolist())
