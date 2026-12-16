"""Verify parked-bicycle support directly against the shipped local GLBs.

This is a scene consistency check. The designer and verifier use the same
displayed ground. No parking position or dynamic occupancy is inferred.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from roadworld.district.geometry import primitives
from roadworld.scene import file_sha256

from .diagnostics import _height_query, residual
from .cycle_shapes import FRONT, KINDS


def counts(rows):
    slots = [s for row in rows for s in row["slots"]]
    bikes = [b for s in slots for b in s["illustrative"]]
    accepted = [s for s in slots if "excluded" not in s]
    placed = [b for b in bikes if "excluded" not in b]

    def omitted(group):
        return dict(Counter(b["excluded"] for b in group if "excluded" in b))

    minimum = min((s["route_margin_m"] for s in accepted), default=None)
    return dict(
        candidates=len(rows),
        sites=sum(any("excluded" not in s for s in r["slots"]) for r in rows),
        stands=len(accepted),
        skipped=omitted(slots),
        illustrative=len(placed),
        skipped_bikes=omitted(bikes),
        minimum_route_margin_m=minimum,
        marked_bay_stands=sum(s["hardware"] == "classic" for s in accepted),
    )


def _rows(parking, origin):
    """Replay annotation coordinates. No access to the construction environment."""
    wheels = []
    stands = []
    collars = []
    feet = []
    seen = set()
    for entry in parking["sites"]:
        i = entry["id"]
        if i in seen or type(i) is not int or entry["site"] not in ("walk", "bay"):
            raise ValueError("Invalid bicycle site")
        seen.add(i)
        offset = np.array(entry["location_m"]) - np.asarray(origin[:2])
        slots = entry["slots"]
        if not slots or len(slots) * 2 > entry["capacity"]:
            raise ValueError("Invalid parking capacity")
        k = 0
        for line in entry["lines"]:
            ab = np.asarray(line["points"], float)
            n = line["count"]
            if (
                ab.shape != (2, 2)
                or not np.all(np.abs(ab) <= 8.8)
                or type(n) is not int
                or not 1 <= n <= 50
                or np.linalg.norm(ab[1] - ab[0]) < 0.9 * max(n - 1, 1) - 1.0e-6
            ):
                raise ValueError("Invalid parking anchors")
            for xy in np.linspace(*ab, n) if n > 1 else ab.mean(0, keepdims=True):
                slot = slots[k]
                if slot["n"] != k or not np.allclose(slot["xy"], xy + offset, atol=0.0001, rtol=0):
                    raise ValueError("Parking row and municipal anchor disagree")
                k += 1
                if "excluded" in slot:
                    if "post_feet_m" in slot or slot["illustrative"]:
                        raise ValueError("Rejected rack has geometry")
                    continue
                hoop = entry["site"] == "bay"
                if slot["hardware"] != ("classic" if hoop else "millennium"):
                    raise ValueError("Parking hardware inconsistent with installation")
                width = 0.4 if hoop else 0.052
                direction = np.array(slot["direction"])
                post = np.asarray(slot["post_feet_m"])
                expected = xy + offset + np.outer([-width, width], direction)
                if (
                    not np.isclose(np.linalg.norm(direction), 1.0)
                    or post.shape != (2, 3)
                    or not np.allclose(post[:, :2], expected, rtol=0, atol=1e-6)
                ):
                    raise ValueError("Different parking supports")
                stands.extend(post)
                collars.extend(
                    post + np.array([-0.03 if hoop else -0.024, 0, -0.012 if hoop else -0.011])
                )
                sides = set()
                for bike in slot["illustrative"]:
                    side = bike["side"]
                    if side not in (-1, 1) or side in sides or bike["model"] not in KINDS:
                        raise ValueError("Invalid bicycle placement")
                    sides.add(side)
                    if "excluded" in bike:
                        if "wheels_m" in bike or "pose_m" in bike:
                            raise ValueError("Omitted bicycle has geometry")
                        continue
                    centre = np.asarray(bike["pose_m"])
                    axes = np.array(bike["basis"])
                    if (
                        axes.shape != (3, 3)
                        or not np.allclose(axes @ axes.T, np.eye(3), atol=1.0e-6)
                        or np.linalg.det(axes) < 0
                        or np.linalg.norm(centre[:2] - offset - xy) > 0.34
                        or not np.allclose(
                            centre + np.outer([-FRONT, FRONT], axes[0]),
                            bike["wheels_m"],
                            rtol=0,
                            atol=1e-7,
                        )
                    ):
                        raise ValueError("Invalid wheel registration")
                    wheels.extend(bike["wheels_m"])
                    feet.append(bike["kickstand_m"])
        if k != len(slots):
            raise ValueError("Unbound parking hardware")
    return tuple(np.asarray(group, float) for group in (wheels, stands, collars, feet))


def _blocks(points, doc, layer, read):
    for row in doc["layers"][layer]:
        low, high = np.asarray(row["bounds"])
        ix = np.flatnonzero(
            np.all((points[:, :2] >= low[:2] - 0.004) & (points[:, :2] <= high[:2] + 0.004), axis=1)
        )
        if len(ix):
            yield ix, primitives(read(row))


def _ground(points, doc, read):
    levels = np.full(len(points), -np.inf)
    for ix, parts in _blocks(points, doc, "ground", read):
        for p in parts:
            if p.label in {"Asphalt", "Sidewalk", "Stone", "Grass", "Mulch", "Gravel", "Ballast", "Paving"}:
                z = _height_query(np.ascontiguousarray(points[ix, :2]), p.xyz.astype(float), p.indices)
                levels[ix] = np.maximum(levels[ix], z)
    levels[~np.isfinite(levels)] = np.nan
    return levels


def _match(points, labels, doc, read):
    """Resolve the actual rubber tyre and zinc tube vertices after GLB quantization."""
    closest = np.full_like(points, np.nan)
    best = np.full(len(points), np.inf)
    for ix, parts in _blocks(points, doc, "details", read):
        for p in parts:
            pick = ix[labels[ix] == p.label]
            if not len(pick):
                continue
            dist, ids = cKDTree(p.xyz).query(points[pick])
            wins = dist < best[pick]
            best[pick[wins]] = dist[wins]
            closest[pick[wins]] = p.xyz[ids[wins]]
    # Vertices are stored in single precision in the local metre frame.
    largest = np.maximum(1.0, np.abs(points)).astype(np.float32)
    if not np.isfinite(best).all() or np.any(abs(closest - points) > 3 * np.spacing(largest)):
        raise ValueError("Tyre or parking post missing from distributed geometry")
    return closest


def _sources(sources):
    return {
        key: v["sha256"]
        for key, v in sources.items()
        if key.startswith("velo-") and key.endswith(".meta.json")
    }


def measure(doc, read, sources):
    parking = doc["proof"]["parking"]
    groups = counts(parking["sites"])
    fittings = doc["summary"]["fittings"]
    if (
        parking["schema"] != "roadworld.parking.v1"
        or parking["counts"] != groups
        or not parking["sources"]
        or parking["sources"] != _sources(sources)
        or groups["illustrative"] != fittings.get("parked bicycle")
        or groups["stands"] != fittings.get("cycle stand")
    ):
        raise ValueError("Invalid parking measurement record")
    sites = {entry["id"]: entry for entry in parking["sites"]}
    for view in doc.get("plates", {}).values():
        if "parking_id" not in view:
            continue
        code = view["parking_id"]
        if type(code) is not int or code not in sites or not view.get("pose"):
            raise ValueError("Unregistered parking camera")
        target = np.array(view["pose"]["target"][:2])
        if not any(
            np.linalg.norm(np.asarray(slot["xy"]) - target) < 1.2
            for slot in sites[code]["slots"]
            if "excluded" not in slot
        ):
            raise ValueError("Unrelated parking camera")
    wheels, stands, collars, feet = _rows(parking, doc["origin"])
    if not all(
        q.ndim == 2 and q.shape[1] == 3 and len(q) and np.isfinite(q).all()
        for q in (wheels, stands, collars, feet)
    ):
        raise ValueError("Missing or invalid contact references")
    pins = np.vstack([wheels, collars])
    present = _match(pins, np.array(["Rubber"] * len(wheels) + ["Metal"] * len(collars)), doc, read)
    actual = present[: len(wheels)]
    points = np.concatenate([actual, stands, feet])
    if not np.isfinite(_ground(np.concatenate([wheels, stands, feet]), doc, read)).all():
        raise ValueError("Parking model has no support in this world")
    delta = points[:, 2] - _ground(points, doc, read)
    first = len(actual)
    last = first + len(stands)
    return dict(
        tyre_to_displayed_ground=residual(delta[:first]),
        stand_reference=residual(delta[first:last]),
        kickstand_reference=residual(delta[last:]),
        vertex_rounding=residual(np.linalg.norm(present - pins, axis=1)),
    )


def install(doc, folder, site, sources, read):
    path = Path(folder) / "cycle-parking.json"
    if not path.exists():
        if "cycle stand" in doc["summary"]["fittings"]:
            raise ValueError("Missing bicycle parking ledger")
        return
    receipt = json.loads(path.read_bytes())
    source = {row["id"]: row for row in site.features("velo")}
    if receipt["layout_sha256"] != file_sha256(
        Path(__file__).resolve().parents[2] / "examples/zurich/cycle_stands.csv"
    ):
        raise ValueError("Changed parking anchors")
    for entry in receipt["sites"]:
        f = source[entry["source_id"]]
        p = f["properties"]
        if (
            p["id"] != entry["id"]
            or p["art"] != entry["type"]
            or p["anzahl_pp"] != entry["capacity"]
            or not np.allclose(entry["location_m"], f["geometry"]["coordinates"][:2], rtol=0, atol=0.001)
        ):
            raise ValueError("Stale parking inventory")
    doc["proof"]["parking"] = receipt
    receipt["sources"] = _sources(sources)
    receipt["support"] = measure(doc, read, sources)
