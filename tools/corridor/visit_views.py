"""Choose a separate street camera for each measured facade.

Build with Blender's Python and NumPy, no GPU needed. The two comparison
planes, their station, source images, trees, other buildings and road
geometry never change. The finite ray samples are for composition only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil

import numpy as np

from roadworld.district.geometry import primitives, verified, distance
from roadworld.district.lod import select


STREET_LAYERS = (
    "buildings",
    "details",
    "places",
    "ground",
    "shore",
    "harbour",
    "fringe",
    "planting",
    "water",
)


def photo_obstructions(catalogue):
    """Finest leaf cut only. The web and offline viewer exclude 'Capture'
    near the eye, but keep 'Backdrop'. Testing both would occlude a street
    with the capture of the very building we want to see.
    """
    return select(catalogue, [(0.0, 0.0)], (float("inf"),) * 5)


def _read(path):
    return json.loads(path.read_bytes())


def global_triangles(indices, start):
    """glTF permits a uint16 index per primitive, not per scene.

    With a base such as 60101 NumPy may keep uint16 when adding the
    scalar. Promotion has to precede addition, not concatenation.
    """
    if start < 0 or (indices.size and start + int(indices.max()) > np.iinfo(np.int32).max):
        raise ValueError("Triangle index outside the BVH range")
    return np.add(indices, start, dtype=np.int32)


class Blocks:
    """Read each nearby glTF as emitted, including the actual planted crowns."""

    def __init__(self, folder):
        self.folder = folder
        self.models = {}
        for name in STREET_LAYERS:
            path = folder / (name + ".json")
            if path.exists():
                for obj in _read(path).values():
                    self.models[obj["key"]] = obj
        self.context = set()
        capture = folder / "capture.json"
        if capture.exists():
            for item in photo_obstructions(_read(capture)):
                self.context.add(item["key"])
                self.models[item["key"]] = item
        self.solids = tuple(self.models)
        self.trees = _read(folder / "trees.json")
        self.avenues = _read(folder / "avenues.json")["records"]

    @lru_cache(maxsize=162)
    def parts(self, key):
        parts = primitives(verified(self.folder, self.models[key]))
        if key in self.context:
            return tuple(p for p in parts if p.label == "Backdrop")
        return parts

    def index(self, centre, radius, *, labels=None):
        from mathutils.bvhtree import BVHTree

        xyz, polys = [], []
        count = 0

        owners = []

        def push(points, faces, ids=None):
            nonlocal count
            xyz.append(points)
            polys.append(global_triangles(faces, count))
            count += len(points)
            if labels is not None:
                owners.append(np.full(len(faces), -1, np.int32) if ids is None else ids)

        for key in self.solids:
            obj = self.models[key]
            if distance(obj["bounds"], centre) > radius:
                continue
            for part in self.parts(key):
                # Trim large city blocks, retaining triangles that straddle
                # the radius. This radius exceeds all tested eye-to-wall paths.
                tri = part.xyz[part.indices, :2]
                near = ((tri.min(1) <= centre + radius) & (tri.max(1) >= centre - radius)).all(1)
                if near.any():
                    indexed = None
                    if labels is not None:
                        spans = part.tags.get("building_spans")
                        if spans:
                            ids = np.full(len(part.indices), -1, np.int32)
                            for start, stop, owner in spans:
                                ids[start:stop] = labels[owner]
                            indexed = ids[near]
                        elif key in labels:
                            indexed = np.full(int(near.sum()), labels[key], np.int32)
                    push(part.xyz, part.indices[near], indexed)
        for plant in self.avenues:
            at = np.array(plant["base_m"])
            scale = np.asarray(plant["scale_m"])
            if np.linalg.norm(centre - at[:2]) > radius + max(scale[:2]):
                continue
            levels = self.trees[plant["family"]]
            row = levels[min(1, len(levels) - 1)]
            self.models.setdefault(row["key"], row)
            a = plant["angle_rad"]
            c, s = math.cos(a), math.sin(a)
            rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            for part in self.parts(row["key"]):
                push(at + (scale * part.xyz) @ rot, part.indices)
        if not polys:
            raise ValueError("No street geometry for the registered elevations")
        mesh = BVHTree.FromPolygons(np.concatenate(xyz), np.concatenate(polys), all_triangles=True)
        return (mesh, np.concatenate(owners)) if labels is not None else mesh


def _frame(row):
    grid = row["grid"]
    x, z = np.array(grid["right"]), np.array(grid["up"])
    n = np.cross(x, z)
    w, h = np.asarray(grid["size"]) * grid["spacing_m"]
    base = np.asarray(grid["corner_m"]) + 0.5 * w * x
    # The estimated ground line is distinct from a solid's basement edge.
    dz = row.get("grade_in_grid_m")
    if dz is None:
        dz = row["visit"]["eye"][2] - base[2] - np.clip(h * 0.18, 2.56, 5.7)
    # When this is an upper storey, aim at the part actually surveyed.
    dz = max(float(dz), 0.0)
    base += z * dz
    return base, x, z, n, row["width_m"], h - dz - 0.21


def _candidate_eyes(frame):
    base, x, z, n, w, h = frame
    span = np.clip(max(w * 0.74, h * 1.21), 11.0, 44.0)
    # Keep close alternates for narrow alleys, and views through gaps
    # between avenue trees, including a few upper-storey camera heights.
    for near in np.unique(
        np.round(np.r_[3.6, 5.4, 8.0, 11.0, span * np.array([0.55, 0.77, 1.0, 1.28, 1.61])], 2)
    ):
        for yaw in (0.0, -0.46, 0.46, -0.82, 0.82, -1.38, 1.38):
            tangent = near * yaw
            if math.hypot(near, tangent) > 76:
                continue
            for up in (1.82, 3.35, min(7.52, h * 0.42), min(h * 0.71, 14.5), h + 2.3):
                yield base + z * up + x * tangent + n * near


def _directions(row):
    frame = _frame(row)
    base, x, z, n, w, h = frame
    if not (h > 1.0 and w > 0):
        raise ValueError("Degenerate street view")
    along, elev = np.meshgrid(np.linspace(-0.425, 0.425, 7), np.linspace(0.09, 0.94, 7))
    u, v = along.ravel(), elev.ravel()
    weights = 0.46 + np.exp(-((u / 0.29) ** 2 + ((v - 0.451) / 0.29) ** 2))
    samples = base + w * u[:, None] * x + h * v[:, None] * z
    centre = base + 0.462 * h * z
    eyes = np.stack([row["visit"]["eye"], *_candidate_eyes(frame)])
    forward = centre - eyes
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    across = np.cross(forward, z)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    vertical = np.cross(across, forward)
    paths = samples[None] - eyes[:, None]
    a, b, d = np.einsum(
        "nkj,nij->ink", paths, np.stack([across, vertical, forward], axis=1), optimize=False
    )
    # Normalised device coordinates on a desktop viewport, with room for
    # the timeline at the bottom. Derive a useful focal length from the
    # corners, but avoid extreme fisheye distortion in confined spaces.
    d = np.maximum(0.001, d)
    wx, wy = a / (d * 18.0), b * 1.79 / (d * 18.0)
    limit = np.maximum(np.abs(wx) / 0.814, np.abs(wy) / 0.748)
    focal = np.clip(1 / np.quantile(limit, 0.93, axis=1), 18.32, 41.0)
    targets = np.broadcast_to(centre, eyes.shape).copy()
    targets[0] = row["visit"]["target"]
    focal[0] = row["visit"]["lens"]
    forward[0] = targets[0] - eyes[0]
    forward[0] /= np.linalg.norm(forward[0])
    side = np.cross(forward[0], z)
    side /= np.linalg.norm(side)
    depth0 = np.maximum(0.001, paths[0] @ forward[0])
    wx[0] = paths[0] @ side / (depth0 * 18.0)
    wy[0] = paths[0] @ np.cross(side, forward[0]) * 1.79 / (depth0 * 18.0)
    px = wx * focal[:, None]
    py = wy * focal[:, None]
    inside = (np.abs(px) < 0.967) & (py > -0.838) & (py < 0.884)
    # Stop short of the elevation to allow eaves, balconies and architraves.
    hold = np.clip(w * 0.051, 0.69, 2.16)
    rays = paths / np.linalg.norm(paths, axis=2, keepdims=True)
    lengths = np.maximum(0.1, np.linalg.norm(paths, axis=2) - hold / np.maximum(-rays @ n, 0.29))
    f = eyes - base
    inclination = np.arctan2(np.abs(f @ x), f @ n)
    framing = np.maximum(np.ptp(px, 1) * 0.52, np.ptp(py, 1) * 0.52)
    # Modest three-quarter perspective and near eye level when possible.
    cost = (
        0.112 * np.abs(inclination - 0.523)
        + 0.0079 * np.maximum(0.0, f @ z - 2.5)
        + 0.0059 * np.abs(focal - 29.0)
        + 0.193 * np.abs(framing - 0.781)
        + 0.095 * np.maximum(0.0, inclination - 0.92)
        + 0.16 * np.maximum(0.0, np.abs(forward @ z) - 0.4)
    )
    return eyes, targets, focal, cost, weights, inside, rays, lengths


def _foreground(index, eye, target, lens):
    """Watch the whole frame, including a pillar or tree just outside the wall."""
    from mathutils import Vector

    forward = target - eye
    depth = float(np.linalg.norm(forward))
    forward /= depth
    side = np.cross(forward, [0.0, 0.0, 1.0])
    side *= 18.0 / lens / np.linalg.norm(side)
    up = np.cross(side, forward) / 1.79
    cost = 0.0
    start = Vector(eye)
    cutoff = min(11.0, depth * 0.47)
    for v in np.linspace(-0.77, 0.89, 8):
        centre = forward + v * up
        for u in np.linspace(-0.947, 0.947, 15):
            hit = index.ray_cast(start, Vector(centre + u * side), cutoff)[-1]
            if hit is not None:
                cost += (1.0 - 0.38 * abs(v)) * (1.0 - 0.48 * abs(u)) * (1.0 - hit / cutoff)
    return cost * 2.13 / (8 * 15)


def plan(index, row):
    from mathutils import Vector

    eyes, targets, focal, cost, weights, inside, rays, lengths = _directions(row)
    above = Vector((0, 0, 1))
    down = Vector((0, 0, -1))
    viable = set()
    for j, eye in enumerate(eyes):
        if j and cost[j] > 0.96:
            continue
        pt = Vector(eye)
        # Exclude positions inside solids, below the ground or under an
        # overhead cover if there are other good candidate positions.
        if index.ray_cast(pt, above, 100.0)[-1] is not None:
            cost[j] += 0.32
        if index.ray_cast(pt, down, 1.14)[-1] is not None or index.find_nearest(pt, 0.41)[-1] is not None:
            cost[j] += 1.0
        viable.add(j)
    weights = weights / weights.sum()
    best = -float("inf")
    selected = 0
    baseline = chosen = 0
    baseline_clear = chosen_clear = 0
    trials = 0
    # The cost and clipping terms bound the maximum possible merit. A
    # rejected camera can never overtake the best observed candidate.
    potential = inside @ weights - cost
    for j in [0, *np.argsort(-potential, kind="stable")]:
        if j not in viable or potential[j] <= best:
            continue
        if j == 0 and trials:
            continue
        trials += 1
        start = Vector(eyes[j])
        seen = inside[j].copy()
        for i in np.flatnonzero(seen):
            if index.ray_cast(start, Vector(rays[j, i]), float(lengths[j, i]))[-1] is not None:
                seen[i] = False
        score = float(seen @ weights - cost[j])
        if score > best:
            score -= _foreground(index, eyes[j], targets[j], focal[j])
        if not j:
            baseline = int(inside[j].sum())
            baseline_clear = int(seen.sum())
        if score > best:
            best = score
            selected = int(j)
            chosen = int(inside[j].sum())
            chosen_clear = int(seen.sum())
    view = dict(
        eye=eyes[selected].round(6).tolist(),
        target=targets[selected].round(6).tolist(),
        lens=round(float(focal[selected]), 4),
    )
    counts = dict(
        grid_samples=len(weights),
        attempts=trials,
        candidates=len(eyes),
        original_in_frame=baseline,
        original_clear=baseline_clear,
        selected_in_frame=chosen,
        selected_clear=chosen_clear,
    )
    return view, counts


def compose(index, row):
    """If a whole building is concealed by foliage or an arcade, offer
    a second, labelled detail camera. Preserve the full camera and its score.
    """
    view, counts = plan(index, row)
    if counts["selected_clear"] >= 0.53 * counts["grid_samples"]:
        return view, counts
    base, x, z, normal, w, h = _frame(row)
    candidates = []
    for share in (0.41, 0.22):
        for u in (-0.31, 0.0, 0.31):
            start = base + x * (w * (u - share * 0.5))
            # Keep the sampled strip inside the measured plane.
            if u < 0:
                start += x * w * max(0.0, -u + share * 0.5 - 0.5)
            if u > 0:
                start -= x * w * max(0.0, u + share * 0.5 - 0.5)
            height = min(h * 0.51, w * share * 0.633, 7.7)
            if height < 2.5:
                continue
            scale = row["grid"]["spacing_m"]
            sub = dict(
                row,
                width_m=w * share,
                grade_in_grid_m=0.0,
                grid=dict(
                    row["grid"], corner_m=start.tolist(), size=[int(w * share / scale), int(height / scale)]
                ),
            )
            centre = start + x * w * share * 0.5 + z * (height * 0.43)
            sub["visit"] = dict(
                eye=(centre + normal * 6.7 - z * 0.644).tolist(), target=centre.tolist(), lens=22.0
            )
            alternative, test = plan(index, sub)
            if test["selected_clear"] > counts["selected_clear"]:
                candidates.append(
                    (test["selected_clear"] + share * 15, alternative, test, w * share, height)
                )
    if candidates:
        _, camera, stats, sx, sy = max(candidates, key=lambda c: c[0])
        counts["detail"] = dict(
            visit=camera,
            grid_samples=stats["grid_samples"],
            clear=stats["selected_clear"],
            size_m=[round(sx, 3), round(sy, 3)],
        )
    return view, counts


def place(geometry, source, destination):
    import bpy  # noqa: F401 - initialize Blender's built-in mathutils module.
    from roadworld.district.elevations import KEY
    from hashlib import sha256

    pages = _read(source / "register.json")
    blocks = Blocks(geometry)
    bins = defaultdict(list)
    for row in pages["items"]:
        if not KEY.fullmatch(row["id"]) or blocks.models[row["block_key"]]["sha256"] != row["block_sha256"]:
            raise ValueError("Invalid or changed street subject")
        xy = _frame(row)[0][:2]
        bins[tuple(np.rint(xy / 118.0).astype(int))].append(row)
    destination.mkdir(exist_ok=False, parents=True)
    for key, rows in bins.items():
        mid = np.array(key) * 118.0
        extent = max(np.linalg.norm(mid - _frame(r)[0][:2]) for r in rows)
        index = blocks.index(mid, extent + 81.0)
        for row in rows:
            path = source / (row["id"] + ".png")
            if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != row["source_sha256"]:
                raise ValueError("Changed projection")
            shutil.copyfile(path, destination / path.name)
            pose, info = compose(index, row)
            print(
                row["address"], info["original_clear"], info["selected_clear"], info["attempts"], flush=True
            )
            row["framing"] = dict(source="GLB sightlines", initial=row["visit"], **info)
            row["visit"] = pose
        del index
    (destination / "register.json").write_text(
        json.dumps(pages, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    place(args.geometry, args.source, args.destination)


if __name__ == "__main__":
    main()
