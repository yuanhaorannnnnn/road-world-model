"""Project visual street furniture onto the actually displayed ground.

Contact and suspended structures have their own height sources. The only
intersections considered here are vertical lines with published ground
blocks, excluding markings and decorative overlays. No nearest-tile snapping.
"""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import shapely

from roadworld.district.geometry import primitives, verified
from .diagnostics import _height_query

LAYERS = frozenset(("Asphalt", "Sidewalk", "Stone", "Grass", "Mulch", "Gravel", "Ballast", "Paving"))


class MeshHeights:
    def __init__(self, bounds, tile):
        self.tree = shapely.STRtree(bounds)
        self.tile = tile

    @classmethod
    def during_build(cls, blocks):
        # Use exactly the float32 vertices that will reach the reader. Freeze
        # the set of allowed faces before drawing any track or fastenings.
        pieces = []
        bounds = []
        for box, builder in blocks:
            cells = tuple((v, f) for key, qs in builder.items.items() if key in LAYERS
                          for v, f, _, _ in qs)
            if cells:
                pieces.append(cells)
                # Seam tolerance for a float32 value near the tile perimeter.
                bounds.append(box.buffer(0.0002))
        return cls(bounds, pieces.__getitem__)

    def height(self, points):
        xy = np.asarray(points, dtype=float)
        if xy.ndim == 0 or xy.shape[-1] != 2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite local coordinates in metres")
        result = np.full(xy.size // 2, -np.inf)
        points = xy.reshape(-1, 2)
        ids, nodes = self.tree.query(shapely.points(points))
        for index in np.unique(nodes):
            indices = ids[nodes == index]
            at = points[indices]
            for verts, tri in self.tile(int(index)):
                result[indices] = np.maximum(result[indices], _height_query(at, verts, tri))
        result[~np.isfinite(result)] = np.nan
        return result.reshape(xy.shape[:-1])


class GroundSkin(MeshHeights):
    def __init__(self, folder, *, cap=False):
        self.folder = Path(folder)
        self.cap = cap
        table = "shore.json" if cap else "ground.json"
        self.table = list(json.loads((self.folder / table).read_bytes()).values())
        self.quay = None
        if not cap and (self.folder / "shore.json").is_file():
            self.quay = GroundSkin(self.folder, cap=True)
        self.names = [row["key"] for row in self.table]
        if not self.table or len(set(self.names)) != len(self.names):
            raise ValueError("Expected distinct ground tiles")
        # Keep the cache local to one street build. A second build can
        # observe different files under the same names.
        super().__init__(
            [shapely.box(*r["bounds"][0][:2], *r["bounds"][1][:2]) for r in self.table],
            lru_cache(maxsize=12)(self._tile),
        )

    def _tile(self, index):
        parts = primitives(verified(self.folder, self.table[index]))
        allowed = {"Stone"} if self.cap else LAYERS
        return tuple((p.xyz.astype(float), p.indices) for p in parts if p.label in allowed)

    def fittings(self, xy, fallback):
        """Use a surveyed edge cap only if the ray missed the horizontal cut.

        Overhead volumes can also be Stone. Do not extend a fixture to the
        high deck of an unrelated overpass above its intended footprint.
        """
        levels = self.height(xy)
        used = np.zeros_like(levels, dtype=bool)
        missing = ~np.isfinite(levels)
        if self.quay is not None and missing.any():
            caps = self.quay.height(np.asarray(xy)[missing])
            local = np.broadcast_to(fallback, levels.shape)[missing]
            # One metre is a search depth in the object placement pass.
            nearby = np.abs(caps - local) < 1.0
            used[missing] = nearby
            levels[missing] = np.where(nearby, caps, np.nan)
        return levels, used


def seat_placement(skin, tasks, initial, support, caps, valid):
    """Retain the surveyed centre, resolve slopes by varying the support frame.

    A fixed backrest keeps the bench facing its neighbourhood. Backless
    seats may have a narrower cantilever base on a stone quay. The pair of
    widths, angle preference and loss terms are modelling choices. Missing
    ground is explicitly preserved if all candidates fail.
    """
    proposals = []
    pick = []
    cursor = 0
    for j, (_, note, xy, forward, pins, model, attr) in enumerate(tasks):
        low = cursor
        cursor += len(pins)
        h = support[low:cursor]
        if note["category"] != "seats" or len(h) != 4:
            continue
        broken = not np.isfinite(h).all()
        if not broken and np.ptp(h) < 0.12:
            continue
        # Work in the actual seat frame. Foot positions retain their order.
        side = np.array([-forward[1], forward[0]])
        offsets = (pins - xy) @ np.array([forward, side]).T
        widths = [1.0, 0.61, 0.34] if (broken and model.startswith("ohne")) else [1.0]
        first = len(proposals)
        for shrink in widths:
            for deg in (0, -12, 12, -27, 27, -44, 44, -67, 67, 90):
                if shrink == 1.0 and deg == 0:
                    continue
                a = np.deg2rad(deg)
                front = np.cos(a) * forward + np.sin(a) * side
                ends = xy + np.array([-0.984, 0.984])[:, None] * front
                if any(not valid(p) for p in ends):
                    continue
                width = np.array([-front[1], front[0]]) * shrink
                locations = xy + offsets @ np.stack([front, width])
                proposals.append((deg, shrink, front, locations, initial[j]))
        if len(proposals) > first:
            pick.append((j, low, first, len(proposals)))
    if not proposals:
        return
    points = np.stack([q[3] for q in proposals])
    previous = np.array([q[4] for q in proposals])
    heights, bank = skin.fittings(points, previous[:, None])

    def score(q, angle=0.0, width=1.0):
        hits = np.isfinite(q)
        spread = float(np.ptp(q[hits])) if hits.any() else 0.0
        return (int((~hits).sum()), spread + 0.11 * abs(angle) / 90.0 + 0.04 * (1.0 - width))

    for j, low, first, last in pick:
        which = slice(low, low + 4)
        best = score(support[which])
        choice = None
        for i in range(first, last):
            loss = score(heights[i], *proposals[i][:2])
            if loss < best:
                best = loss
                choice = i
        if choice is None:
            continue
        deg, shrink, front, locations, _ = proposals[choice]
        b, note, xy, _, _, model, attr = tasks[j]
        note["inferred_heading_correction_deg"] = deg
        note["seat_base_fraction"] = shrink
        tasks[j] = (b, note, xy, front, locations, model, attr)
        support[which] = heights[choice]
        caps[which] = bank[choice]
