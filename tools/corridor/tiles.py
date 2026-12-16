"""Metric quadtree for the city's open, static aerial photogrammetry tiles."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import shapely

from .photogrammetry import Patch, SwissFrame, read_tile


@dataclass(frozen=True, order=True)
class Address:
    zone: str
    level: int
    x: int
    y: int

    @property
    def label(self):
        return f"{self.zone}-{self.level}-{self.x}-{self.y}"

    def ancestor(self, level):
        if self.level < level:
            raise ValueError("Not an ancestor")
        return Address(self.zone, level, self.x >> (self.level-level), self.y >> (self.level-level))

    @classmethod
    def parse(cls, name):
        m = re.fullmatch(r"(\d{3}-\d{3})/[0-9a-f]{2}/(\d{1,2})-(\d+)-(\d+)\.b3dm", name)
        if not m:
            raise ValueError("Invalid source tile identifier")
        return cls(m[1], int(m[2]), int(m[3]), int(m[4]))


@dataclass(frozen=True)
class Tile:
    name: str
    address: Address
    distance: float
    bbox: tuple
    error_m: float


class Tiles:
    def __init__(self, site, origin, *, partial=False):
        root = site.root/"mesh"
        self.origin = np.asarray(origin)
        self.folder = root/"raw"
        self.ref = SwissFrame(site.data/"CHGeo2004.tif")
        self.partial = partial
        self.hashes = json.loads((root/"hashes.json").read_bytes()) if not partial else {}
        self.nodes = {}
        self.children = defaultdict(list)
        for name, level, distance, box, heights, error, _ in json.loads((root/"coverage.json").read_bytes()):
            if level < 10:
                continue
            address = Address.parse(name)
            if address in self.nodes or address.level != level or level > 14:
                raise ValueError("Unexpected tile hierarchy")
            bbox = np.asarray(box).reshape((2,2)) - self.origin[:2]
            node = Tile(name, address, distance, tuple(bbox.ravel()), error)
            self.nodes[address] = node
            if level > 10:
                self.children[address.ancestor(level-1)].append(address)
        for keys in self.children.values():
            keys.sort()
        self.selected = {}
        for row in json.loads((root/"selection.json").read_bytes()):
            k = Address.parse(row[0])
            if not partial and row[0] not in self.hashes:
                raise ValueError(f"Missing source {row[0]}")
            if not partial or (self.folder/row[0]).is_file():
                self.selected[k] = self.nodes[k]

    @lru_cache(maxsize=360)
    def read(self, key):
        node = self.selected[key]
        raw = (self.folder/node.name).read_bytes()
        if not self.partial and hashlib.sha256(raw).hexdigest() != self.hashes[node.name]:
            raise ValueError(f"Changed survey mesh {node.name}")
        result = []
        lo, hi = np.asarray(node.bbox).reshape(2,2)
        for patch in read_tile(raw, self.ref):
            local = patch.enu - self.origin
            if not ((local[:,:2] >= lo - 1.).all() and (local[:,:2] <= hi + 1.).all()):
                raise ValueError(f"Incorrect transform {node.name}")
            result.append(Patch(local.astype("<f4"), patch.faces, patch.uv, patch.jpeg))
        return result

    @cached_property
    def index(self):
        nodes = list(self.selected)
        return nodes, shapely.STRtree(shapely.box(*np.asarray([self.selected[k].bbox for k in nodes]).T))

    def near(self, footprint, level=14):
        nodes, tree = self.index
        return [nodes[i] for i in sorted(tree.query(footprint)) if nodes[i].level == level]

    def cut(self, address, level):
        """Refine only when every nonempty child is available."""
        keys = self.children.get(address)
        if level <= address.level or not keys or not all(k in self.selected for k in keys):
            return [address]
        return [child for k in keys for child in self.cut(k, level)]

    def catalogue(self):
        """Group siblings in 75 m blocks. Retain intermediate tiers for mobile."""
        for key in sorted(self.selected):
            if key.level > 12:
                continue
            if key.level == 12:
                tiers = [self.cut(key, lvl) for lvl in (12,13,14)]
                tiers = [t for i,t in enumerate(tiers) if not i or t != tiers[i-1]]
                children = []
            else:
                tiers = [[key]]
                children = self.children.get(key, [])
                if not all(k in self.selected for k in children):
                    children = []
            yield key, tiers, children


def texture_atlas(photos, gutter=4, max_size=4096, scale=1.):
    """Pack UV islands without moving samples relative to the measured geometry."""
    import cv2
    from PIL import Image
    from io import BytesIO

    if not photos:
        raise ValueError("No photographs for atlas")
    if len(photos) == 1 and scale == 1.:
        return photos[0], [(np.ones(2), np.zeros(2))]
    images = []
    for data in photos:
        with Image.open(BytesIO(data)) as f:
            if max(f.size) > max_size:
                raise ValueError("Excessive tile dimensions")
            a = np.asarray(f.convert("RGB"))
        if scale != 1:
            a = cv2.resize(a, (max(1, round(a.shape[1]*scale)), max(1, round(a.shape[0]*scale))),
                           interpolation=cv2.INTER_AREA)
        images.append(a)
    dimensions = np.array([[m.shape[1], m.shape[0]] for m in images], dtype=int)
    padded = dimensions + 2*gutter
    order = np.argsort(-padded[:,1], kind="stable")
    target = max(int(padded[:,0].max()), int(np.sqrt(np.prod(padded, axis=1).sum())))
    best = None
    for width in np.unique(np.clip(np.linspace(.85, 1.58, 16)*target, padded[:,0].max(), max_size).astype(int)):
        u = v = pitch = used = 0
        xy = np.zeros_like(dimensions)
        for idx in order:
            w, h = padded[idx]
            if u + w > width:
                u, v, pitch = 0, v+pitch, 0
            xy[idx] = [u, v]
            u += w
            pitch = max(pitch, h)
            used = max(used, u)
        height = v+pitch
        if height <= max_size and (best is None or height*used < best[0]):
            best = height*used, used, height, xy
    if best is None:
        raise ValueError("Split the group into smaller texture pages")
    _, width, height, xy = best
    pixels = np.full((height, width, 3), [101, 108, 105], dtype=np.uint8)
    fit = []
    for img, (x,y), (w,h), dim in zip(images, xy, padded, dimensions):
        pixels[y:y+h,x:x+w] = cv2.copyMakeBorder(img, gutter, gutter, gutter, gutter, cv2.BORDER_REPLICATE)
        fit.append((dim / [width, height], (np.array([x,y]) + gutter)/[width, height]))
    out = BytesIO()
    Image.fromarray(pixels).save(out, format="JPEG", quality=93, subsampling=0)
    return out.getvalue(), fit
