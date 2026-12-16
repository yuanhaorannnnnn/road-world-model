"""Stream version-checked district GLBs into a size-bounded hardware cache."""

from collections import OrderedDict
from functools import partial
from io import BytesIO

import numpy as np
from PIL import Image

from ..district.camera import _decode, TILED
from ..district.geometry import distance, primitives
from ..scenery.light import grain
from .stream import Staging
from .surfaces import IDENTITY, Lighting, retain, texture


class Tile:
    def __init__(self):
        self.parts = []
        self.size = 0


def _vertices(part, textures):
    """XYZ, UV, sRGB factor, normal, roughness, metalness and shader mode."""
    name = part.label
    pbr = part.material["pbrMetallicRoughness"]
    v = np.zeros((len(part.xyz), 14), np.float32)
    v[:, :3] = part.xyz
    v[:, 5:8] = np.asarray(pbr["baseColorFactor"][:3], np.float32)
    if part.colors is not None:
        v[:, 5:8] *= part.colors[:, :3] / np.float32(255)
    np.power(v[:, 5:8].clip(0, 1), np.float32(1.0 / 2.2), out=v[:, 5:8])
    if part.normal is not None:
        v[:, 8:11] = part.normal
    v[:, 11] = pbr.get("roughnessFactor", 1.0)
    v[:, 12] = pbr.get("metallicFactor", 0.0)
    shader = 10
    maps = (0, 0, 0, 0)
    if part.photo is not None:
        v[:, 3:5] = part.uv
        shader = 13 if name == "Foliage" else 14 if name in ("Capture", "Aerial", "Backdrop") else 12
    elif name in TILED and TILED[name][0] in textures:
        kind, scale, factor = TILED[name]
        suffix = kind.removesuffix("_diff")
        v[:, 3:5] = part.xyz[:, :2] / scale
        if name == "Timber":
            v[:, 4] += part.xyz[:, 2] / scale
        v[:, 5:8] = factor
        shader = 17 if name == "Asphalt" and "worn_diff" in textures else 11
        maps = (
            textures[kind],
            textures[suffix + "_nor_gl"],
            textures[suffix + "_rough"],
            textures.get("worn_diff", 0),
        )
    elif name in ("Glass", "Ripple"):
        shader = 15
    elif name == "Water":
        shader = 16
    elif name in ("Paving", "Sidewalk", "Gravel"):
        shader = 19
        v[:, 5:8] *= 0.916
    v[:, 13] = shader
    return v, maps


class _Parts(list):
    nbytes = 0


def _prepare(catalogue, textures, row, limit):
    if limit is not None and row["bytes"] > limit:
        return None
    parts = _Parts()
    for part in primitives(catalogue.read(row)):
        # A transparent pane cannot stand in for optical geometry.
        if part.label in ("WaterCapture", "Transient", "Glazing"):
            continue
        # Check packed array sizes before allocating a speculative mesh or
        # expanding a highly compressed texture. Actual use has no such cap.
        if limit is not None:
            size = parts.nbytes + (len(part.xyz) * 14 + part.indices.size) * 4
            if size > limit:
                return None
            if part.photo is not None:
                with Image.open(BytesIO(part.photo)) as img:
                    if size + img.width * img.height * 4 > limit:
                        return None
        v, maps = _vertices(part, textures)
        # Keep just the indices, not a memory view of the complete GLB.
        indices = part.indices.astype(np.int32)
        image = _decode(part.photo) if part.photo is not None else None
        parts.nbytes += v.nbytes + indices.nbytes + (image.nbytes if image is not None else 0)
        parts.append((part.label, v, indices, maps, image))
    return parts


def _centre(pose):
    return np.floor(pose[:2, 3] / 64.0) * 64.0 + 32.0


class District:
    def __init__(self, device, source, *, budget=800 * 1024**2):
        self.source = source
        self.doc = source.catalogue.doc
        self.bytes = 0
        self.budget = budget
        self.cache = OrderedDict()
        self.textures = {}
        for key, record in self.doc["textures"].items():
            if key == "dome" or key.startswith(("asphalt_", "grass_", "wood_", "ballast_", "worn_")):
                self.textures[key] = texture(
                    device, self, _decode(source.catalogue.read(record)), key != "dome"
                )
        water = self.doc["layers"].get("water", [])
        height = water[0]["bounds"][0][2] if water else None
        self.light = Lighting(
            source.sun, self.textures["dome"], texture(device, self, grain(), True), height, city=True
        )
        self.misses = 0
        self.staging = Staging(partial(_prepare, source.catalogue, self.textures))
        self._reset_forecast()

    def _tile(self, device, row):
        key = row["key"]
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        tile = Tile()
        self.misses += 1
        for name, v, indices, maps, image in self.staging.take(row):
            handle = retain(tile, device.upload(v, indices))
            tile.size += v.nbytes + indices.nbytes
            if image is not None:
                maps = (texture(device, tile, image), 0, 0, 0)
                tile.size += image.nbytes * 4 // 3
            tile.parts.append((name, (handle, *maps)))
        self.bytes += tile.size
        self.cache[key] = tile
        return tile

    def _blockers(self, centre):
        for row in self.doc["layers"].get("buildings", []):
            if distance(row["bounds"], centre) <= 172.0:
                yield row

    def _shadow_trees(self, centre):
        src = self.source
        near = np.flatnonzero(np.sum((src.canopy[:, :2] - centre) ** 2, axis=1) < 157.0**2)
        for i in near:
            yield self.doc["trees"][src.instances[i]["family"]][2], src.transforms[i]

    def prepare(self, device, pose):
        """Populate the initial view before a new run. Never draw or advance."""
        if np.max(np.abs(pose[:3, 3])) > 1.0e7:
            raise ValueError("District view outside local coordinate frame")
        centre = _centre(pose)
        rows = {row["key"]: row for row in self._blockers(centre)}
        for _, row, _, _ in self.source._potential(pose):
            rows[row["key"]] = row
        for row, _ in self._shadow_trees(centre):
            rows[row["key"]] = row
        items = list(rows.values())
        # Keep the hardware trim cadence independent of CPU prediction slots.
        count = min(16, self.staging.capacity)
        for start in range(0, len(items), count):
            batch = items[start : start + count]
            self.staging.predict(batch, self.cache)
            for row in batch:
                self._tile(device, row)
            self._trim()
        self._reset_forecast()

    def _trim(self):
        while self.bytes > self.budget and self.cache:
            _, tile = self.cache.popitem(last=False)
            self.bytes -= tile.size

    def _reset_forecast(self):
        self.previous = None
        self.anchor = None
        self.probes = [(), (), ()]
        self.turn = 0
        self.crossing = None
        self.shadows = ()

    def _future_shadows(self, centre, future):
        # A segment of at most one cell can cross both grid axes. Include
        # both intermediate cells even when the camera cuts a corner.
        crossing = (*centre, *future)
        if crossing != self.crossing:
            self.crossing = crossing
            rows = {}
            cells = ((future[0], centre[1]), (centre[0], future[1]), tuple(future))
            for xy in dict.fromkeys(cells):
                if xy == tuple(centre):
                    continue
                for row in self._blockers(xy):
                    rows[row["key"]] = row
                for row, _ in self._shadow_trees(xy):
                    rows[row["key"]] = row
            self.shadows = tuple(rows.values())
        return self.shadows

    def _predict(self, pose, centre):
        # Predict from observed displacement, including reverse and sideways
        # movement. A jump invalidates the direction, never the visibility cut.
        step = 0.0
        if self.previous is not None:
            step = np.linalg.norm(pose[:3, 3] - self.previous[:3, 3])
            if step > 64.0 or self.previous[:3, 2] @ pose[:3, 2] < 0.8:
                self._reset_forecast()
                step = 0.0
        self.previous = pose.copy()
        axis = pose[:3, 2]
        if self.anchor is not None:
            movement = pose[:3, 3] - self.anchor[:3, 3]
            distance_m = np.linalg.norm(movement)
            if distance_m < 2.0 and self.anchor[:3, 2] @ axis > 0.999:
                self.staging.pump()
                return
            if distance_m > 0.1:
                axis = movement / distance_m
        self.anchor = self.previous

        # Spread the near, intermediate and far views over separate frames.
        # Keep all three cuts so a long look-ahead cannot skip a short-lived LOD.
        horizon = min(64.0, max(12.0, step * 48.0))
        ahead = pose.copy()
        ahead[:3, 3] += horizon * axis
        shadows = self._future_shadows(centre, _centre(ahead))
        ahead[:3, 3] = pose[:3, 3] + horizon * (0.125, 0.5, 1.0)[self.turn] * axis
        self.probes[self.turn] = [item[1] for item in self.source._potential(ahead, margin=0.4)]
        self.turn = (self.turn + 1) % len(self.probes)
        near, middle, far = self.probes
        self.staging.predict((*near, *shadows, *middle, *far), self.cache)

    def _shadow_list(self, device, centre):
        keys = []
        poses = []
        for row in self._blockers(centre):
            for label, key in self._tile(device, row).parts:
                if label not in ("Metal", "Glass", "Trim"):
                    keys.append(key)
                    poses.append(IDENTITY)
        for row, transform in self._shadow_trees(centre):
            for _, key in self._tile(device, row).parts:
                keys.append(key)
                poses.append(transform)
        return np.asarray(keys, np.int32).reshape(-1, 5), np.asarray(poses, np.float32).reshape(-1, 4, 4)

    def _visible(self, device, pose):
        keys = []
        matrices = []
        for _, row, transform, keep in self.source._potential(pose):
            for label, key in self._tile(device, row).parts:
                if label == "Capture" and not keep:
                    continue
                keys.append(key)
                matrices.append(IDENTITY if transform is None else transform)
        return np.asarray(keys, np.int32).reshape(-1, 5), np.asarray(matrices, np.float32).reshape(-1, 4, 4)

    def draw(self, device, pose):
        if np.max(np.abs(pose[:3, 3])) > 1.0e7:
            raise ValueError("District view outside local coordinate frame")
        centre = _centre(pose)
        self.light.draw(
            device,
            pose,
            centre,
            224.0,
            lambda: self._shadow_list(device, centre),
            lambda: self._visible(device, pose),
        )
        self._trim()
        self._predict(pose, centre)
