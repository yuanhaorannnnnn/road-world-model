"""Decoder for the static, textured b3dm subset in the Zürich 2025 mesh.

Intentionally fails on unsupported formats. No external URIs, executable
extensions, or arbitrary transforms from an uploaded glTF are evaluated.
Building a district is an offline step with separately verified source data.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct

import numpy as np


@dataclass
class Patch:
    enu: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    jpeg: bytes


class SwissFrame:
    """Map ECEF to LV95, subtract CHGeo2004 undulation to obtain LN02 heights."""

    def __init__(self, geoid):
        from pyproj import Transformer

        self.llh = Transformer.from_crs(4978, 4979, always_xy=True)
        self.lv95 = Transformer.from_crs(4979, 2056, always_xy=True)
        path = Path(geoid).resolve(strict=True)
        self.ln02 = Transformer.from_pipeline(f'+proj=vgridshift +grids="{path}" +multiplier=-1')

    def project(self, ecef):
        lon, lat, h = self.llh.transform(*ecef.T, errcheck=True)
        east, north, _ = self.lv95.transform(lon, lat, h, errcheck=True)
        _, _, height = self.ln02.transform(lon, lat, h, errcheck=True)
        return np.column_stack([east, north, height])


def _binary(buf):
    magic, version, length, ft, fb, bt, bb = struct.unpack_from("<4s6I", buf)
    if magic != b"b3dm" or version != 1 or length != len(buf) or len(buf) > 32_000_000:
        raise ValueError("Expected a b3dm version 1 tile")
    if json.loads(buf[28:28+ft]) != {"BATCH_LENGTH": 0} or fb or bt or bb:
        raise ValueError("Expected an unbatched tile without external feature data")
    start = 28 + ft
    magic, version, length, count, chunk = struct.unpack_from("<4s3I4s", buf, start)
    if (magic, version, chunk) != (b"glTF", 2, b"JSON") or not 20 < length <= len(buf) - start:
        raise ValueError("Unsupported embedded GLB")
    offset = start + 20 + count
    doc = json.loads(buf[start+20:offset])
    size, kind = struct.unpack_from("<I4s", buf, offset)
    if kind != b"BIN\0" or offset + 8 + size != start + length:
        raise ValueError("Incomplete embedded GLB")
    if len(doc["buffers"]) != 1 or "uri" in doc["buffers"][0]:
        raise ValueError("Expected one embedded geometry buffer")
    return doc, memoryview(buf)[offset+8:offset+8+size]


def read_tile(data: bytes, frame) -> list[Patch]:
    doc, buf = _binary(data)

    def view(index):
        v = doc["bufferViews"][index]
        i, n = v.get("byteOffset", 0), v["byteLength"]
        if v["buffer"] or "byteStride" in v or i < 0 or n < 1 or i + n > len(buf):
            raise ValueError("Invalid packed buffer view")
        return buf[i:i+n]

    def array(index, kind, width):
        a = doc["accessors"][index]
        if (a["type"] != kind or a.get("sparse") or a.get("normalized")
                or a.get("byteOffset", 0) or not 0 < a["count"] <= 3_000_000):
            raise ValueError("Unsupported accessor")
        dtypes = {5121: "u1", 5123: "<u2", 5125: "<u4"} if kind == "SCALAR" else {5126: "<f4"}
        arr = np.frombuffer(view(a["bufferView"]), dtype=dtypes[a["componentType"]])
        if len(arr) != a["count"] * width or not np.isfinite(arr).all():
            raise ValueError("Bad vertex data")
        return arr.reshape(-1, width)

    # A b3dm contains Y-up glTF in an ECEF Z-up tile. Do all intermediate
    # transforms in float64: float32 at 4,000 km would lose kerb alignment.
    y_to_z = np.array([[1, 0, 0, 0], [0, 0, -1, 0],
                       [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    out, seen = [], set()

    def walk(node_id, parent):
        if node_id in seen or len(seen) >= 256:
            raise ValueError("Unexpected shared node or recursive scene")
        seen.add(node_id)
        node = doc["nodes"][node_id]
        if any(k in node for k in ("translation", "scale", "rotation", "skin")):
            raise ValueError("Expected static matrix transform")
        mat = parent
        if "matrix" in node:
            mat = parent @ np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
        for child in node.get("children", ()):
            walk(child, mat)
        if "mesh" not in node:
            return
        for p in doc["meshes"][node["mesh"]]["primitives"]:
            if p.get("mode", 4) != 4 or "extensions" in p:
                raise ValueError("Expected indexed triangles")
            points = array(p["attributes"]["POSITION"], "VEC3", 3)
            uv = array(p["attributes"]["TEXCOORD_0"], "VEC2", 2)
            faces = array(p["indices"], "SCALAR", 1).reshape(-1, 3)
            if faces.max() >= len(points) or len(points) != len(uv):
                raise ValueError("Out-of-bounds triangle")
            material = doc["materials"][p["material"]]["pbrMetallicRoughness"]
            texture = doc["textures"][material["baseColorTexture"]["index"]]
            image = doc["images"][texture["source"]]
            if "uri" in image or image["mimeType"] != "image/jpeg":
                raise ValueError("Expected an embedded JPEG")
            verts = frame.project(points @ mat[:3, :3].T + mat[:3, 3])
            if not np.isfinite(verts).all():
                raise ValueError("Tile outside geoid")
            out.append(Patch(verts, faces, uv, bytes(view(image["bufferView"]))))

    for node_id in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(node_id, y_to_z)
    if not out:
        raise ValueError("No tile geometry")
    return out
