"""Write one self-contained glTF 2.0 binary from the checked synthetic mesh.

Positions are the original Z-up road coordinates. A single root transform
places them in right-handed glTF (+Y up). Ordinary viewers get PBR materials
and road markings. The Studio also reads the embedded sky and shadow chart.
"""

from io import BytesIO
import json
import math
import struct

from numba import njit
import numpy as np
from PIL import Image

from .geometry import CEMENT, DECK, MOUNTAIN, WINDOW
from .light import _asphalt

NAMES = ("Objects", "Asphalt", "Water", "Mountain", "Trees", "Windows", "Enamel", "Concrete", "Outcrop")
SCENE_NAME = "scenery.glb"


def _pad(raw, char):
    return raw + char * (-len(raw) % 4)


def _chunk(data, kind):
    return struct.pack("<I4s", len(data), kind) + data


@njit(cache=True, nogil=True)
def _asphalt_tile(grain, half_width):
    width, height = 1024, 1024
    rgb = np.empty((height, width, 3), np.uint8)
    for j in range(height):
        for i in range(width):
            s = 14 * (j + 0.5) / height
            t = half_width * (2 * (i + 0.5) / width - 1)
            color = _asphalt(s, t, half_width, grain, 0.011)
            for k in range(3):
                rgb[j, i, k] = min(255, max(0, color[k] + 0.5))
    return rgb


def _facade_tile():
    y, x = np.mgrid[:512, :512]
    t = (y + 0.5) / 64.0
    s = (x + 0.5) / 32.0
    tint = np.where((s % 1 < 0.07) | (t % 1 < 0.094), 0.52, np.where(t % 1 > 0.84, 1.0, 0.88))
    rgb = np.stack([tint] * 3, axis=-1)
    bright = np.sin(np.floor(t) * 218.37 + np.floor(s) * 31.1) * 1231.31 % 1 > 0.91
    rgb[bright & (s % 1 > 0.09) & (t % 1 > 0.11) & (t % 1 < 0.8)] = [1.0, 0.79, 0.44]
    return np.rint(rgb * 255).astype(np.uint8)


class Binary:
    def __init__(self):
        self.data = BytesIO()
        self.accessors = []
        self.views = []
        self.images = []
        self.textures = []

    def block(self, raw, **metadata):
        self.views.append(dict(buffer=0, byteOffset=self.data.tell(), byteLength=len(raw), **metadata))
        self.data.write(_pad(raw, b"\0"))
        return len(self.views) - 1

    def texture(self, name, raw, *, jpeg=False):
        stream = BytesIO()
        if jpeg:
            Image.fromarray(raw).save(stream, "JPEG", quality=94, subsampling=0)
        else:
            Image.fromarray(raw).save(stream, "PNG", compress_level=2)
        self.images.append(
            dict(
                bufferView=self.block(stream.getvalue()),
                mimeType="image/jpeg" if jpeg else "image/png",
                name=name,
            )
        )
        i = len(self.images) - 1
        self.textures.append(dict(source=i, name=name))
        return i

    def stream(self, array, *, index=False, position=False, normalized=False):
        dtype = {
            np.dtype(name): code for name, code in (("<f4", 5126), ("u1", 5121), ("<u2", 5123), ("<u4", 5125))
        }
        kind = "SCALAR" if array.ndim == 1 else f"VEC{array.shape[1]}"
        entry = dict(
            bufferView=self.block(array.tobytes(), target=34963 if index else 34962),
            componentType=dtype[array.dtype],
            count=len(array),
            type=kind,
        )
        if normalized:
            entry["normalized"] = True
        if position:
            entry.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        self.accessors.append(entry)
        return len(self.accessors) - 1

    def encode(self, parts, materials, metadata, *, scene_name="Synthetic road environment",
               generator="Roadworld landscape", extensions=()):
        q = math.sqrt(0.5)
        doc = dict(
            asset=dict(version="2.0", generator=generator),
            scene=0,
            scenes=[dict(nodes=[0], name=scene_name, extras=dict(roadworld=metadata))],
            nodes=[dict(mesh=0, rotation=[-q, 0, 0, q], name="Road frame")],
            meshes=[dict(primitives=parts)],
            buffers=[dict(byteLength=self.data.tell())],
            bufferViews=self.views,
            accessors=self.accessors,
            materials=materials,
            images=self.images,
            textures=self.textures,
        )
        if extensions:
            doc["extensionsUsed"] = list(extensions)
        for key in ("images", "textures"):
            if not doc[key]:
                del doc[key]
        text = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")
        head = _chunk(_pad(text, b" "), b"JSON")
        blob = _chunk(self.data.getvalue(), b"BIN\0")
        return struct.pack("<4sII", b"glTF", 2, 12 + len(head) + len(blob)) + head + blob


def _vertices(mesh, mask):
    # A corner can be shared only with the same source vertex and base colour.
    faces = mesh.faces[mask]
    colors = mesh.material[mask, :3].astype(np.int64)
    rgb = (colors[:, 0] << 16) | (colors[:, 1] << 8) | colors[:, 2]
    unique, order = np.unique(((faces.astype(np.int64) << 24) | rgb[:, None]).ravel(), return_inverse=True)
    vertices = mesh.vertices[unique >> 24]
    srgb = np.stack(((unique >> 16) & 255, (unique >> 8) & 255, unique & 255), axis=1)
    # glTF vertex colours are linear, with 4-byte aligned strides.
    color = np.full((len(unique), 4), 255, np.uint8)
    linear = np.where(srgb <= 10, srgb / (255.0 * 12.92), ((srgb / 255.0 + 0.055) / 1.055) ** 2.4)
    color[:, :3] = np.rint(linear * 255).astype(np.uint8)
    indices = order.astype("<u2" if len(unique) < 65535 else "<u4")
    return vertices[:, :3], vertices[:, 3:].copy(), color, indices


def glb(scene, descriptor, mesh_sha256):
    binary = Binary()
    parts = []
    materials = []
    mesh = scene.mesh
    for k, label in enumerate(NAMES):
        use = mesh.material[:, 5] == k
        if not use.any():
            continue
        xyz, uv, color, indices = _vertices(mesh, use)
        avg = mesh.material[use, 3:5].mean(0) / 255.0
        pbr = dict(roughnessFactor=float(avg[0]), metallicFactor=float(avg[1]))
        if k == DECK:
            color[:] = 255
            uv[:, [0, 1]] = np.column_stack((0.5 + 0.5 * uv[:, 1] / scene.half_width, uv[:, 0] / 14))
            pbr["baseColorTexture"] = dict(
                index=binary.texture(
                    "Wearing course", _asphalt_tile(scene.noise, scene.half_width), jpeg=True
                )
            )
        if k == WINDOW:
            uv /= np.array([26.72, 30.4], np.float32)
            pbr["baseColorTexture"] = dict(index=binary.texture("Glazing", _facade_tile()))
        attrs = {
            "POSITION": binary.stream(xyz, position=True),
            "COLOR_0": binary.stream(color, normalized=True),
        }
        # Road and facade textures + the two surfaces that use procedural UVs.
        # In particular, instanced branches do not need a stream of zero UVs.
        if k in (DECK, WINDOW, CEMENT, MOUNTAIN):
            attrs["TEXCOORD_0"] = binary.stream(uv)
        parts.append(
            dict(
                attributes=attrs, indices=binary.stream(indices, index=True), material=len(materials), mode=4
            )
        )
        materials.append(dict(name=label, pbrMetallicRoughness=pbr, doubleSided=True, extras=dict(surface=k)))
    q = np.clip(np.rint((scene.depths + 100.0) * 128), 0, 65535).astype(np.uint16)
    shadow = np.stack([q >> 8, q & 255, np.zeros_like(q)], axis=2).astype(np.uint8)
    metadata = dict(
        schema=descriptor["schema"],
        name=descriptor["name"],
        style=descriptor["style"],
        mesh_sha256=mesh_sha256,
        seed=descriptor["seed"],
        triangles=len(mesh.faces),
        half_width=scene.half_width,
        sea_level=scene.sea_level,
        sun=scene.sun.tolist(),
        chart=scene.chart.tolist(),
        sky=binary.texture("Sky", scene.sky, jpeg=True),
        grain=binary.texture("Material noise", scene.noise),
        shadows=binary.texture("Sun heights", shadow),
        units="m",
        collision=False,
        scan=False,
    )
    return binary.encode(parts, materials, metadata)
