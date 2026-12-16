"""Small self-contained GLBs with one metric road frame and no external URIs."""
from __future__ import annotations

from collections import defaultdict
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np

from roadworld.scenery.gltf import Binary


def normals(xyz, tri):
    v0, v1, v2 = xyz[tri].transpose(1,0,2)
    n = np.cross(v1-v0, v2-v0)
    n0 = np.zeros_like(xyz, dtype=np.float32)
    for i in range(3):
        np.add.at(n0, tri[:, i], n)
    length = np.linalg.norm(n0, axis=1)
    n0[length < 1.e-10] = [0.,0.,1.]
    return n0 / np.linalg.norm(n0, axis=1)[:,None]


class Mesh:
    def __init__(self):
        self.bin = Binary()
        self.parts = []
        self.materials = []
        self.low = np.full(3, np.inf)
        self.high = -self.low
        self.faces = 0
        self.vertices = 0
        self.unlit = False

    def jpeg(self, data, name):
        image = len(self.bin.images)
        self.bin.images.append(dict(bufferView=self.bin.block(data), mimeType="image/jpeg", name=name))
        self.bin.textures.append(dict(source=image, name=name))
        return len(self.bin.textures)-1

    def material(self, label, base=(1.,1.,1.), roughness=.83, metal=0., *,
                 double=False, texture=None, unlit=False, extras=None, alpha=None, opacity=None):
        pbr = dict(baseColorFactor=[*base, 1.], metallicFactor=metal, roughnessFactor=roughness)
        if texture is not None:
            pbr["baseColorTexture"] = dict(index=texture)
        material = dict(name=label, doubleSided=double, pbrMetallicRoughness=pbr)
        if alpha is not None:
            material.update(alphaMode="MASK", alphaCutoff=alpha)
        if opacity is not None:
            if alpha is not None or not 0.<opacity<1.:
                raise ValueError("Expected a translucent material without cutouts")
            material["alphaMode"]="BLEND"
            pbr["baseColorFactor"][3]=opacity
        if extras is not None:
            material["extras"] = extras
        if unlit:
            material["extensions"] = {"KHR_materials_unlit": {}}
            self.unlit = True
        self.materials.append(material)
        return len(self.materials)-1

    def primitive(self, vertices, faces, material, *, uv=None, color=None, normal=None,
                  uv1=None, tags=None):
        v = np.asarray(vertices, dtype="<f4")
        t = np.asarray(faces)
        if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
                or t.ndim != 2 or t.shape[1] != 3 or not len(t)
                or t.min() < 0 or t.max() >= len(v) or t.dtype.kind not in "iu"):
            raise ValueError("Expected finite indexed triangles")
        self.low = np.minimum(self.low, v.min(0))
        self.high = np.maximum(self.high, v.max(0))
        self.faces += len(t)
        self.vertices += len(v)
        attrs = dict(POSITION=self.bin.stream(v, position=True))
        for name, value, dim in (("TEXCOORD_0",uv,2), ("NORMAL",normal,3),
                                 ("TEXCOORD_1",uv1,2), ("COLOR_0",color,4)):
            if value is None:
                continue
            colors = name == "COLOR_0"
            value = np.asarray(value, "u1" if colors else "<f4")
            if value.shape != (len(v),dim) or not np.isfinite(value).all():
                raise ValueError(f"Bad vertex attribute {name}")
            attrs[name] = self.bin.stream(value, normalized=colors)
        indices = self.bin.stream(t.reshape(-1).astype("<u2" if len(v) < 65536 else "<u4"), index=True)
        part = dict(attributes=attrs, material=material, indices=indices)
        if tags:
            part["extras"] = tags
        self.parts.append(part)

    def encode(self, kind, **metadata):
        if not self.parts:
            raise ValueError("Empty geometry")
        return self.bin.encode(self.parts, self.materials,
            {"schema":"roadworld.district-geometry.v1", "layer":kind, **metadata},
            scene_name="Survey district", generator="Roadworld",
            extensions=["KHR_materials_unlit"] if self.unlit else [])

    def write(self, folder, key, kind, **metadata):
        raw = self.encode(kind, **metadata)
        path = Path(folder)/key
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".writing")
        temp.write_bytes(raw)
        temp.replace(path)
        return dict(key=key, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                    bounds=np.around([self.low,self.high],3).tolist(),
                    vertices=self.vertices, faces=self.faces)


def _pack_page(model, tiles, sources, scale, page, partition):
    from .tiles import texture_atlas
    patches = [p for k in sources for p in tiles.read(k)]
    try:
        data, transforms = texture_atlas([p.jpeg for p in patches], scale=scale)
    except ValueError:
        if len(sources) < 2:
            raise
        mid = len(sources)//2
        _pack_page(model, tiles, sources[:mid], scale, page+"a",partition)
        _pack_page(model, tiles, sources[mid:], scale, page+"b",partition)
        return
    offset = 0
    verts, texcoords, triangles = [], [], []
    for p, (factor, bias) in zip(patches, transforms):
        verts.append(p.enu)
        texcoords.append(p.uv * factor + bias)
        triangles.append(p.faces.astype(np.int32) + offset)
        offset += len(p.enu)
    # Winding follows the original capture. No synthetic back wall is added.
    tid = model.jpeg(data, "Aerial " + page)
    xyz, tri, uv = np.vstack(verts),np.vstack(triangles),np.vstack(texcoords)
    if partition is None:
        mat = model.material("Aerial", texture=tid, unlit=True, double=True)
        model.primitive(xyz,tri,mat,uv=uv)
        return
    land, water, moving = partition(xyz,tri)
    for label,take in (("Capture",land & ~(water | moving)),("WaterCapture",water & ~moving),
                       ("Transient",moving),("Backdrop",~(land | water | moving))):
        if not take.any():
            continue
        mat = model.material(label, texture=tid, unlit=True, double=True)
        idx, local = np.unique(tri[take].ravel(),return_inverse=True)
        model.primitive(xyz[idx],local.reshape(-1,3),mat,uv=uv[idx])


def aerial_model(tiles, keys, *, partition=None, scale=1.):
    model = Mesh()
    _pack_page(model, tiles, keys, scale, "0", partition)
    return model
