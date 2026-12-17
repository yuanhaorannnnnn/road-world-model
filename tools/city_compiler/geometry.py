"""Small district GLB encoder, OBJ ingestion and complete photographic cuts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
import json
import math
import posixpath
import struct
import zipfile

import numpy as np
from PIL import Image


@dataclass
class Mesh:
    xyz: np.ndarray
    faces: np.ndarray
    label: str
    color: tuple = (1.0, 1.0, 1.0)
    uv: np.ndarray | None = None
    photo: bytes | None = None
    roughness: float = 0.85
    metallic: float = 0.0
    normals: np.ndarray | None = None

    def subset(self, mask):
        ids, inv = np.unique(self.faces[mask], return_inverse=True)
        return replace(
            self,
            xyz=self.xyz[ids],
            faces=inv.reshape(-1, 3),
            uv=None if self.uv is None else self.uv[ids],
            normals=None if self.normals is None else self.normals[ids],
        )


def unit(a):
    d = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, d, out=np.zeros_like(a, dtype=float), where=d > 1e-12)


def normals(xyz, faces):
    a, b, c = xyz[faces.T]
    face = np.cross(b - a, c - a)
    result = np.zeros_like(xyz, dtype=float)
    for ids in faces.T:
        np.add.at(result, ids, face)
    result = unit(result)
    result[~result.any(axis=1), 2] = 1
    return result


def jpeg(image, size=None):
    if size and max(image.size) > size:
        image = image.copy()
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
    stream = BytesIO()
    image.convert("RGB").save(stream, "JPEG", quality=94, subsampling=0)
    return stream.getvalue()


def glb(parts):
    """One Z-up mesh, no URIs, interleaving or implicit Blender transforms."""
    q = math.sqrt(0.5)
    primitives = []
    doc = dict(
        asset=dict(version="2.0"),
        scene=0,
        scenes=[dict(nodes=[0], extras=dict(roadworld=dict(schema="roadworld.district-geometry.v1")))],
        nodes=[dict(mesh=0, rotation=[-q, 0, 0, q], name="Road frame")],
        meshes=[dict(primitives=primitives)],
        bufferViews=[],
        accessors=[],
        materials=[],
    )
    blob = bytearray()

    def view(data):
        views = doc["bufferViews"]
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)
        blob.extend(bytes(-len(blob) % 4))
        return len(views) - 1

    def accessor(values, index=False, position=False):
        v = np.asarray(values, "<u4" if index else "<f4")
        if not np.isfinite(v).all():
            raise ValueError("nonfinite GLB attribute")
        item = dict(
            bufferView=view(v.tobytes()),
            count=len(v),
            componentType=5125 if index else 5126,
            type="SCALAR" if index else f"VEC{v.shape[1]}",
        )
        if position:
            item.update(min=v.min(0).tolist(), max=v.max(0).tolist())
        doc["accessors"].append(item)
        return len(doc["accessors"]) - 1

    for mesh in parts:
        xyz, f = mesh.xyz, mesh.faces
        if f.min() < 0 or f.max() >= len(xyz) or f.ndim != 2 or f.shape[1] != 3:
            raise ValueError("invalid triangle indices")
        n = mesh.normals if mesh.normals is not None else normals(xyz, f)
        attrs = dict(POSITION=accessor(xyz, position=True), NORMAL=accessor(n))
        pbr = dict(
            baseColorFactor=[*mesh.color, 1.0], roughnessFactor=mesh.roughness, metallicFactor=mesh.metallic
        )
        if mesh.photo:
            attrs["TEXCOORD_0"] = accessor(mesh.uv)
            images = doc.setdefault("images", [])
            pbr["baseColorTexture"] = dict(index=len(images))
            doc.setdefault("textures", []).append(dict(source=len(images)))
            images.append(
                dict(
                    bufferView=view(mesh.photo),
                    mimeType="image/png" if mesh.photo.startswith(b"\x89PNG") else "image/jpeg",
                )
            )
        primitives.append(
            dict(attributes=attrs, indices=accessor(f.ravel(), True), material=len(doc["materials"]))
        )
        doc["materials"].append(dict(name=mesh.label, pbrMetallicRoughness=pbr, doubleSided=True))
    doc["buffers"] = [dict(byteLength=len(blob))]
    data = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    data += b" " * (-len(data) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(data) + len(blob), len(data), b"JSON")
        + data
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )


def _face_groups(lines):
    """Bulk path for million-triangle v/vt tiles. Keep negative indices relative."""
    from itertools import groupby

    mat, nv, nt = "", 0, 0
    for code, block in groupby(lines, lambda line: line.split(None, 1)[0] if line.strip() else b""):
        if code in (b"v", b"vt"):
            count = sum(1 for _ in block)
            nv += count if code == b"v" else 0
            nt += count if code == b"vt" else 0
        elif code == b"usemtl":
            mat = next(block).split(None, 1)[1].decode().strip()
        elif code == b"f":
            rows = [line.split(b"#")[0][1:].strip() for line in block]
            if all(r.count(b"/") == 3 and r.count(b" ") == 2 and b"\t" not in r for r in rows):
                arr = np.fromstring(b" ".join(rows).replace(b"/", b" "), dtype=np.int64, sep=" ")
                arr = arr.reshape(len(rows), 3, 2)
            else:
                triangles = []
                for row in rows:
                    face = []
                    for token in row.split():
                        fields = token.split(b"/")
                        face.append((int(fields[0]), int(fields[1]) if len(fields) > 1 and fields[1] else 0))
                    triangles.extend((face[0], b, c) for b, c in zip(face[1:], face[2:]))
                arr = np.asarray(triangles, dtype=np.int64)
            yield mat, np.where(arr < 0, arr + [nv, nt], arr - 1)


def _obj(name, read, ctx, transform):
    def sibling(base, ref):
        return posixpath.normpath(posixpath.join(posixpath.dirname(base), ref.replace("\\", "/")))

    lines = read(name).splitlines()
    vertices, texcoords, mats = [], [], {}
    for line in lines:
        if line.startswith(b"v "):
            vertices.append(line[2:])
        elif line.startswith(b"vt "):
            texcoords.append(line[3:])
        elif line.startswith(b"mtllib "):
            lib = sibling(name, line[7:].decode().strip())
            for row in read(lib).decode("utf-8-sig").splitlines():
                tokens = row.strip().split(None, 1)
                if len(tokens) != 2:
                    continue
                key, value = tokens
                if key == "newmtl":
                    props = mats.setdefault(value, {})
                elif key == "map_Kd":
                    props["photo"] = sibling(lib, value)
                elif key == "Kd":
                    props["color"] = tuple(map(float, value.split()[:3]))

    def numbers(rows, n):
        if not rows:
            return np.empty((0, n))
        return np.fromstring(b" ".join(rows), sep=" ").reshape(len(rows), -1)[:, :n]

    xyz = numbers(vertices, 3)
    uv = numbers(texcoords, 2)
    uv[:, 1] = 1 - uv[:, 1]
    if transform is not None:
        matrix = np.asarray(transform, float)
        xyz = xyz @ matrix[:3, :3].T + matrix[:3, 3]
    xyz = ctx.local(xyz, "projected" if transform is not None else ctx.inputs.get("obj_frame", "auto"))
    for mat, pairs in _face_groups(lines):
        if not pairs.size:
            continue
        props = mats.get(mat, {})
        photo = read(props["photo"]) if "photo" in props else None
        if pairs[:, :, 0].min() < 0 or (photo and pairs[:, :, 1].min() < 0):
            raise ValueError(f"bad OBJ vertex/texture reference in {name}")
        stride = len(uv) + 1
        unique, inv = np.unique(pairs[:, :, 0] * stride + pairs[:, :, 1] + 1, return_inverse=True)
        if pairs[:, :, 1].max() >= len(uv):
            raise ValueError("out of range OBJ UV")
        yield Mesh(
            xyz[unique // stride],
            inv.reshape(-1, 3),
            "Capture",
            props.get("color", (1.0, 1.0, 1.0)),
            uv[unique % stride - 1] if photo else None,
            photo,
        )


def obj_meshes(path, ctx):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = sorted(k for k in z.namelist() if k.lower().endswith(".obj"))
            if not names:
                raise ValueError(f"no OBJ in {path}")
            for name in names:
                config = posixpath.join(posixpath.dirname(name), "config.json")
                matrix = json.loads(z.read(config)).get("model_transform") if config in z.namelist() else None
                yield from _obj(name, z.read, ctx, matrix)
    else:
        config = path.with_name("config.json")
        matrix = ctx.json(config).get("model_transform") if config.exists() else None

        def read(name):
            dest = (path.parent / name).resolve()
            if not dest.is_relative_to(path.parent.resolve()):
                raise ValueError("OBJ reference outside source folder")
            return ctx.file(dest).read_bytes()

        yield from _obj(path.name, read, ctx, matrix)


def pages(mesh):
    """Crop large atlases around whole triangles. Duplicate border texels, never split UV seams."""
    if not mesh.photo:
        yield mesh
        return
    image = Image.open(BytesIO(mesh.photo))
    if max(image.size) <= 4096:
        yield mesh
        return
    pixels = mesh.uv * np.array(image.size)
    if (mesh.uv < 0).any() or (mesh.uv > 1).any():
        yield replace(mesh, photo=jpeg(image, 4096))
        return
    centres = pixels[mesh.faces].mean(1)
    keys = (centres // 3800).astype(int)
    for k in np.unique(keys, axis=0):
        sub = mesh.subset((keys == k).all(1))
        px = sub.uv * image.size
        lo = np.maximum(0, np.floor(px.min(0)).astype(int) - 2)
        hi = np.minimum(image.size, np.ceil(px.max(0)).astype(int) + 2)
        yield replace(sub, photo=jpeg(image.crop((*lo, *hi)), 4096), uv=(px - lo) / (hi - lo))


def chunks(mesh, width, limit=320000):
    """Group by XY centroid, bounding the largest uncompressed asset independently of density."""
    if len(mesh.faces) <= limit and np.ptp(mesh.xyz[:, :2], axis=0).max() <= width:
        yield mesh
        return
    mid = mesh.xyz[mesh.faces].mean(1)[:, :2]
    xy = np.floor(mid / width).astype(np.int64)
    key = xy[:, 0] * 1000000 + xy[:, 1]
    order = key.argsort(kind="stable")
    for ids in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        for i in range(0, len(ids), limit):
            yield mesh.subset(ids[i : i + limit])


def _tier(mesh, level):
    # Collapse short edges on the same world grid across tile boundaries.
    # Retain original UVs on surviving vertices (including disjoint atlas charts).
    size = {10: 1.0, 11: 0.35, 12: 0.0, 13: 0.0, 14: 0.0}[level]
    if size and len(mesh.faces) > 128:
        xyz = np.rint(mesh.xyz / size) * size
        a, b, c = xyz[mesh.faces.T]
        keep = np.any(np.cross(b - a, c - a), axis=1)
        if keep.any():
            mesh = replace(mesh, xyz=xyz, normals=None).subset(keep)
    if mesh.photo and level < 14:
        with Image.open(BytesIO(mesh.photo)) as image:
            limit = {10: 384, 11: 768, 12: 2048, 13: 3072}[level]
            if max(image.size) > limit:
                mesh = replace(mesh, photo=jpeg(image, limit))
    return mesh


def add_survey(survey, mesh, writer, width):
    def visit(chunk, level):
        key = f"s{len(survey['nodes'])}"
        box = [chunk.xyz[:, :2].min(0).tolist(), chunk.xyz[:, :2].max(0).tolist()]
        rows, children = [], []
        survey["nodes"][key] = dict(box=box, levels=rows, children=children)
        tiers = [level]
        if level == 12 and chunk.photo:
            with Image.open(BytesIO(chunk.photo)) as image:
                if max(image.size) > 3072:
                    tiers.append(13)
                if max(image.size) > 2048:
                    tiers.append(14)
        for tier in tiers:
            part = _tier(chunk, tier)
            row = writer.model(f"survey/{key}_{tier}.glb", [part])
            rows.append(dict(row, level=tier))
        if level < 12:
            # Atlas pages are indivisible. For untextured districts split
            # by centroid, assigning each triangle to exactly one child.
            if not chunk.photo and len(chunk.faces) > 128:
                centre = chunk.xyz[chunk.faces].mean(1)[:, :2]
                quadrant = (centre >= np.mean(box, axis=0)) @ [1, 2]
                for group in np.unique(quadrant):
                    children.append(visit(chunk.subset(quadrant == group), level + 1))
            else:
                children.append(visit(chunk, level + 1))
        return key

    for page in pages(mesh):
        for chunk in chunks(page, width):
            survey["roots"].append(visit(chunk, 10))
