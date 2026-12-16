"""Export or independently check a Roadworld visible-surface GLB and its observation.

Only the fixed, embedded, single-mesh profile is accepted. No URI, texture
from another file, script or extension code is read. A successful check
verifies internal consistency. It does not verify the reconstructed depth.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import pack, unpack
import sys
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.visible_surface import faces
from tools.verify_observation import read_view


def geometry(view):
    m = view.info
    w, h = m["width"], m["height"]
    if w * h > 4096 * 2160 or np.linalg.det(view.k) <= 0:
        raise ValueError("requires a positive pinhole projection up to 8,847,360 pixels")
    support = view.planes["support.u8"].ravel()
    index = faces(view.z, support.reshape(h, w), view.k)
    if not len(index):
        raise ValueError("no connected visible triangles; export the point cloud instead")
    used = np.zeros(w * h, bool)
    used[index] = True
    pixels = np.flatnonzero(used)
    lookup = np.cumsum(used, dtype="<u4") - 1
    vertices = np.empty((len(pixels), 3), "<f4")
    uv = np.empty((len(pixels), 2), "<f4")
    # Keep position precision independent of a potentially large map origin.
    # Right-handed (road Y, Z, X) puts world up along glTF +Y.
    ray = np.linalg.inv(view.k).T
    for start in range(0, len(pixels), 65536):
        part = slice(start, start + 65536)
        ids = pixels[part]
        y, x = np.divmod(ids, w)
        coords = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x))))
        optical = (coords @ ray) * view.z.ravel()[ids, None]
        vertices[part] = (optical @ view.pose[:3, :3].T)[:, [1, 2, 0]]
        uv[part] = coords[:, :2] / [w, h]
    if not np.isfinite(vertices).all():
        raise ValueError("positions out of range")
    return vertices, uv, support[pixels].astype("<f4"), lookup[index].astype("<u4")


def descriptor(view, buffers):
    points, uv, sources, indices = buffers
    info = view.info
    metadata = dict(
        schema="roadworld.visible-surface.v1",
        world=info["world"],
        version=info["version"],
        view_json_sha256=view.manifest,
        jpeg_sha256=sha256(view.jpeg).hexdigest(),
        axes="camera origin; glTF XYZ = road YZX in metres",
        world_from_camera=info["world_from_camera"],
        K=info["K"],
        width=info["width"],
        height=info["height"],
        purpose="single observed side, visual only",
    )
    views = []
    offset = 0
    for i, block in enumerate(buffers):
        views.append(
            dict(buffer=0, byteOffset=offset, byteLength=block.nbytes, target=34963 if i == 3 else 34962)
        )
        offset += block.nbytes
    views.append(dict(buffer=0, byteOffset=offset, byteLength=len(view.jpeg)))
    return dict(
        asset=dict(version="2.0", generator="Roadworld", extras=metadata),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0, name="Visible surface")],
        meshes=[
            dict(
                primitives=[
                    dict(attributes=dict(POSITION=0, TEXCOORD_0=1, _SUPPORT=2), indices=3, material=0)
                ]
            )
        ],
        extensionsUsed=["KHR_materials_unlit"],
        materials=[
            dict(
                extensions=dict(KHR_materials_unlit={}),
                pbrMetallicRoughness=dict(
                    baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1
                ),
            )
        ],
        textures=[dict(sampler=0, source=0)],
        samplers=[dict(magFilter=9728, minFilter=9728, wrapS=33071, wrapT=33071)],
        images=[dict(bufferView=4, mimeType="image/jpeg")],
        accessors=[
            dict(
                bufferView=0,
                componentType=5126,
                count=len(points),
                type="VEC3",
                min=points.min(axis=0).tolist(),
                max=points.max(axis=0).tolist(),
            ),
            dict(bufferView=1, componentType=5126, count=len(uv), type="VEC2"),
            dict(bufferView=2, componentType=5126, count=len(sources), type="SCALAR"),
            dict(bufferView=3, componentType=5125, count=indices.size, type="SCALAR"),
        ],
        bufferViews=views,
        buffers=[dict(byteLength=offset + len(view.jpeg))],
    )


def export(view_path, path):
    view = read_view(view_path)
    raw = geometry(view)
    doc = descriptor(view, raw)
    text = json.dumps(doc, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    byte_count = doc["buffers"][0]["byteLength"]
    padding = -byte_count % 4
    with path.open("xb") as f:
        f.write(pack("<4sIII4s", b"glTF", 2, 28 + len(text) + byte_count + padding, len(text), b"JSON"))
        f.write(text)
        f.write(pack("<I4s", byte_count + padding, b"BIN\0"))
        for block in raw:
            f.write(memoryview(block).cast("B"))
        f.write(view.jpeg)
        f.write(b"\0" * padding)


def _matches(expected, actual):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and expected.keys() == actual.keys()
            and all(_matches(v, actual[k]) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_matches(a, b) for a, b in zip(expected, actual))
        )
    if type(expected) is float:
        return type(actual) in (int, float) and math.isfinite(actual) and actual == expected
    return type(expected) is type(actual) and actual == expected


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate GLB metadata key")
    return obj


def verify(view_path, path):
    view = read_view(view_path)
    arrays = geometry(view)
    with path.open("rb") as f:
        header = f.read(20)
        if len(header) != 20:
            raise ValueError("incomplete GLB header")
        magic, version, size, js, chunk = unpack("<4sIII4s", header)
        if (
            (magic, version, chunk) != (b"glTF", 2, b"JSON")
            or size != path.stat().st_size
            or js % 4
            or js > 1024**2
        ):
            raise ValueError("invalid GLB header")
        doc = json.loads(f.read(js).decode("utf-8"), object_pairs_hook=_unique)
        start = js + 28
        remaining = size - start
        if remaining < 0 or remaining % 4 or f.read(8) != pack("<I4s", remaining, b"BIN\0"):
            raise ValueError("invalid GLB binary chunk")
        expected = descriptor(view, arrays)
        n = expected["buffers"][0]["byteLength"]
        if remaining != n + (-n % 4):
            raise ValueError("unexpected mesh size")
        # Use only independently calculated sizes to parse any supplied GLB.
        for i, (kind, expected_data) in enumerate(zip(("position", "UV", "source", "triangle"), arrays)):
            actual = np.frombuffer(f.read(expected_data.nbytes), dtype=expected_data.dtype).reshape(
                expected_data.shape
            )
            if i == 0:
                delta = np.abs(actual.astype(float) - expected_data)
                budget = 2 * np.spacing(np.maximum(1.0, np.abs(expected_data)))
                if not np.isfinite(actual).all() or not (delta <= budget).all():
                    raise ValueError("vertices do not match the optical depth")
                peak = float(delta.max())
                expected["accessors"][0].update(
                    min=actual.min(axis=0).tolist(), max=actual.max(axis=0).tolist()
                )
            elif not np.array_equal(expected_data, actual):
                raise ValueError(f"{kind} buffer differs from the observation")
        if f.read(len(view.jpeg)) != view.jpeg or f.read() != b"\0" * (-n % 4):
            raise ValueError("texture or padding differs from the observation")
        if not _matches(expected, doc):
            raise ValueError("camera, digest or GLB layout differs from the expected profile")
    return dict(
        world=view.info["world"],
        version=view.info["version"],
        vertices=len(arrays[0]),
        triangles=len(arrays[3]),
        finite_unmeshed=int(np.isfinite(view.z).sum()) - len(arrays[0]),
        max_vertex_delta_m=peak,
        topology_checked=True,
        texture_checked=True,
        bytes=size,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", required=True, type=Path, help="original observation ZIP")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path, help="GLB downloaded from the 3D view")
    mode.add_argument("--out", type=Path, help="write and verify a new GLB")
    args = parser.parse_args()
    try:
        if args.out:
            export(args.view, args.out)
        print(json.dumps(verify(args.view, args.model or args.out), allow_nan=False))
    except (
        KeyError,
        ValueError,
        OSError,
        TypeError,
        IndexError,
        BadZipFile,
        RuntimeError,
        OverflowError,
        AttributeError,
    ) as error:
        parser.exit(1, f"Cannot verify visible mesh: {error}\n")


if __name__ == "__main__":
    main()
