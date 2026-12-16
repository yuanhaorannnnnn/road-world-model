"""Read the small, self-contained glTF subset emitted by tools.corridor.

Do not interpret links, Draco streams, or external files. No loader-specific
basis adjustment: positions are already road coordinates, in metres, Z up.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from math import sqrt
from pathlib import Path
import re
import struct

import numpy as np


@dataclass(frozen=True)
class Primitive:
    label: str
    material: dict
    xyz: np.ndarray
    indices: np.ndarray
    normal: np.ndarray | None
    colors: np.ndarray | None
    uv: np.ndarray | None
    photo: memoryview | None
    texture_type: str | None
    tags: dict


def checked_path(root, row):
    """All catalogue references are local, POSIX and relative to the world."""
    key = row["key"]
    if (not isinstance(key,str) or len(key)>256
            or not all(re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*",part)
                       for part in key.split("/"))):
        raise ValueError("Invalid district asset name")
    # Recheck on every read, including after a catalogue has been cached.
    # Neither the city directory nor nested components may be redirected,
    # even to a different file in the same world.
    folder = Path(root)
    if folder.is_symlink():
        raise ValueError("Unexpected link at district root")
    dest = folder.resolve(strict=True) / key
    try:
        resolved = dest.resolve(strict=True)
    except RuntimeError as exc:
        raise ValueError("Invalid district asset link") from exc
    if resolved != dest or not dest.is_file():
        raise ValueError("Asset outside district root or redirected")
    return dest


def verified(root, row):
    path = checked_path(root, row)
    if path.stat().st_size != row["bytes"]:
        raise ValueError(f"Changed size for {row['key']}")
    with path.open("rb") as stream:
        raw = stream.read(row["bytes"]+1)
    if len(raw) != row["bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed contents for {row['key']}")
    return raw


def _glb(raw):
    if len(raw)<28:
        raise ValueError("Incomplete GLB")
    magic,version,total,n,tag = struct.unpack_from("<4sIII4s",raw)
    if ((magic,version,total,tag)!=(b"glTF",2,len(raw),b"JSON")
            or n%4 or n>min(len(raw)-28,8*1024**2)):
        raise ValueError("Invalid GLB header")
    count,tag = struct.unpack_from("<I4s",raw,20+n)
    if tag!=b"BIN\0" or count!=len(raw)-28-n:
        raise ValueError("Expected one binary chunk")
    doc = json.loads(bytes(raw[20:20+n]))
    q = sqrt(.5)
    if (doc["asset"]["version"]!="2.0" or doc["buffers"]!=[{"byteLength":count}]
            or doc["scene"]!=0 or len(doc["scenes"])!=1
            or doc["scenes"][0]["nodes"]!=[0]
            or doc["scenes"][0]["extras"]["roadworld"]["schema"]!="roadworld.district-geometry.v1"
            or doc["nodes"]!=[dict(mesh=0,rotation=[-q,0,0,q],name="Road frame")]
            or len(doc["meshes"])!=1):
        raise ValueError("Unsupported coordinate frame or schema")
    return doc, memoryview(raw)[28+n:]


def _item(items,key):
    if type(key) is not int or not 0<=key<len(items):
        raise ValueError("Reference outside glTF table")
    return items[key]


def _read(raw):
    doc, blob = _glb(raw)

    def view(index):
        item = _item(doc["bufferViews"],index)
        a = item.get("byteOffset",0)
        n = item["byteLength"]
        if (item["buffer"]!=0 or "byteStride" in item or type(a) is not int or type(n) is not int
                or a%4 or a<0 or n<=0 or a+n>len(blob)):
            raise ValueError("Bad glTF range")
        return blob[a:a+n]

    def accessor(index, cols, accepted, count=None):
        a = _item(doc["accessors"],index)
        t = a["componentType"]
        if (t not in accepted or a.get("byteOffset",0)!=0 or "sparse" in a
                or a.get("normalized",False)!=(t==5121)
                or a["type"]!=("SCALAR" if cols==1 else f"VEC{cols}")):
            raise ValueError("Unsupported attribute encoding")
        dtype = {5126:"<f4",5121:"u1",5123:"<u2",5125:"<u4"}[t]
        arr = np.frombuffer(view(a["bufferView"]),dtype=dtype).reshape(-1,cols)
        if (len(arr)!=a["count"] or (count is not None and len(arr)!=count)
                or (t==5126 and not np.isfinite(arr).all())):
            raise ValueError("Bad vertex attribute")
        return arr

    entries = doc["meshes"][0]["primitives"]
    if not entries:
        raise ValueError("Empty district GLB")
    for part in entries:
        if part.get("mode",4)!=4:
            raise ValueError("Expected triangles")
        a = part["attributes"]
        mat = _item(doc["materials"],part["material"])
        xyz = accessor(a["POSITION"],3,(5126,))
        tri = accessor(part["indices"],1,(5123,5125)).reshape(-1,3)
        if tri.max()>=len(xyz):
            raise ValueError("Invalid triangle index")
        normal = accessor(a["NORMAL"],3,(5126,),len(xyz)) if "NORMAL" in a else None
        rgba = accessor(a["COLOR_0"],4,(5121,),len(xyz)) if "COLOR_0" in a else None
        uv = accessor(a["TEXCOORD_0"],2,(5126,),len(xyz)) if "TEXCOORD_0" in a else None
        pbr = mat["pbrMetallicRoughness"]
        photo = mime = None
        if "baseColorTexture" in pbr:
            src = _item(doc["textures"],pbr["baseColorTexture"]["index"])["source"]
            image = _item(doc["images"],src)
            mime = image["mimeType"]
            if mime not in ("image/jpeg","image/png") or "uri" in image or uv is None:
                raise ValueError("Expected inlined UV texture")
            photo = view(image["bufferView"])
        yield Primitive(mat["name"],mat,xyz,tri,normal,rgba,uv,photo,mime,part.get("extras",{}))


def primitives(raw):
    try:
        return tuple(_read(raw))
    except (KeyError,TypeError,IndexError,struct.error) as exc:
        raise ValueError("Invalid district GLB") from exc


def distance(bounds, xy):
    lo,hi = bounds
    return (max(lo[0]-xy[0],0.,xy[0]-hi[0])**2 + max(lo[1]-xy[1],0.,xy[1]-hi[1])**2)**.5
