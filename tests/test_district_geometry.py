"""District runtime contract. No massive city dataset, Blender or GPU required."""
import json
import struct

import numpy as np
import pytest

from roadworld.district.geometry import distance, primitives, verified
from roadworld.district.lod import select
from tools.corridor.mesh import Mesh


def one_triangle():
    mesh = Mesh()
    mat = mesh.material("Stone")
    points = np.array([[42, 10, 2], [48, 11, 4], [44, 16, 2]], float)
    mesh.primitive(points, [[2, 1, 0]], mat, color=np.full((3,4), 255, np.uint8))
    return mesh


def test_district_parser_does_not_apply_glb_root_twice(tmp_path):
    row = one_triangle().write(tmp_path, "cells/road.glb", "street")
    part, = primitives(verified(tmp_path,row))
    assert part.label == "Stone" and part.photo is None
    assert part.xyz[1].tolist() == [48.,11.,4.]
    assert part.indices.tolist() == [[2,1,0]]
    assert part.colors[0].tolist() == [255]*4
    assert distance(row["bounds"], [45.,13.]) == 0.
    assert distance(row["bounds"], [51.,20.]) == 5.
    with pytest.raises(ValueError):
        verified(tmp_path,dict(row, key="../"+row["key"]))
    with pytest.raises(ValueError):
        verified(tmp_path,dict(row,sha256="f"*64))
    original = verified(tmp_path,row)
    for bad in (original[:-1],original+b"\x00",original.replace(b"glTF",b"gltf"),
                original.replace(b'roadworld.district-geometry.v1',b'roadworld.district-geometry.v0'),
                original.replace(b'"mesh":0',b'"mesh":1')):
        assert original != bad
        with pytest.raises(ValueError):
            primitives(bad)


def test_district_parser_checks_index_bounds():
    raw = bytearray(one_triangle().encode("street"))
    n = struct.unpack_from("<I",raw,12)[0]
    doc = json.loads(raw[20:20+n])
    part = doc["meshes"][0]["primitives"][0]
    accessor = doc["accessors"][part["indices"]]
    offset = doc["bufferViews"][accessor["bufferView"]]["byteOffset"]
    struct.pack_into("<H",raw,28+n+offset,3)
    with pytest.raises(ValueError,match="index"):
        primitives(raw)


def test_district_frontier_covers_all_siblings_without_parent():
    def entry(start,stop,tiers,children=()):
        return dict(box=[[start,0],[stop,1]],children=children,
                    levels=[dict(level=k,key=f"{start}-{k}") for k in tiers])
    data = dict(roots=["top"],nodes={
        "top":entry(0,80,[10],["a","b"]),
        "a":entry(0,40,[11],["aa","ab"]),
        "b":entry(40,80,[11]),
        "aa":entry(0,20,[12,13,14]),
        "ab":entry(20,40,[12,13]),
    })
    def keys(eyes):
        return [p["key"] for p in select(data,eyes,(300.,200.,100.,35.,7.))]
    assert keys([[-301,0]]) == []
    assert keys([[-201,0]]) == ["0-10"]
    assert keys([[-103,0]]) == ["0-11","40-11"]
    assert keys([[-10,0]]) == ["0-13","20-13","40-11"]
    assert keys([[0,0],[75,0]]) == ["0-14","20-13","40-11"]


def _rig_positions(asset):
    """Read Blender's uncompressed local vertices, independently of Three.js."""
    data = asset.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + size])
    points = {}
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        parts = []
        for p in doc["meshes"][node["mesh"]]["primitives"]:
            a = doc["accessors"][p["attributes"]["POSITION"]]
            v = doc["bufferViews"][a["bufferView"]]
            assert a["componentType"] == 5126 and a["type"] == "VEC3"
            offset = 28 + size + v.get("byteOffset", 0) + a.get("byteOffset", 0)
            parts.append(np.ndarray((a["count"], 3), dtype="<f4", buffer=data, offset=offset,
                                    strides=(v.get("byteStride", 12), 4)))
        points[node["name"]] = np.concatenate(parts)
    return doc, points


def rig_errors(asset):
    """A double body offset or eccentric axis can pass an axle-count check."""
    from scipy.spatial import cKDTree
    from roadworld.composite import _surfaces, driving_vehicles
    from roadworld.composite_mesh import wheel_geometry
    from roadworld.scenarios import FRONT_HALF_EXTENTS

    doc, points = _rig_positions(asset)
    poses = driving_vehicles(np.eye(4), np.eye(4), FRONT_HALF_EXTENTS, include_ego=True)
    errors = {}
    for role, instance in zip(("actor", "ego"), poses):
        root = next(v for v in doc["nodes"] if v["name"] == role)
        assert not {"translation", "rotation", "scale", "matrix"}.intersection(root)
        group = [doc["nodes"][i] for i in root["children"]]
        shell, *wheels = group
        assert len(wheels) == 4 and "translation" not in shell
        radius = root["extras"]["radius_m"]
        half = instance.wheel_half_width or min(.14, instance.half_extents[1] * .18)
        count = len(wheel_geometry(radius, half)[0])
        parts, _, _ = _surfaces(instance)
        # Use triangles that survive the Blender export's area test.
        def gap(mesh, src):
            area = np.cross(src[:, 1] - src[:, 0], src[:, 2] - src[:, 0])
            expected = src[np.linalg.norm(area, axis=1) > 1.e-10].reshape(-1, 3)
            return float(max(cKDTree(expected).query(mesh)[0].max(),
                             cKDTree(mesh).query(expected)[0].max()))

        errors[role] = dict(body=gap(points[shell["name"]], parts[:-4 * count]), wheels=[], pivots=[])
        for i, (node, src) in enumerate(zip(wheels, np.split(parts[-4 * count:], 4))):
            assert node["extras"]["axle"] == i // 2
            assert not {"rotation", "scale", "matrix"}.intersection(node)
            wheel = points[node["name"]]
            hub = np.array(node["translation"])
            assert (hub[1] > 0) == (i % 2 == 0)
            errors[role]["wheels"].append(gap(wheel + hub, src))
            errors[role]["pivots"].append(float(np.linalg.norm((wheel.max(0) + wheel.min(0)) / 2)))
    return errors


def test_replay_kit_matches_simulator_body_and_local_tire_pivots():
    from pathlib import Path

    result = rig_errors(Path(__file__).resolve().parents[1] / "web/preview/roadplay.glb")
    for vehicle in result.values():
        assert max(vehicle["body"], *vehicle["wheels"], *vehicle["pivots"]) < 2.e-6


def test_replay_kit_rejects_eccentric_wheel_with_unchanged_axle_count():
    from pathlib import Path
    from tools.corridor.rig_audit import inspect

    data = bytearray((Path(__file__).resolve().parents[1] / "web/preview/roadplay.glb").read_bytes())
    assert inspect(data)["roles"]["ego"]["radius_m"] == .343
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20+length])
    tire = next(node for node in doc["nodes"] if node["name"] == "ego_wheel")
    for part in doc["meshes"][tire["mesh"]]["primitives"]:
        a = doc["accessors"][part["attributes"]["POSITION"]]
        view = doc["bufferViews"][a["bufferView"]]
        points = np.ndarray((a["count"], 3), "<f4", buffer=data,
                            offset=28 + length + view.get("byteOffset", 0) + a.get("byteOffset", 0))
        points[:, 2] += .24
    with pytest.raises(ValueError, match="rotation centre"):
        inspect(data)
