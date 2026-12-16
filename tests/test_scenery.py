"""The designer can change visual context without changing the sensor contract."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import struct

import numpy as np
import pytest

from roadworld.engines import open_engines
from roadworld.point_import import construct, specification
from roadworld.protocol import RequestError
from roadworld.road_design import DEFAULTS, make_road
from roadworld.scenery.geometry import Alignment
from roadworld.scenery.package import DATA, read_mesh, validate
from roadworld.worlds import read_package


def check_scene_asset(world):
    scene = world.describe()["scenery"]
    assert scene["design"] == DEFAULTS
    assert scene["spawn_m"] == 10 and scene["radius_m"] == 7 and scene["follow_route"]
    raw = world.landscape()
    assert sha256(raw).hexdigest() == scene["glb_sha256"]
    assert struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw))
    size, kind = struct.unpack_from("<I4s", raw, 12)
    assert kind == b"JSON" and not size % 4
    doc = json.loads(raw[20 : 20 + size])
    blob_size, blob_kind = struct.unpack_from("<I4s", raw, 20 + size)
    assert blob_kind == b"BIN\0" and blob_size == len(raw) - 28 - size
    assert doc["buffers"] == [dict(byteLength=blob_size)]
    assert all("uri" not in image for image in doc["images"])
    for block in doc["bufferViews"]:
        assert block["buffer"] == 0 and block["byteOffset"] % 4 == 0
        assert block["byteOffset"] + block["byteLength"] <= blob_size
    meta = doc["scenes"][doc["scene"]]["extras"]["roadworld"]
    for key in ("schema", "name", "style", "seed", "mesh_sha256", "triangles"):
        assert meta[key] == scene[key]
    assert meta["collision"] is meta["scan"] is False and meta["units"] == "m"
    counts = 0
    for group in doc["meshes"][0]["primitives"]:
        assert group["mode"] == 4
        index = doc["accessors"][group["indices"]]
        assert not index["count"] % 3
        position = doc["accessors"][group["attributes"]["POSITION"]]
        block = doc["bufferViews"][index["bufferView"]]
        dtype = {5123: "<u2", 5125: "<u4"}[index["componentType"]]
        ids = np.frombuffer(raw, dtype, count=index["count"], offset=28 + size + block["byteOffset"])
        assert ids.max() < position["count"]
        counts += len(ids) // 3
    assert counts == scene["triangles"]


@pytest.mark.parametrize(
    "options",
    [
        {"style": "../alpine"},
        {"style": "sound", "path": "arbitrary"},
        {"style": []},
        None,
        {"style": "alpine", "seed": -1},
        {"style": "harbor", "seed": True},
        {"style": "harbor", "seed": "42"},
        {"style": "harbor", "seed": 1000000},
    ],
)
def test_only_declared_local_modules(options):
    with pytest.raises(RequestError):
        specification(dict(id="site", design={}, scenery=options))
    with pytest.raises(RequestError):
        specification(dict(id="import", input_sha256="0" * 64, synthetic=False, scenery={"style": "sound"}))


@pytest.mark.parametrize("turn,grade", [(0.0, 0.0), (90.0, 5.0), (-90.0, -5.0), (55.0, 0.5)])
def test_render_alignment_matches_input_road(turn, grade):
    design = dict(DEFAULTS, turn_deg=turn, grade_pct=grade)
    road = Alignment(design)
    sample = make_road(design)
    route = sample["route"]
    station = np.linspace(0, road.length, len(route))
    np.testing.assert_array_equal(road.point(station).astype("f4"), route)
    # Sub-metre ground support and finite display-only extensions are separate.
    s, d = road.nearest(*route[:, :2].T)
    np.testing.assert_allclose(s, station, atol=2.0e-5)
    assert d.max() < 2.0e-5


def test_scene_is_color_only_and_bound_to_the_version(tmp_path):
    plain = tmp_path / "original"
    styled = tmp_path / "synthetic"
    scene = dict(style="sound", seed=381)
    for path, overrides in ((plain, {}), (styled, dict(scenery=scene))):
        construct(path, specification(dict(id="bend", design={}, **overrides)))
    base = read_package(plain, None)
    version = read_package(styled, None)
    assert base.version != version.version
    m = version.manifest
    for key, value in base.manifest["derived_sha256"].items():
        assert value == m["derived_sha256"][key]
    assert m["source"] == base.manifest["source"]
    check_scene_asset(version)
    with pytest.raises(RequestError):
        base.landscape()
    assert version.cover().startswith(b"\xff\xd8")
    assert validate(m) == DEFAULTS
    altered = deepcopy(m)
    altered["source"]["synthetic"] = False
    with pytest.raises(ValueError):
        validate(altered)
    with pytest.raises(ValueError):
        read_mesh(BytesIO(b"not a model"), m)
    a, _ = open_engines(plain, None, None, 320, 10)
    b, status = open_engines(styled, None, None, 320, 10)
    assert a and b and status["camera"]["provider"] == "scenery"
    eye = a.inspect_camera()
    for dx in (0.0, 0.86):
        pose = eye.copy()
        pose[:3, 3] += eye[:3, 0] * dx
        raw, k, _ = a.inspect_camera(pose)
        image, matrix, _ = b.inspect_camera(pose)
        assert not np.array_equal(raw.rgb, image.rgb)
        np.testing.assert_array_equal(k, matrix)
        np.testing.assert_array_equal(raw.depth_z_m, image.depth_z_m)
        np.testing.assert_array_equal(raw.alpha, image.alpha)
    glb = styled / "scenery.glb"
    original = glb.read_bytes()
    glb.write_bytes(original[:-1])
    with pytest.raises(RequestError, match="changed"):
        version.landscape()
    glb.write_bytes(original)
    (styled / DATA).write_bytes(b"broken")
    engine, status = open_engines(styled, None, None, 320, 10)
    assert not engine and "SHA-256" in status["error"]
