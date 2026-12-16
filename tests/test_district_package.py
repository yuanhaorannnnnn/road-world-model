"""Exercise the public on-disk and local HTTP contracts with a tiny world."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from roadworld.district.package import Catalogue, SCHEMA, handle
from roadworld.protocol import RequestError
from roadworld.traversal import CHECKPOINTS, TIMING
from tools.corridor.mesh import Mesh
from tools.verify_district import inventory


def tiny_world(root):
    city = root / "city"
    city.mkdir()
    rows = []

    def asset(key, contents, **meta):
        path = city / key
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(contents)
        row = dict(key=key, bytes=len(contents), sha256=sha256(contents).hexdigest(), **meta)
        rows.append(row)
        return row

    model = Mesh()
    model.primitive([[0, 0, 0], [1, 0, 0], [0, 1, .1]], [[0, 1, 2]], model.material("Stone"))

    def block(key):
        row = model.write(city, key + ".glb", "street")
        rows.append(row)
        return row

    def trace(name, fields):
        labels = fields.split()
        data = np.zeros((2, len(labels)), dtype="<f4")
        for q in ("qw", "oqw"):
            if q in labels:
                data[:, labels.index(q)] = 1.
        data[1, labels.index("station")] = 1.
        data[1, 0] = 1. if name == "guide" else .05
        return asset("tracks/" + name + ".bin", data.tobytes(), columns=labels, rows=2)

    ego = "seconds station x y z qx qy qz qw speed steer throttle brake"
    pair = ego + " ox oy oz oqx oqy oqz oqw gap offset"
    tracks = dict(guide=trace("guide", "survey station x y z yaw"), traverse=trace("traverse", ego),
                  approach=trace("approach", pair), early_brake=trace("early_brake", pair))
    cover = asset("plates/poster.jpg", b"cover", name="First", station=.5, size=[48, 27],
                  pose=dict(eye=[0, 0, 2], target=[0, 1, 0], lens=27))
    table = asset("tracks/boundaries.bin", bytes(64), schema=CHECKPOINTS, rows=2, stride=32)
    trial = dict(start_m=0., target_m=1., requested_cruise_mps=4., timing_ms=TIMING.copy(),
                 physics_samples=6, decisions=2, simulation_s=.05)
    stage = block("ground/south")
    leaves = [block(f"trees/row{i}") for i in range(3)]
    aerial = dict(block("blocks/outer"), level=10)
    survey = dict(schema="roadworld.survey-pyramid.v1", roots=["outer"], nodes={
        "outer": dict(box=[[0, 0], [1, 1]], levels=[aerial], children=[])})
    meta = dict(schema=SCHEMA, label="test district", entry_m=.5, survey_length_m=1.,
                chapters=["bridge"], asset_count=len(rows), asset_bytes=sum(r["bytes"] for r in rows))
    bindings = {key: sha256(key.encode()).hexdigest() for key in ("road", "cells", "surface", "lidar")}
    manifest = dict(id="micro", district=meta, calibration="road", default_path="route",
                    source={"synthetic": False}, contact={"mesh": "cells", "coverage": "surface"},
                    rgb={"renderer":"district"}, lidar={"surface":"lidar"},
                    derived_sha256={**bindings, "poster.jpg":cover["sha256"]})
    doc = dict(schema=SCHEMA, id="micro", meta=meta, bindings=bindings, plates={"cover":cover},
               tracks=tracks, survey=survey, layers=dict(ground=[stage]), trees=dict(row=leaves),
               instances=[dict(id="T0", family="row", base_m=[1, 2, 3], scale_m=[4, 5, 7], angle_rad=.125)],
               light=dict(altitude_deg=33., azimuth_from_east_deg=211.), origin=[0, 0, 0],
               experiment=dict(traverse=trial, boundaries=table), textures={},
               chapters=[dict(name="bridge", from_m=0., focus_m=.5, to_m=1.)])
    return manifest, doc


def bind(root, manifest, doc):
    raw = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    (root/"district.json").write_bytes(raw)
    manifest["derived_sha256"]["district.json"] = sha256(raw).hexdigest()
    return Catalogue(root, manifest)


def test_complete_offline_proof_and_http(tmp_path):
    m, doc = tiny_world(tmp_path)
    c = bind(tmp_path, m, doc)
    c.verify_presence()
    result = inventory(c)
    assert result["glb"] == result["triangles_all_levels"] == 5
    assert result["files"] == m["district"]["asset_count"]
    assert result["tracks"] == 4
    digest = doc["plates"]["cover"]["sha256"]
    world = SimpleNamespace(manifest=m, key="micro", version="v1", district=c)
    params = {"version":["v1"], "world":["micro"]}
    handler = SimpleNamespace(_write=lambda *args, **kwargs: (args, kwargs))
    assert handle(handler, params, world)[0][1] == c.raw
    (code, data, mime, headers), kwargs = handle(handler, dict(params, asset=[digest]), world)
    assert (code, data, mime) == (200, b"cover", "image/jpeg")
    assert dict(headers)["ETag"] == '"' + digest + '"' and "immutable" in kwargs["cache"]
    for bad in ({"version":["old"]}, {"world":["unknown"]}, {"asset":[digest, digest]},
                {"asset":["absent"]}, {"file":["poster.jpg"]}):
        with pytest.raises(RequestError):
            handle(handler, dict(params, **bad), world)


@pytest.mark.parametrize("where,key,value", [
    (("tracks", "traverse"), "rows", 1),
    (("tracks", "guide"), "columns", ["survey", "station", "x", "y", "z", "x"]),
    (("experiment", "traverse"), "simulation_s", .0500002),
    (("experiment", "traverse"), "physics_samples", True),
    (("experiment", "traverse"), "timing_ms", {**TIMING, "physics": 10.0}),
    (("experiment", "boundaries"), "stride", 16),
    (("experiment", "traverse"), "target_m", 0.),
    (("experiment", "traverse"), "start_m", "0.0"),
    (("chapters", 0), "from_m", .1),
    (("chapters", 0), "focus_m", 1.5),
    (("plates", "cover", "pose"), "lens", -1),
    (("plates", "cover"), "compare", "cover"),
    (("survey", "nodes", "outer"), "children", ["outer"]),
    (("survey",), "roots", ["inner"]),
    (("layers", "ground", 0), "bytes", True),
    (("layers", "ground", 0), "key", "../sky.glb"),
    (("instances", 0), "scale_m", [1, 0, 1]),
    (("instances", 0), "family", "unknown"),
    ((), "origin", [1, 2, float("nan")]),
    ((), "light", None),
])
def test_inconsistent_catalogue_is_rejected_even_with_new_index_hash(tmp_path, where, key, value):
    m, d = tiny_world(tmp_path)
    node = d
    for step in where:
        node = node[step]
    node[key] = value
    with pytest.raises(ValueError):
        bind(tmp_path, m, d)


def test_identity_bindings_and_duplicate_fields(tmp_path):
    m, d = tiny_world(tmp_path)
    c = bind(tmp_path, m, d)
    raw = c.raw.replace(b'"id": "micro"', b'"id":"other","id": "micro"')
    assert raw != c.raw
    with pytest.raises(ValueError):
        bind(tmp_path, m, raw)
    bad = deepcopy(d)
    bad["instances"].append(bad["instances"][0])
    with pytest.raises(ValueError, match="tree"):
        bind(tmp_path, m, bad)
    m["derived_sha256"]["road"] = "f"*64
    with pytest.raises(ValueError, match="different road"):
        bind(tmp_path, m, d)


@pytest.mark.parametrize("level", ["city", "city/plates", "city/plates/poster.jpg"])
def test_cached_catalogue_refuses_late_symlink_even_if_bytes_match(tmp_path, level):
    m, d = tiny_world(tmp_path)
    c = bind(tmp_path, m, d)
    p = tmp_path / level
    copy = p.with_name("renamed")
    p.rename(copy)
    p.symlink_to(copy, target_is_directory=copy.is_dir())
    with pytest.raises(ValueError):
        c.read(d["plates"]["cover"])
    with pytest.raises(ValueError):
        c.verify_presence()


def test_correct_size_does_not_establish_identity(tmp_path):
    m, d = tiny_world(tmp_path)
    c = bind(tmp_path, m, d)
    a = d["plates"]["cover"]
    assert c.fetch(a["sha256"])[0] == b"cover"
    (tmp_path/"city"/a["key"]).write_bytes(b"other")
    c.verify_presence()
    with pytest.raises(ValueError, match="contents"):
        c.fetch(a["sha256"])
    with pytest.raises(ValueError, match="unlisted"):
        c.read(dict(a, sha256=sha256(b"other").hexdigest()))


def elevation_pair(root, *, invalid=""):
    from PIL import Image
    from tools.corridor.frontage import masked_pixels, sampling_grid
    from tools.corridor.register import write_comparison

    manifest, doc = tiny_world(root)
    city = root / "city"
    source, model = root / "aerial", root / "cycles"
    source.mkdir()
    model.mkdir()
    block = dict(doc["layers"]["ground"][0], key="buildings/house.glb")
    (city / "buildings").mkdir()
    (city / block["key"]).write_bytes((city / "ground/south.glb").read_bytes())
    doc["layers"]["buildings"] = [block]
    g = sampling_grid([0, 0, 0], [1, 0, 0], [0, 0, 1], 3, 2, .1, [-1., 1.])
    measured = masked_pixels(np.full((2, 3, 3), 87, "u1"),
                             np.array([[True, False, True], [True, True, True]]))
    if invalid == "fill":
        measured[0, 1, 0] = 102
    if invalid == "alpha":
        measured[0, 1, 3] = 66
    picture = np.full((4, 6, 4), 218, "u1")
    if invalid == "size":
        picture = picture[:3]
    if invalid == "empty":
        picture[:, :, 3] = 0
    for folder, pixels in ((source, measured), (model, picture)):
        Image.fromarray(pixels).save(folder / "test.png")
    row = dict(id="test", gid="local1", egid=1, station_m=.1, address="Test", modelled=True,
               grid=g, profile="brick", width_m=.29, occupied=5, samples=6, block_key=block["key"],
               block_sha256=block["sha256"], pixel_sha256=sha256(measured.tobytes()).hexdigest(),
               visit={"eye": [0, -2, 1], "target": [0, 0, 1], "lens": 21},
               source_sha256=sha256((source / "test.png").read_bytes()).hexdigest())
    reg = dict(schema="roadworld.elevation-projection.v1", method="municipal-mesh", items=[row],
               shared_source=True, origin=doc["origin"])
    raw = json.dumps(reg).encode()
    (source / "register.json").write_bytes(raw)
    other = dict(grid=deepcopy(g), block_sha256=block["sha256"], corner_error_px=[.006] * 4,
                 sun_deg=60, sha256=sha256((model / "test.png").read_bytes()).hexdigest())
    if invalid == "stale":
        other["block_sha256"] = "f" * 64
    if invalid == "moved":
        other["grid"]["corner_m"][0] += .1
    if invalid == "framing":
        other["corner_error_px"][3] = .1
    meta = dict(engine="Blender Cycles", domain="building block", samples=12, camera="orthographic",
                scale=2, altitude_deg=35)
    receipt = dict(register_sha256=sha256(raw).hexdigest(), render=meta, models=dict(test=other))
    (model / "models.json").write_text(json.dumps(receipt))
    if invalid == "late":
        (source / "register.json").write_bytes(raw + b" ")
    doc["elevations"], assets = write_comparison(source, model, city, doc, doc["origin"])
    doc["meta"]["asset_count"] += len(assets) + 1
    doc["meta"]["asset_bytes"] += sum(a["bytes"] for a in [*assets, block])
    return manifest, doc


def test_elevation_receipts_and_mask(tmp_path):
    from tools.corridor.elevation_audit import audit

    manifest, doc = elevation_pair(tmp_path)
    c = bind(tmp_path, manifest, doc)
    book = c.doc["elevations"]
    check = audit(book, c.read)
    assert check["supported_pixels"] == 5 and check["grid_pixels"] == 6
    assert check["shared_source"] and check["max_camera_corner_error_px"] == .006
    assert inventory(c)["glb"] == 6
    # A newly signed catalogue cannot make a shifted grid match the two receipts.
    doc["elevations"]["items"][0]["grid"]["corner_m"][0] += .1
    c = bind(tmp_path, manifest, doc)
    with pytest.raises(ValueError, match="framing"):
        audit(c.doc["elevations"], c.read)


@pytest.mark.parametrize("fault", ["fill", "alpha", "empty", "size", "moved", "late", "stale", "framing"])
def test_bad_elevation_pair(tmp_path, fault):
    from tools.corridor.elevation_audit import audit

    if fault in {"moved", "late", "stale", "framing"}:
        with pytest.raises(ValueError, match="Mismatched elevation|Stale elevation"):
            elevation_pair(tmp_path, invalid=fault)
        return
    c = bind(tmp_path, *elevation_pair(tmp_path, invalid=fault))
    with pytest.raises(ValueError, match="pixels|Blank elevation|dimensions"):
        audit(c.doc["elevations"], c.read)


@pytest.mark.parametrize("keys,value", [
    (("shared_source",), False), (("origin",), [1, 0, 0]), (("render", "scale"), True),
    (("items", 0, "grid", "up"), [1, 0, 0]), (("items", 0, "grid", "depth_m"), [1, -1]),
    (("items", 0, "occupied"), 7), (("items", 0, "samples"), 5), (("items", 0, "station_m"), 2),
    (("items", 0, "corner_error_px"), [0, 0, 0]), (("items", 0, "visit", "lens"), 0),
    (("items", 0, "block_key"), "ground/south.glb"), (("items", 0, "block_sha256"), "0"*64),
    (("items", 0, "projection", "key"), "elevations/other.png"),
])
def test_elevation_catalogue_validation(tmp_path, keys, value):
    m, doc = elevation_pair(tmp_path)
    entry = doc["elevations"]
    for key in keys[:-1]:
        entry = entry[key]
    entry[keys[-1]] = value
    with pytest.raises(ValueError):
        bind(tmp_path, m, doc)
