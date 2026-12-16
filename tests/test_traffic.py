"""The same participants must be visible to physics, replay and both sensors."""

from math import pi
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from roadworld.engines import open_engines
from roadworld.future_export import restore
from roadworld.future_inputs import digest
from roadworld.futures import Futures
from roadworld.protocol import RequestError
from roadworld.runtime import Session
from roadworld.runtime import view_camera, chase_camera
from roadworld.traffic import default_plan, document, placement, overlaps, sample, STYLES
from roadworld.traffic_api import recorded
from roadworld.tracks import compile_tracks, TRACKS
from roadworld.worlds import World
from tools.build_point_world import build
from tools.build_sample_world import sample as road_sample
from tools.import_traffic import converted_boxes


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    path = tmp_path_factory.mktemp("traffic") / "road"
    build(path, "road", "Road", *road_sample(), None, dict(dataset="synthetic", synthetic=True))
    engines, status = open_engines(path, None, None, 260, 60)
    assert engines, status.get("error")
    return World("road", status, engines)


def fork(w, doc):
    return Futures.start(w, w.engines, dict(scene=dict(scenario="traffic", traffic=doc)))


def test_fleet_geometry_is_metric_and_self_contained():
    raw = (Path(__file__).resolve().parents[1] / "web/preview/fleet.glb").read_bytes()
    assert struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw))
    size, kind = struct.unpack_from("<I4s", raw, 12)
    assert kind == b"JSON"
    gltf = json.loads(raw[20 : 20 + size])
    assert not any("uri" in b for b in gltf["buffers"] + gltf.get("images", []))
    roots = {a["name"]: a for a in gltf["nodes"] if "box_m" in a.get("extras", {})}
    assert set(roots) == set(STYLES)
    assert "Enamel" in {m["name"] for m in gltf["materials"]}
    for style, dims in STYLES.items():
        assert roots[style]["extras"]["box_m"] == pytest.approx(dims)
        assert len(roots[style]["children"]) == 2
        boxes = []
        for child in roots[style]["children"]:
            mesh = gltf["meshes"][gltf["nodes"][child]["mesh"]]
            boxes.extend(gltf["accessors"][p["attributes"]["POSITION"]] for p in mesh["primitives"])
        bounds = np.max([a["max"] for a in boxes], axis=0) - np.min([a["min"] for a in boxes], axis=0)
        assert np.all(abs(bounds / dims - 1) < 0.16)


def test_reactive_vs_independent(world):
    d = default_plan(world.engines, duration=3)
    rear = d["actors"][1]
    _, initial = placement(d, world.engines.height_at, 0.0)
    assert 0 < initial[1].speed_mps < rear["speed_mps"]
    trial = fork(world, d)
    action = dict(parent="base", action=dict(at_ms=1600, policy="brake"))
    brake = trial.fork(action)
    audit = brake.proof
    assert audit["first_motion_difference_ms"] == 1640
    assert audit["participants"]["3"]["first_pose_difference_ms"] > 1640
    assert audit["participants"]["1"]["first_pose_difference_ms"] is None
    assert brake.result.brief()["participants"]["3"]["min_following_gap_m"] is not None
    assert restore(world, world.engines, json.loads(json.dumps(trial.plan()))).plan() == trial.plan()
    rear.update(behavior="cruise", speed_mps=initial[1].speed_mps)
    change = fork(world, d).fork(action)
    assert change.proof["participants"]["3"]["first_pose_difference_ms"] is None


def test_initial_velocity_and_motion_are_distinct(world):
    d = default_plan(world.engines, duration=2.0)
    base = dict(parent="base", action=dict(at_ms=0, policy="manual", control=dict(brake=1)))

    def touches(doc):
        return [
            e["actor_id"]
            for e in fork(world, doc).fork(base).result.events
            if e["type"] == "chassis_collision"
        ]

    assert not touches(d)
    d["actors"][1]["initial_mps"] = 6.0
    assert 3 in touches(d)


def test_order_and_removal(world):
    d = default_plan(world.engines)
    d["actors"][1]["id"] = 11

    def observe(doc):
        session = Session(world.engines, "traffic", "chase", traffic=document(doc))
        try:
            snap = session.advance(dict(steps=4, control=dict(throttle=0.5)))
            assert len(snap["actors"]) == len(doc["actors"])
            lidar = session.observation("lidar")
            assert snap["observations"]["camera"]["pose_time_s"] < snap["time_s"]
            assert set(snap["observations"]["camera"]["world_from_actors"]) == {
                a["id"] for a in doc["actors"]
            }
            lab = Futures.from_session(
                world, session, dict(tick=session.tick, run_id=session.run_id, future_ms=250)
            )
            assert (
                restore(world, world.engines, json.loads(json.dumps(lab.plan())))
                .nodes["base"]
                .result.verification
            )
            return (
                session.observation("camera"),
                set(lidar["hit_actor_ids"]),
                digest(lidar["ranges_m"]),
                snap["actors"],
            )
        finally:
            session.close()

    first = observe(d)
    assert "1" in first[1] and "11" in first[1]
    d["actors"].reverse()
    assert observe(d) == first
    d["actors"].pop()
    second = observe(d)
    assert "1" not in second[1] and first[0] != second[0] and first[2] != second[2]
    d["actors"] = []
    assert not observe(d)[3]


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", 2),
        ("id", True),
        ("id", 0),
        ("paint", "red"),
        ("size_m", [0, 0, 0]),
        ("speed_mps", float("nan")),
        ("initial_mps", 1),
        ("behavior", "keys"),
        ("model", "other"),
        ("keys", {}),
        ("name", "\n"),
        ("source", {"track": 1}),
    ],
)
def test_document_errors(world, field, value):
    plan = default_plan(world.engines)
    plan["actors"][0][field] = value
    with pytest.raises(RequestError):
        document(plan)


def test_unsupported_and_overlapping_are_not_collision_events(world):
    d = default_plan(world.engines)
    a = d["actors"][0]
    origin = a["pose"]
    a["pose"] = d["ego"]
    with pytest.raises(RequestError, match="重叠"):
        fork(world, d)
    assert overlaps((0, 0, 0, 3, 1), (1, 1.6, pi / 2, 3, 1))
    a["pose"] = origin
    a["speed_mps"] = 45
    outcome = fork(world, d).nodes["base"].result
    assert outcome.stop == "traffic_outside_contact_domain"
    assert outcome.events[-1]["actor_id"] == 1
    assert outcome.events[-1]["query_time_s"] > outcome.end_ms / 1000
    with pytest.raises(RequestError):
        outcome.proof(outcome.end_ms + 10)


def test_heading_uses_shortest_arc_and_stops():
    keys = [dict(time_s=0, x_m=0, y_m=-1, yaw_rad=pi - 0.1), dict(time_s=1, x_m=3, y_m=3, yaw_rad=-pi + 0.1)]
    x, y, yaw, speed = sample(keys, 0.5)
    assert (x, y, speed) == (1.5, 1.0, 5.0)
    assert abs(yaw) == pytest.approx(pi)
    with pytest.raises(ValueError):
        sample(keys, 1.01)


def test_track_import_checks_identity_time_and_support(world, tmp_path):
    initial = default_plan(world.engines)
    one = initial["actors"][0]
    rows = [
        dict(
            frame=i, time_s=1.23 + 0.1 * i, pose=one["pose"], track="a", centre_z_m=2.0, size_m=one["size_m"]
        )
        for i in range(4)
    ]
    rows += [dict(r, track="broken") for r in rows if r["frame"] != 2]
    data = dict(schema=TRACKS, world=world.key, version=world.version, samples=rows)

    def compile_case():
        return compile_tracks(
            data, world.key, world.version, world.engines.height_at, initial["ego"], duration_s=0.3
        )

    pack, review = compile_case()
    assert review["decisions"] == dict(selected=1, missing_frame=1)
    assert len(pack["traffic"]["actors"][0]["keys"]) == 4
    folder = tmp_path / world.version
    folder.mkdir()
    (folder / "scene.json").write_text(json.dumps(pack))
    (folder / "review.json").write_text(json.dumps(review))
    assert recorded(tmp_path, world, world.engines)["review"] == review
    pack["traffic"]["actors"][0]["name"] = "edited"
    (folder / "scene.json").write_text(json.dumps(pack))
    assert "error" in recorded(tmp_path, world, world.engines)
    data["version"] = "other"
    with pytest.raises(RequestError):
        compile_case()
    data["version"] = world.version
    rows[1]["time_s"] = 0.0
    with pytest.raises(RequestError):
        compile_case()


def test_source_anchor_is_not_inferred(tmp_path):
    folder = tmp_path / "ego_pose"
    folder.mkdir()
    np.savetxt(folder / "000000.txt", np.eye(4))
    (tmp_path / "timestamps.json").write_text("{}")
    labels = tmp_path / "labels.txt"
    labels.write_text("")
    study = dict(source=dict(world_from_source=np.eye(4), inputs_sha256={"ego_pose/000000.txt": "wrong"}))
    with pytest.raises(ValueError, match="pose differs"):
        converted_boxes(tmp_path, labels, study, "test")


def test_per_camera_state_and_replay(world):
    """Elevating a camera cannot remove a participant or advance a stored trajectory."""
    plan = default_plan(world.engines, duration=1.0)
    original = fork(world, plan)
    head = original.plan()
    picture = {}
    for view in ("chase", "elevated", "cockpit"):
        jpeg, meta = original.camera("base", 200, view)
        assert meta["view"] == view and meta["time_ms"] == 200
        assert meta["kind"] == "pose_render" and jpeg.startswith(b"\xff\xd8")
        picture[view] = jpeg
    assert len(set(picture.values())) == 3
    assert original.plan() == head
    with pytest.raises(RequestError):
        original.camera("base", 200, "fake")
    with pytest.raises(RequestError):
        view_camera(np.eye(4), "fake")
    samples = {}
    for view in picture:
        s = Session(world.engines, "traffic", view, traffic=plan)
        try:
            snap = s.advance(dict(steps=8, control=dict(throttle=0.43)))
            frame = snap["observations"]["camera"]
            assert frame["sensor_id"].endswith(":" + view)
            assert set(frame["world_from_actors"]) == {a["id"] for a in plan["actors"]}
            ego = np.asarray(frame["world_from_ego"])
            if view == "cockpit":
                assert not frame["actor_visible_pixels"].get("2")
            else:
                expected = chase_camera(ego) if view == "chase" else view_camera(ego, view)
                np.testing.assert_array_equal(expected, frame["world_from_camera"])
                if view == "elevated":
                    assert frame["actor_visible_pixels"]["2"] > 0
                    assert expected[2, 3] - ego[2, 3] == pytest.approx(3.9)
            samples[view] = digest(
                [s.trace()["physics_samples"], s.trace()["actuation"], s.observation("lidar")["ranges_m"]]
            )
        finally:
            s.close()
    assert len(set(samples.values())) == 1
