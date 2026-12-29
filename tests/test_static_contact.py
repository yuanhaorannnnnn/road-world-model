import json

import numpy as np
import pytest

from roadworld.engines import _check_road_files
from roadworld.physx_adapter import PhysXSimulator
from roadworld.scene import file_sha256
from roadworld.static_contact import attach, boxes, contact_files


BOX = dict(id="post", kind="bollard", center_m=[4, 5, 1], size_m=[.2, .2, 2], yaw_rad=0)
SPEC = dict(shell="walls.npz", boxes="fixed.json", inactive_ids=["spare"])


def test_package_binding(tmp_path):
    doc = dict(schema_version=1, calibration="cal", lidar=dict(surface="scan"),
               contact=dict(mesh="floor", coverage="mask"))
    assert not contact_files(doc)
    doc["contact"]["static"] = SPEC
    with pytest.raises(ValueError):
        contact_files(doc)
    doc["schema_version"] = 2
    assert contact_files(doc) == {"walls.npz", "fixed.json"}
    doc["derived_sha256"] = {}
    for name in ("cal", "scan", "floor", "mask", "walls.npz"):
        (tmp_path / name).write_bytes(b"")
        doc["derived_sha256"][name] = file_sha256(tmp_path / name)
    with pytest.raises(ValueError, match="fixed.json"):
        _check_road_files(tmp_path, doc)
    doc["derived_sha256"]["fixed.json"] = "0" * 64
    (tmp_path / "fixed.json").write_text("[]")
    with pytest.raises(ValueError, match="mismatch"):
        _check_road_files(tmp_path, doc)


@pytest.mark.parametrize("change", [dict(center_m=[0, 0, float("nan")]), dict(size_m=[0, 2, 2]),
                                    dict(yaw_rad=True), dict(id="")])
def test_malformed_boxes(change):
    with pytest.raises(ValueError):
        boxes([{**BOX, **change}], [])


def test_static_scene(tmp_path):
    pts = np.eye(3)
    faces = np.array([[0, 1, 2]])
    np.savez(tmp_path / "walls.npz", vertices=pts + 1, triangles=faces)
    (tmp_path / "fixed.json").write_text(json.dumps([BOX, dict(BOX, id="spare")]))
    v, t, fixed = attach(tmp_path, SPEC, pts, faces)
    assert len(v) == 6 and t.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert len(fixed) == 1 and fixed[0].half_extents == (.1, .1, 1)
    with pytest.raises(ValueError):
        boxes([BOX, BOX], [])
    with pytest.raises(ValueError):
        boxes([BOX], ["missing"])
    with pytest.raises(ValueError):
        PhysXSimulator(v, t, [0] * 3, 0, actors=fixed, fixtures=fixed)
    np.savez(tmp_path / "walls.npz", vertices=pts, triangles=faces + 1)
    with pytest.raises(ValueError):
        attach(tmp_path, SPEC, pts, faces)


def test_fixed_contact_is_not_a_traffic_actor():
    sim = PhysXSimulator.__new__(PhysXSimulator)
    sim.actor_ids = ("van", "post")
    sim.static = {"post": "bollard"}
    with pytest.raises(ValueError):
        sim.set_actor_target("post", [0] * 3, 0)
    state = sim._world_state(dict(obstacles=[1, 2], chassis_contacts=[dict(obstacle_index=1)]))
    assert state.actors == {"van": 1}
    contact = state.vehicle["chassis_contacts"][0]
    assert contact["fixture_id"] == "post" and contact["actor_id"] is None
