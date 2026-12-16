"""CPU reference checks. No servers or GPU. See examples/task-b3.md for native setup."""

from dataclasses import replace
import json
from urllib.error import HTTPError

import numpy as np
import pytest

from roadworld import eval_evidence, eval_matrix, synthesize
from roadworld.box_projection import box, compound_box, compound_polygons, polygon
from roadworld.composite import VehicleInstance, render_vehicles
from roadworld.engines import open_engines
from roadworld.lidar import LidarActor, LidarConfig, LidarRenderer, VisibleGeometry
from roadworld.lidar_materials import Material, physical_response, vehicle_materials
from roadworld.lidar_preview import png
from roadworld.physics import CHASSIS_CENTER, CHASSIS_HALF_EXTENTS, PhysXVehicle, has_compound_collider
from roadworld.policy_check import digest, encode
from roadworld.protocol import RequestError
from roadworld.traffic import STYLES
from roadworld.vehicle_collider import ego_parts, traffic_parts
from tools.audit_physics_visual import K, OBSERVER, road, run, silhouette
from test_task_a1 import recipe, serve
from test_task_a2 import MODELS, spec

pytest_plugins = ["test_task_a1"]


@pytest.mark.parametrize("model", STYLES)
def test_compound_silhouette(model):
    half = tuple(v / 2 for v in STYLES[model])
    pose = np.eye(4)
    pose[:3, 3] = [-2, 2.8, half[2] - .54]
    parts = traffic_parts(half, model)
    item = compound_box(1, pose, parts)
    corners = np.concatenate([b["corners_world_m"] for b in item["collider_parts"]])
    np.testing.assert_allclose(item["bounds_world_m"], [corners.min(axis=0), corners.max(axis=0)])
    _, _, ids = render_vehicles(np.zeros((360, 640, 3), np.uint8),
                                np.full((360, 640), np.nan, np.float32), OBSERVER, K,
                                [VehicleInstance(pose, half, 1, model=model)])
    old = silhouette(ids == 1, polygon(box(1, pose, half), OBSERVER, K))
    new = silhouette(ids == 1, compound_polygons(item, OBSERVER, K))
    assert new["iou"] > old["iou"]
    assert new["edge_p95_px"] < old["edge_p95_px"]
    print(model, old, new)


def test_native_contacts_and_projection():
    if not has_compound_collider():
        pytest.skip("rebuild the Vehicle2 adapter with rw_create_compound")
    assert min(c[2] - h[2] for c, h in ego_parts()) >= CHASSIS_CENTER[2] - CHASSIS_HALF_EXTENTS[2] - 1e-8
    tiny = (.08, .08, .08)
    car_size = (2.15, .88, .67)
    for x, z, half, overlap in [
        (2, 1.11, tiny, False), (-2, 1.11, tiny, False), (0, 1.11, tiny, True), (2, .58, tiny, True),
        # Full-size obstacle clears the ego hood. Reverse the vertical offset to
        # exercise the kinematic hood under the ego rear, then overlap both bodies.
        (4.1, 1.6, car_size, False), (-4.1, .1, car_size, False), (-4.1, .67, car_size, True),
    ]:
        for compound in (False, True):
            probe = ((x, 0, z), half)
            with PhysXVehicle(*road("pass"), obstacles=[probe], compound=compound) as car:
                for _ in range(2):
                    contacts = car.step()["chassis_contacts"]
                    assert any(p["obstacle_index"] == 0 for p in contacts) == (overlap or not compound)
                    car.reset()
    case = run("pass")
    assert case["collider_model"] == "compound"
    assert max(case["peaks"]["coupled"].values()) < 1e-8
    for key, iou, edge in [("ego", .8, 10), ("traffic", .82, 12)]:
        old, new = (case["silhouette"][model][key] for model in ("single_box", "compound"))
        assert new["mean_iou"] >= iou > old["mean_iou"]
        assert new["max_edge_p95_px"] <= edge < old["max_edge_p95_px"]


def test_material_response():
    for mode, seed in [("unknown", 0), ("physical", -1), ("physical", True), ("physical", 2**64)]:
        with pytest.raises(ValueError):
            LidarConfig.preview(return_mode=mode, raydrop_seed=seed)
    levels, rates = physical_response(np.arange(len(Material)), 1., 8., 60.)
    assert min(levels[Material.lane_marking], levels[Material.vehicle_lamp]) > levels[Material.vehicle_paint]
    assert levels[Material.vehicle_paint] > levels[Material.asphalt] > max(
        levels[Material.vehicle_glass], levels[Material.vehicle_tire])
    assert rates[Material.vehicle_tire] < rates[Material.vehicle_paint]
    for values in (physical_response(Material.asphalt, np.linspace(1, 0, 11), 10., 60.),
                   physical_response(Material.vehicle_paint, 1., np.arange(1, 61), 60.)):
        assert all(np.all(np.diff(v) < 0) for v in values)
    assert [Material(i).name for i in vehicle_materials(np.arange(8), 8)] == [
        "vehicle_paint", "vehicle_glass", "vehicle_trim", "vehicle_lamp", "vehicle_lamp",
        "vehicle_trim", "vehicle_metal", "vehicle_tire"]


def forward(scene, *, seed=0, start=0., actors=()):
    n = 1024
    zeros = np.zeros(n)
    config = LidarConfig(np.arange(n) / n, zeros.astype(int), zeros, zeros, np.eye(4),
                         return_mode="physical", raydrop_seed=seed)
    return LidarRenderer(scene, config).render(start, start + .1, lambda _: np.eye(4), actors)


def test_replay_raydrop_and_occlusion():
    scene = VisibleGeometry([[11, 0, 0]], [[-1, 0, 0]], .4, material_class="vehicle_paint")
    paint = forward(scene)
    a = paint.as_dict()
    assert encode(a) == encode(forward(scene).as_dict())
    assert a["status"] != forward(scene, seed=1).status.tolist()
    assert a["status"] != forward(scene, start=.1).status.tolist()
    assert a["hardware_calibrated"] is False and a["return_model"] == "physical_material_raydrop_v1"
    assert a["material_summary"] == {"vehicle_paint": 1024}
    grazing = forward(VisibleGeometry([[11, 0, 0]], [[.01, 1, 0]], .4, material_class="vehicle_paint"))
    assert grazing.as_dict()["raydrop_count"] > a["raydrop_count"] > 0
    pose = np.array([[0, -1, 0, 3], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
    actor = LidarActor("van", [[-1, 0, -1], [1, 0, -1], [0, 0, 1]], [[0, 1, 2]],
                       lambda _: pose, material_kinds=[1])
    glass = forward(scene, actors=[actor])
    np.testing.assert_allclose(glass.normals_world, np.tile([1, 0, 0], (1024, 1)))
    b = glass.as_dict()
    assert b["material_summary"] == {"vehicle_glass": 1024}
    assert b["raydrop_count"] > a["raydrop_count"]
    assert b["raydrop_fraction"] == b["raydrop_count"] / 1024
    for i, status in enumerate(b["status"]):
        if status == "hit":
            assert b["hit_actor_ids"][i] == "van" and b["ranges_m"][i] == 3
            assert 0 <= b["intensities"][i] <= 1
        else:
            assert status == "raydrop" and not b["intensity_valid"][i]
            assert all(b[k][i] is None for k in ("intensities", "ranges_m", "points_world_m", "hit_actor_ids"))
    assert png(dict(b, max_range_m=60, world_from_ego_at_start=np.eye(4).tolist())).startswith(b"\x89PNG")
    masked = forward(VisibleGeometry([[11, 0, 0]], [[1, 0, 0]], .4,
                                     unknown_boxes=[[[1, -1, -1], [2, 1, 1]]])).as_dict()
    assert set(masked["status"]) == {"unknown_coverage"} and masked["raydrop_fraction"] == 0


@pytest.mark.parametrize("optional, expected", [
    ({}, "generic_surface"),
    (dict(rgb=[[12, 95, 43]]), "foliage"),
    (dict(rgb=[[122, 122, 122]]), "building"),
    (dict(survey_class=[2], spatial_order="roadworld.ordered-discs.v1"), "asphalt"),
    (dict(survey_class=[6], rgb=[[0, 200, 0]]), "building"),
    (dict(material_class=["lane_marking"]), "lane_marking"),
])
def test_package_schemas(tmp_path, optional, expected):
    p = tmp_path / "visible_surface.npz"
    np.savez(p, points=[[9, 0, 0]], normals=[[-3, 0, 0]], radius_m=.25, **optional)
    scan = forward(VisibleGeometry.from_npz(p))
    assert scan.as_dict()["material_summary"] == {expected: 1024}
    assert (scan.normals_world[:, 0] == -1).all()


def test_static_triangles_and_bvh_order():
    vertices = np.array([[7, -1, -1], [7, 1, -1], [7, 0, 1]])
    scene = VisibleGeometry(vertices=vertices, faces=[[0, 1, 2]], triangle_material_class=["building"])
    scan = forward(scene)
    assert scan.as_dict()["material_summary"] == {"building": 1024}
    np.testing.assert_allclose(scan.normals_world, np.tile([1, 0, 0], (1024, 1)))
    points = [[i, 0, 0] for i in range(24, 0, -1)]
    scene = VisibleGeometry(points, [[1, 0, 0]] * 24, .25, material_class=[1] * 23 + [2])
    assert forward(scene).as_dict()["material_summary"] == {"lane_marking": 1024}


def test_isolated_mode_switch(package):
    with serve(package) as (_, fetch):
        first, second = [fetch("sessions", {"scenario": "collision"})["session_id"] for _ in range(2)]
        with pytest.raises(HTTPError) as exc:
            fetch("lidar/mode", {"mode": "physical"})
        assert exc.value.code == 409
        fetch(f"lidar/mode?session_id={first}", {"mode": "physical"})
        for sid, mode in [(first, "physical"), (second, "geometric")]:
            fetch(f"sessions/{sid}/advance", dict(steps=4, control=dict(throttle=.2)))
            assert fetch(f"sessions/{sid}/lidar").get("lidar_mode", "geometric") == mode


def test_switch_and_dataset(package, tmp_path):
    with serve(package) as (app, fetch):
        status = fetch("status")
        assert status["lidar_mode"] == status["lidar"]["mode"] == "geometric"
        assert status["physics"]["collider_shapes_ego"] == (len(ego_parts()) if has_compound_collider() else 1)
        sid = fetch("sessions", {"scenario": "collision"})["session_id"]
        with pytest.raises(HTTPError):
            fetch("lidar/mode", {"mode": "bad"})
        for mode in ("physical", "geometric"):
            result = fetch("lidar/mode", {"mode": mode})
            assert result["lidar_mode"] == mode and result["lidar"] == fetch("status")["lidar"]
            fetch(f"sessions/{sid}/advance", dict(steps=4, control=dict(throttle=.2)))
            scan = fetch(f"sessions/{sid}/lidar")
            assert scan.get("lidar_mode", "geometric") == mode
            if mode == "physical":
                assert any(name.startswith("vehicle_") for name in scan["material_summary"])
        r = dict(recipe(app), lidar_mode="physical", frames_per_variant=1)
        out = tmp_path / "dataset"
        synthesize.generate(r, app.worlds, out)
        assert synthesize.verify_dataset(out)["verified"]
        assert json.loads((out / "build.json").read_bytes())["lidar_mode"] == "physical"
        scan = json.loads((out / "v0000-f00000/lidar.json").read_bytes())
        assert scan["raydrop_count"] > 0
        scan["intensities"][scan["status"].index("hit")] = 1.2
        with pytest.raises(ValueError, match="physical intensity"):
            synthesize._verify_returns(scan, "physical", len(scan["status"]))


def test_matrix_replay(package, tmp_path):
    with serve(package) as (app, _):
        request = spec(app.primary, app.models, ("scan",))
        with pytest.raises(RequestError):
            eval_matrix.grid(dict(request, lidar_mode="bad"))
        hashes = []
        for mode in ("geometric", "physical"):
            out = tmp_path / mode
            report = eval_matrix.generate(dict(request, lidar_mode=mode), app.worlds, app.models, out)
            assert report["lidar_mode"] == mode and report["counts"]["completed"] == 1
            assert eval_evidence.verify(out)["counts"] == report["counts"]
            assert eval_evidence.verify(out / "report.html")["verified"] == "html"
            record = json.loads((out / "traces/c0000.json").read_bytes())
            assert digest(encode(record["first"])) == record["repeat_sha256"] and "repeat" not in record
            print(mode, record["repeat_sha256"])
            hashes.append([packet["lidar"] for packet in record["first"]["inputs"]])
        assert hashes[0] != hashes[1]


def test_tfv5_cpu_ab(package):
    if not (MODELS / "tfv5/model_0030_0.pth").is_file():
        pytest.skip("set ROADWORLD_MODELS for the TFv5 CPU intervention")
    pytest.importorskip("timm")
    from tools.adapters.tfv5_policy import TFv5Policy, histogram

    policy = TFv5Policy(MODELS / "tfv5", device="cpu")
    packets, commands, histograms = [], [], []
    for mode in ("geometric", "physical"):
        engine, status = open_engines(package, None, None, 256, 120, lidar_mode=mode)
        assert engine, status.get("error")

        def record(obs):
            packets.append(obs)
            return dict(throttle=.45)

        eval_matrix.trial(replace(engine, controller="external", controller_factory=lambda: record),
                          dict(scenario="collision", duration_s=.4), lambda: False)
        obs = packets[-1]
        scan = obs["lidar"]
        assert scan["status"].count("hit") and (("raydrop" in scan["status"]) == (mode == "physical"))
        histograms.append(histogram(scan, policy.c))
        command = policy.step(obs)
        target = policy.target_speed
        assert policy.step(obs) == command and policy.target_speed == target
        commands.append((target, command["steering_rad"]))
        print(mode, obs["time_s"], scan["status"].count("hit"), commands[-1])
        if mode == "geometric":
            fixed = {k: v for k, v in obs.items() if k != "lidar"}
        else:
            assert fixed == {k: v for k, v in obs.items() if k != "lidar"}
    diff = abs(histograms[1] - histograms[0])
    print("BEV changed bins, L1", np.count_nonzero(diff), float(diff.sum()))
    assert diff.sum() > 0 and all(a != b for a, b in zip(*commands))
