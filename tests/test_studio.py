"""Asset-free coverage, world identity, comparison and CPU projection contracts."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from hashlib import sha256
from zipfile import ZipFile
import json
import math
from pathlib import Path
import shutil
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import pytest

from roadworld.api import Application, Server
from roadworld.engines import open_dynamics, open_engines
from roadworld.feedback import scan_report
from roadworld.scan_example import controller
from roadworld.maneuver import DEFAULTS, longitudinal, maneuver_document, propose
from roadworld.protocol import RequestError
from roadworld.paired_view import paired_view
from roadworld.replay import compare, replay_camera
from roadworld.runtime import Session
from roadworld.scene import file_sha256
from roadworld.worlds import discover, World, vehicle_asset
from roadworld.view import capture, capture_pose, preview_frame
from roadworld.transfer import measure
from tools.build_point_world import build, read_sequence
from tools.build_sample_world import sample
from tools.verify_paired_view import verify as verify_pair


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    root = tmp_path_factory.mktemp("library")
    build(
        root / "north",
        "north",
        "Northbound",
        *sample(),
        None,
        dict(dataset="generated", synthetic=True),
    )
    return root


@pytest.fixture(scope="module")
def north(library):
    engines, status = open_engines(library / "north", None, None, 384, 12)
    assert engines is not None, status.get("error")
    return World("north", status, engines)


def test_rotated_spawn_gap_and_holes(north):
    doc = propose(north.surface, north.manifest["spawn"])
    assert doc["offset_m"] == -3.5
    assert north.engines.yaw == pytest.approx(np.pi / 2)
    assert longitudinal([9.0, 2, 0], [4.0, 12.0, 1], np.pi / 2) == pytest.approx(10.0)
    assert north.engines.height_at(13.5, 14.0) is None
    assert north.engines.height_at(20.5, 14.0) is not None
    assert north.describe()["synthetic"]
    assert north.describe()["renderer"] == "points"
    assert north.preview(Path(__file__).parent) is None


def test_multi_world_comparison_uses_fixed_side_and_only_opens_an_exact_repeat(north):
    state = north.proposed()
    assert state["offset_m"] == -3.5
    good, _ = measure(north, {"maneuver": state})
    assert good["outcome"] == "completed"
    assert good["runs"]["approach"]["trigger_s"] and not good["runs"]["early_brake"]["trigger_s"]
    row, full = measure(north, {"maneuver": state, "open_sha256": good["report_sha256"]})
    assert row == good and full["matched_prefix_samples"] == row["matched_prefix_samples"]
    other = {**state, "offset_m": 3.5}
    fail, data = measure(north, {"maneuver": other})
    assert fail["outcome"] == "interrupted" and fail["failed_case"] == "approach" and data is None
    assert fail["runs"]["approach"]["samples"] == 356 and "early_brake" not in fail["runs"]
    with pytest.raises(RequestError) as changed:
        measure(north, {"maneuver": other, "open_sha256": good["report_sha256"]})
    assert changed.value.status == 409
    again, interruption = measure(north, {"maneuver": other, "open_sha256": fail["report_sha256"]})
    assert again == fail and interruption["schema"] == "roadworld.failed_comparison.v1"
    missing, _ = measure(north, {"maneuver": {**state, "offset_m": 7.0}})
    assert missing["outcome"] == "unsupported" and not missing["runs"]
    with pytest.raises(RequestError):
        measure(north, {"maneuver": state, "provider": "unknown"})
    assert north.engines.poster.startswith(b"\xff\xd8")
    for name in ("mesh", "points"):
        data = PlyData.read(BytesIO(north.geometry(name == "mesh")))
        assert len(data["vertex"]) > 0
        if name == "mesh":
            assert len(data["face"]) == north.manifest["contact"]["triangles"]
        else:
            assert "red" in data["vertex"].data.dtype.names
            assert "nx" not in data["vertex"].data.dtype.names
    discs = PlyData.read(BytesIO(north.geometry(False, discs=True)))["vertex"].data
    with np.load(north.package / north.manifest["lidar"]["surface"], allow_pickle=False) as source:
        for key in ("input_support_count", "radius_m"):
            np.testing.assert_array_equal(discs[key], source[key])
        for i, axis in enumerate("xyz"):
            np.testing.assert_array_equal(discs[axis], source["points"][:, i])
            np.testing.assert_array_equal(discs["n" + axis], source["normals"][:, i])
        for i, name in enumerate(("red", "green", "blue")):
            np.testing.assert_array_equal(discs[name], source["rgb"][:, i])
    assert vehicle_asset("npc") != vehicle_asset("ego")


def test_capture_static_camera_pose_depth_and_identity(north):
    session = Session(north.engines, "solo")
    try:
        original = session.snapshot()
        blob = capture(north, {})
        assert blob == capture(north, {}) and blob != capture(north, {"left_m": 1.7})
        assert blob == capture(north, {"extended": False})
        with pytest.raises(RequestError, match="标定图像"):
            capture(north, {"extended": True})
        with pytest.raises(RequestError, match="boolean"):
            preview_frame(north, {"extended": "true"})
        assert session.snapshot() == original
        with ZipFile(BytesIO(blob)) as archive:
            info = json.loads(archive.read("view.json"))
            jpeg, preview = preview_frame(north, {})
            assert preview["schema"] == "roadworld.view-preview.v1"
            assert preview["jpeg_sha256"] == info["sha256"]["color.jpg"]
            assert jpeg == archive.read("color.jpg")
            for field in ("world", "version", "K", "renderer", "counts", "world_from_camera"):
                assert preview[field] == info[field]
            assert session.snapshot() == original
            assert info["version"] == north.version
            w, h = info["width"], info["height"]
            assert w == 384 and Image.open(BytesIO(archive.read("color.jpg"))).size == (w, h)
            for name, expected in info["sha256"].items():
                assert sha256(archive.read(name)).hexdigest() == expected
            depth = np.frombuffer(archive.read("depth.f32"), dtype="<f4").reshape(h, w)
            support = np.frombuffer(archive.read("support.u8"), dtype=np.uint8).reshape(h, w)
            np.testing.assert_array_equal(np.isfinite(depth), support == 1)
            assert 0 < info["counts"][1] < w * h
            assert info["counts"][0] + info["counts"][1] == w * h
            pose = np.array(info["world_from_camera"])
            assert capture(north, {"world_from_camera": pose.tolist()}) == blob
            transformed = capture_pose(
                pose, north.engines.yaw, dict(forward_m=3, left_m=1, up_m=0.5, yaw_deg=90)
            )
            np.testing.assert_allclose(transformed[:3, 3] - pose[:3, 3], [-1, 3, 0.5], atol=1e-6)
            np.testing.assert_allclose(transformed[:3, 2], [-1, 0, 0], atol=1e-6)
        for bad in (
            dict(world_from_camera=[[1]]),
            dict(world_from_camera=np.diag([-1, 1, 1, 1]).tolist()),
            dict(up_m=math.nan),
            dict(yaw_deg=True),
            dict(assets="x"),
        ):
            with pytest.raises(RequestError):
                capture(north, bad)
    finally:
        session.close()


@pytest.mark.parametrize(
    "bad",
    [
        {"offset_m": 1.999},
        {"duration_s": math.nan},
        {"speed_mps": True},
        {"distance_m": 16},
        {"trigger_m": -2},
        {"early_brake_s": 14},
        {"change_s": 4, "duration_s": 4},
        {"plugin": "x"},
    ],
)
def test_invalid_maneuver_input_is_rejected(bad):
    with pytest.raises(RequestError):
        maneuver_document(bad)


def test_maneuver_trials_are_aligned_repeatable_and_respond_to_control(north):
    inputs = {"maneuver": {"offset_m": -3.5}, "name": "north cut-in"}
    report = compare(north, inputs)
    assert compare(north, inputs) == report
    assert report["version"] == north.version
    assert report["dt"] == 0.01 and report["control_step_s"] == 0.05
    assert report["matched_prefix_samples"] == 251
    a, b = report["runs"].values()
    assert len(a["frames"]) == len(b["frames"]) == 1401
    assert a["frames"][:251] == b["frames"][:251]
    assert a["frames"][0]["npc"][0] - a["frames"][0]["ego"][0] == pytest.approx(3.5)
    event = {e["type"]: e for e in a["events"]}
    trigger = event["cutin_trigger"]["time_s"]
    step = round(trigger / report["dt"])
    assert a["frames"][step - 1]["gap"] >= 16 > a["frames"][step]["gap"]
    assert a["frames"][step]["gap"] == event["cutin_trigger"]["projected_center_gap_m"]
    assert event["cutin_complete"]["time_s"] - trigger == pytest.approx(3.0)
    assert b["frames"][step]["gap"] > a["frames"][step]["gap"]
    early = {e["type"]: e["time_s"] for e in b["events"]}
    assert "cutin_trigger" not in early
    assert early["brake_applied"] - early["brake_command"] == pytest.approx(0.03)
    coverage = {}
    image, anchor = replay_camera(
        north, report, {"frame": [str(step)], "view": ["chase"]}, coverage_out=coverage
    )
    assert coverage["time_s"] == trigger and coverage["case"] == "approach"
    assert coverage["provider"] == "points" and 0 < coverage["background_depth_fraction"] < 1
    assert "supported_rgb_fraction" not in coverage
    assert Image.open(BytesIO(image)).width == 384 and 0 < anchor[0] < 1
    with pytest.raises(RequestError, match="sample"):
        replay_camera(north, report, {"frame": ["-1"]})
    with pytest.raises(RequestError, match="版本"):
        replay_camera(north, {**report, "version": "other"}, {"frame": ["0"]})
    with pytest.raises(RequestError, match="3.55") as exc:
        compare(north, {"maneuver": {"offset_m": 3.5}})
    assert exc.value.status == 422
    partial = exc.value.report
    assert partial["world"] == north.key and partial["version"] == north.version
    assert partial["failed_case"] == "approach" and list(partial["runs"]) == ["approach"]
    trial = partial["runs"]["approach"]
    assert trial["frames"][-1]["t"] == partial["time_s"] == 3.55
    stopped = trial["events"][-1]
    assert stopped["query_time_s"] == 3.56
    assert north.engines.height_at(*stopped["unsupported_xy_m"]) is None


def test_cutin_reset_clears_trigger_and_restores_side(north):
    doc = {**DEFAULTS, "offset_m": -3.5}
    session = Session(north.engines, "cutin", maneuver=doc, sensors=False)
    try:
        first = session.snapshot()
        for _ in range(4):
            session.advance({"steps": 30, "control": {"throttle": 0.68}})
        assert session.trigger_ms is not None
        snap = session.reset({"run_id": first["run_id"]})
        assert session.trigger_ms is None and not snap["events"]
        assert first["actor"]["position"] == snap["actor"]["position"]
        assert session.trace(first["run_id"])["create"]["maneuver"] == doc
    finally:
        session.close()


def test_matched_view_uses_one_draw_and_can_be_recomposed_without_physics(north, monkeypatch):
    report = json.loads(json.dumps(compare(north, {"maneuver": {"offset_m": -3.5}})))
    draw = north.engines.inspect_camera
    calls = []

    def inspect(pose, *, diagnostics):
        calls.append(pose)
        return draw(pose, diagnostics=diagnostics)

    monkeypatch.setattr(north.engines, "inspect_camera", inspect)
    monkeypatch.setattr(north.engines, "physics_factory", None)
    before = paired_view(north, report, {"frame": ["100"]})
    equal = verify_pair(BytesIO(before), report)
    assert equal["changed_ids"] == equal["changed_rgb"] == 0 and equal["report_checked"]
    after = paired_view(north, report, {"frame": ["530"]})
    result = verify_pair(BytesIO(after), report)
    assert len(calls) == 2 and result["anchor"] == "early_brake"
    assert result["changed_ids"] > 0 and result["changed_rgb"] > 0
    assert result["time_s"] == 5.30

    changed = BytesIO()
    with ZipFile(BytesIO(after)) as raw, ZipFile(changed, "w") as out:
        files = {key: raw.read(key) for key in raw.namelist()}
        meta = json.loads(files["pair.json"])
        assert np.allclose(meta["world_from_camera"], calls[-1])
        assert meta["vehicle_projection"] == "roadworld.gpu.actors.v1"
        assert len(meta["assets"]["binary_sha256"]) == 64
        unknown = BytesIO()
        with ZipFile(unknown, "w") as tamper:
            for name, value in files.items():
                if name == "pair.json":
                    value = json.dumps({**meta, "vehicle_projection": "unknown"}).encode()
                tamper.writestr(name, value)
        with pytest.raises(ValueError, match="unknown vehicle projection"):
            verify_pair(unknown, report)
        files["second.u8"] = files["first.u8"]
        meta["sha256"]["second.u8"] = sha256(files["second.u8"]).hexdigest()
        files["pair.json"] = json.dumps(meta).encode()
        for key, buf in files.items():
            out.writestr(key, buf)
    with pytest.raises(ValueError, match="actor IDs differ"):
        verify_pair(changed, report)
    report["runs"]["early_brake"]["frames"][530]["ego"][1] += 0.25
    with pytest.raises(ValueError, match="poses"):
        verify_pair(BytesIO(after), report)


def test_matched_view_requires_same_time_and_version(north):
    report = {
        "world": north.key,
        "version": north.version,
        "kind": "local",
        "runs": {"approach": {"frames": [{"t": 0.01}]}, "early_brake": {"frames": [{"t": 0.02}]}},
    }
    for params in ({}, {"frame": ["x"]}, {"frame": ["0", "1"]}, {"frame": ["-1"]}, {"frame": ["1"]}):
        with pytest.raises(RequestError):
            paired_view(north, report, params)
    with pytest.raises(RequestError, match="版本"):
        paired_view(north, dict(report, version="other"), {"frame": ["0"]})
    with pytest.raises(RequestError, match="时刻不一致"):
        paired_view(north, report, {"frame": ["0"]})


def test_control_source_uses_only_the_scan_and_resets_each_instance():
    # No object class, pose, ground truth, camera or even clock supplied.
    static = dict(status=["hit"], ranges_m=[5.0], azimuth_rad=[0.0], elevation_rad=[-0.29])
    pilot = controller()
    assert pilot({"lidar": None}).throttle > 0
    assert pilot({"lidar": dict(static, status=["unknown_coverage"])}).throttle > 0
    assert pilot({"lidar": static}).brake > 0
    assert pilot({"lidar": None}).brake > 0
    assert controller()({"lidar": None}).brake == 0


def test_scan_intervention_is_isolated_and_traceable(north):
    other = Session(north.engines, "solo")
    try:
        existing = other.snapshot()
        with pytest.raises(RequestError):
            scan_report(north, {"control_source": "custom:callback"})
        report = scan_report(north, {})
        pair = paired_view(north, report, {"frame": ["221"]})
        assert verify_pair(BytesIO(pair), report)["anchor"] == "delivered"
        assert other.snapshot() == existing and north.engines.controller == "manual"
        assert report["kind"] == "scan" and list(report["runs"]) == ["delivered", "withheld"]
        evidence = report["evidence"]
        assert evidence["all_observed"]
        first = evidence["cases"]["delivered"]["first_brake"]
        obs = first["observation"]
        assert obs["beam"]["actor_id"] == "1"
        assert obs["beam"]["beam_time_s"] < obs["lidar_delivery_s"] <= obs["time_s"]
        assert first["effective_s"] - obs["time_s"] == pytest.approx(0.03)
        present = report["runs"]["delivered"]
        masked = report["runs"]["withheld"]
        assert len(present["frames"]) == len(masked["frames"]) == 301
        for c, frame in zip(present["commands"], present["observations"], strict=True):
            assert c["input_sequences"] == {
                "camera": frame["camera_sequence"],
                "lidar": frame["lidar_sequence"],
            }
        assert all(not f["supplied_lidar"] for f in masked["observations"])
        assert any(f["delivered_scan_sha256"] for f in masked["observations"])
        assert not any(c["value"]["brake"] for c in masked["commands"])
        assert evidence["cases"]["withheld"]["chassis_contacts_s"]
        assert not evidence["cases"]["delivered"]["chassis_contacts_s"]
        assert evidence["cases"]["solo"]["first_brake"] is None
        assert evidence["first_physics_difference_s"] > first["effective_s"]
    finally:
        other.close()


def test_standalone_catalog_never_adds_a_default_world_or_loads_a_renderer(library, tmp_path):
    def unexpected(path):
        raise AssertionError(f"eagerly loaded {path}")

    app = Application(None, {"catalog_only": True}, library=tmp_path, load_world=unexpected)
    assert not app.worlds and app.primary.key == ""
    with pytest.raises(RequestError):
        app.select({})
    app = Application(None, {"catalog_only": True}, library=library, load_world=unexpected)
    assert app.select({}).key == "north"
    assert list(app.worlds) == ["north"] and not app.appearance_checks
    assert not app.primary.describe()["loaded"]


def test_profile_matches_physics_and_reports_real_holes_without_opening_a_camera(library, north):
    from base64 import b64decode
    from roadworld.road_profile import road_profile
    from roadworld.worlds import read_package

    world = read_package(library / "north", lambda path: pytest.fail("unexpected activation"))
    for kind in ("heading", "route"):
        result = road_profile(world, {"path": [kind]})
        assert not world.describe()["loaded"]
        assert result["world"] == world.key and result["version"] == world.version
        assert result["path"] == kind and result["step_m"] == 0.25
        grid = result["grid"]
        mask = np.unpackbits(np.frombuffer(b64decode(grid["valid_xy_bits_lsb"]), "u1"), bitorder="little")
        assert np.array_equal(mask[: world.surface.valid.size], world.surface.valid.ravel())
        samples = result["samples"]
        assert samples[0][0] == 0 and samples[0][1] < samples[0][4] < samples[0][7]
        assert samples[result["first_missing"][0]][0] == 34.25
        if kind == "route":
            assert samples[-1][0] == north.engines.route.end
        for k in range(3):
            first = None
            for i, row in enumerate(samples):
                x, y, z = row[1 + 3 * k : 4 + 3 * k]
                assert north.engines.height_at(x, y) == z
                if z is None and first is None:
                    first = i
            assert first == result["first_missing"][k]


def test_state_only_repeat_uses_the_same_physics_without_activating_sensors(library, north):
    from functools import partial

    def forbidden(_):
        pytest.fail("state-only transfer opened a live camera")

    opts = {
        "renderer": {"provider": "do_not_import:renderer"},
        "control_source": {"provider": "do_not_import:planner"},
    }
    loader = partial(open_dynamics, components=opts)
    app = Application(
        None, {"catalog_only": True}, library=library, load_world=forbidden, load_dynamics=loader
    )
    cold = app.primary
    state = north.proposed()
    expected, _ = measure(north, {"maneuver": state})
    actual, full = measure(
        cold, {"maneuver": state, "open_sha256": expected["report_sha256"]}, load_dynamics=app.load_dynamics
    )
    assert actual == expected and full["world"] == north.key
    assert cold.load and not cold.describe()["loaded"] and not cold.status["ready"]
    private = cold.for_dynamics(loader)
    assert private is not cold and private.status["physics"]["ready"]
    assert not private.status["ready"] and not private.status["camera"]["ready"]
    assert not private.status["lidar"]["ready"] and private.engines.inspect_camera is None
    assert private.engines.controller_factory is None
    for sensor in (private.engines.render_camera, private.engines.render_lidar):
        with pytest.raises(RuntimeError, match="dynamics-only"):
            sensor()
    assert north.for_dynamics(forbidden) is north


def test_dynamics_pins_assets_and_the_configured_simulator(library, tmp_path):
    from roadworld.worlds import read_package

    folder = shutil.copytree(library / "north", tmp_path / "north")
    cold = read_package(folder, lambda path: None)
    config = {"simulator": {"provider": "roadworld.physx_adapter:PhysXSimulator"}}
    engine = open_dynamics(folder, components=config, expected_version=cold.version)
    assert engine.status["physics"]["backend"] == config["simulator"]["provider"]
    with pytest.raises(ValueError, match="road package changed"):
        open_dynamics(folder, expected_version="0" * 64)
    with pytest.raises(ValueError, match="simulator"):
        open_dynamics(folder, components={"simulator": {"provider": "unknown"}})
    with pytest.raises(RequestError) as e:
        cold.for_dynamics(lambda *a, **k: None)
    assert e.value.status == 503 and cold.load
    # Even an unused, checked road asset must not be swapped between inventory and measurement.
    (folder / cold.manifest["lidar"]["surface"]).write_bytes(b"changed")
    with pytest.raises(RequestError) as e:
        measure(cold, {}, load_dynamics=open_dynamics)
    assert e.value.status == 503 and not cold.describe()["loaded"]


def test_direct_sweep_retains_canonical_success_and_failure_without_a_server(library, tmp_path, monkeypatch):
    from tools import verify_transfer

    def unexpected(*a, **kw):
        pytest.fail("unexpected HTTP or full renderer")

    monkeypatch.setattr(verify_transfer, "request", unexpected)
    monkeypatch.setattr("roadworld.engines._prepare_camera", unexpected)
    monkeypatch.setattr("roadworld.engines._prepare_lidar", unexpected)
    for side, outcome, exit_code in ((-3.5, "completed", 0), (3.5, "interrupted", 2), (7, "unsupported", 2)):
        out = tmp_path / str(side)
        code = verify_transfer.run(None, out, {"offset_m": side}, None, library=library)
        assert code == exit_code
        plan = json.loads((out / "run-1.json").read_bytes())
        row = plan["worlds"][0]["result"]
        assert row["outcome"] == outcome
        assert json.loads((out / "runtime.json").read_bytes())["mode"] == "dynamics_only"
        for i in (1, 2):
            path = out / "reports" / f"{i}-0001.json"
            assert file_sha256(path) == row["report_sha256"]
            raw = json.loads(path.read_bytes())
            assert raw["inputs"] == row["inputs"] and raw["world"] == "north"
            assert ("error" in raw) == (exit_code == 2)
    row["report_sha256"] = "0" * 64
    assert verify_transfer.run(None, tmp_path / "drift", None, plan, library=library) == 1
    assert json.loads((tmp_path / "drift/summary.json").read_bytes())["checks"][0]["saved_match"] is False


def test_lazy_activation_pins_absence_of_photography(library, north, tmp_path):
    def swapped(path):
        assert path == library / "north"
        return north.engines, {**north.status, "camera": {"appearance_sha256": "b" * 64}}

    app = Application(None, {"catalog_only": True}, library=library, appearance=tmp_path, load_world=swapped)
    assert app.primary.describe()["renderer"] == "points"
    assert app.primary.prepare().engines is None
    assert "changed during activation" in app.primary.status["error"]

    active, status = swapped(library / "north")
    missing = Application(active, status, appearance=tmp_path)
    assert missing.primary.engines is None
    assert "missing appearance" in missing.library_errors[0]["error"]


def test_renderer_override_and_malformed_index_are_isolated(library, north, tmp_path):
    def catalog(provider):
        return Application(
            None, {"catalog_only": True}, library=library, appearance=tmp_path, renderer=provider
        )

    assert catalog("projective").library_errors
    prefix = tmp_path / north.version
    prefix.mkdir()
    (prefix / "index.json").write_text('{"invalid": 1e999}')
    assert catalog(None).library_errors
    for provider in ("points", "custom:render"):
        app = catalog(provider)
        assert not app.library_errors
        assert app.primary.describe()["renderer"] == provider


@pytest.mark.parametrize(
    "field,bad",
    [
        ("id", "two\nlines"),
        ("id", "a/b"),
        ("title", {}),
        ("x_m", math.nan),
        ("yaw_rad", True),
        ("source_frame", -1),
    ],
)
def test_invalid_catalog_metadata_cannot_break_other_worlds(library, tmp_path, field, bad):
    copy = tmp_path / "bad"
    copy.mkdir()
    doc = json.loads((library / "north/manifest.json").read_text())
    target = doc if field in ("id", "title") else doc["spawn"]
    target[field] = bad
    (copy / "manifest.json").write_text(json.dumps(doc))
    worlds, errors = discover(tmp_path, World("base", {}), None)
    assert list(worlds) == ["base"] and errors[0]["directory"] == "bad"
    assert "No such file" not in errors[0]["error"]


def test_catalog_validation_and_mutated_geometry_are_isolated(library, tmp_path):
    base = tmp_path / "library"
    base.mkdir()
    copy = base / "road"
    shutil.copytree(library / "north", copy)
    shutil.copytree(copy, base / "zz_duplicate")
    (base / "outside").symlink_to(library / "north", target_is_directory=True)
    (base / "bad").mkdir()
    (base / "bad/manifest.json").write_text("{}")
    calls = []

    def load(path):
        calls.append(path)
        return open_engines(path, None, None, 320, 12)

    primary = World("base", {})
    worlds, errors = discover(base, primary, load)
    assert set(worlds) == {"base", "north"}
    assert {e["directory"] for e in errors} == {"bad", "zz_duplicate", "outside"}
    w = worlds["north"]
    assert w.engines is None and w.cover().startswith(b"\xff\xd8") and not calls
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: w.prepare(), range(6)))
    assert all(item is w for item in results) and w.engines
    assert calls == [copy]
    extended, errors = discover(base, primary, load, galleries=[library])
    assert extended["north"].package == copy and extended["north"].engines is None
    assert any(e["directory"]=="north" and "duplicate" in e["error"] for e in errors)
    assert calls == [copy]
    (copy / "contact_mesh.npz").write_bytes(b"changed")
    with pytest.raises(RequestError, match="changed"):
        w.geometry(True)


def test_sequence_reserves_whole_frames_and_records_file_hashes(tmp_path):
    poses = tmp_path / "ego_pose"
    poses.mkdir()
    scans = tmp_path / "lidar/background"
    scans.mkdir(parents=True)
    fields = [(k, "f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    for i in range(6):
        stem = f"{i * 2:06d}"
        transform = np.eye(4)
        transform[:2, :2] = [[0, -1], [1, 0]]
        transform[:3, 3] = [4, 100 + i * 3, 7]
        np.savetxt(poses / (stem + ".txt"), transform)
        v = np.array([(1.0, -1.0, 0.0, i, 10, 20), (2.0, 1.0, 0.0, i, 10, 20)], dtype=fields)
        PlyData([PlyElement.describe(v, "vertex")]).write(scans / (stem + ".ply"))
    points, route, rgb, checks, source = read_sequence(tmp_path, 6, 2)
    assert source["check_indices"] == [8] and len(points) == 10
    assert source["inputs_sha256"]["ego_pose/000008.txt"] == file_sha256(poses / "000008.txt")
    assert set(rgb[:, 0]) == {0, 1, 2, 3, 5}
    np.testing.assert_allclose(route[-1], [15, 0, 0], atol=1e-7)
    np.testing.assert_allclose(checks[:, 0], [13, 14])


def test_malformed_keys_data_and_overwrite_fail_before_publication(tmp_path):
    path = tmp_path / "out"
    xyz = np.ones((5, 3))
    for key, points in [("../outside", xyz), ("abc", np.full((5, 3), np.nan))]:
        with pytest.raises(ValueError):
            build(path, key, None, points, xyz, None, None, {})
    assert not path.exists()
    path.mkdir()
    with pytest.raises(FileExistsError):
        build(path, "ok", None, xyz, xyz, None, None, {})
    assert not list(path.iterdir())


def test_registry_rejects_world_version_mismatch_even_on_mutating_routes(north, tmp_path):
    app = Application(north.engines, north.status, recordings=tmp_path)
    app.worlds["other"] = World("other", north.status, north.engines)
    with Server(("127.0.0.1", 0), app) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path, code=200, method="GET", payload=None):
            raw = json.dumps(payload).encode() if payload is not None else None
            target = f"http://127.0.0.1:{server.server_address[1]}" + path
            try:
                res = urlopen(Request(target, data=raw, method=method), timeout=10)
            except HTTPError as e:
                res = e
            with res:
                assert res.status == code
                if code != 204:
                    return json.load(res)

        try:
            assert request("/api/worlds")["default"] == "north"
            assert request("/api/road/profile?offset_m=4")["offsets_m"] == [4, 0, -4]
            for query in ("offset_m=nan", "path=bad", "offset_m=1", "offset_m=3&offset_m=4"):
                request("/api/road/profile?" + query, 400)
            request("/api/road/profile?world=north&version=stale", 409)
            assert request("/api/road/appearance-check") is None
            request("/api/road/appearance-check?view=0", 404)
            request("/api/road/appearance-check?view=-1", 400)
            request("/api/road/appearance-check?view=1&view=2", 400)
            inputs = "/api/experiments/inputs?world=north"
            request(inputs, 400, "POST", {"probe": "image"})
            request(inputs + "&version=stale", 409, "POST", {"probe": "image"})
            inputs += "&version=" + north.version
            request(inputs + "&provider=other", 400, "POST", {"probe": "image"})
            request(inputs, 400, "POST", {"probe": "caller:provider"})
            request(inputs, 400, "POST", {"probe": "scan", "path": "/tmp/other"})
            transfer = "/api/experiments/transfer?world=north"
            request(transfer, 400, "POST", {})
            request(transfer + "&version=stale", 409, "POST", {})
            transfer += "&version=" + north.version
            row = request(transfer, 200, "POST", {})
            assert row["outcome"] == "interrupted" and not request("/api/worlds")["recent"]
            recording = tmp_path / ("a" * 32)
            recording.mkdir()
            (recording / "manifest.json").write_text(
                json.dumps(dict(status="saved", road_id="north", world_version=north.version))
            )
            request("/api/recordings/" + recording.name + "/download?world=other", 409)
            request("/api/sessions?world=north&version=old", 409, "POST", {})
            request("/api/road/mesh.ply?world=unknown", 404)
            request("/api/status?world=other&world=north", 400)
            failed = request("/api/comparisons?world=north", 422, "POST", {"maneuver": {"offset_m": 3.5}})
            assert failed["schema"] == "roadworld.failed_comparison.v1"
            assert not request("/api/worlds")["recent"]
            snap = request("/api/sessions?world=north", 201, "POST", {"scenario": "solo"})
            sid = "/api/sessions/" + snap["session_id"]
            request(sid + "?world=other", 409)
            request(sid + "/advance?world=other", 409, "POST", {"steps": 1})
            request(sid + "?world=other", 409, "DELETE")
            assert request(sid)["tick"] == snap["tick"]
            request(sid + "?world=north", 204, "DELETE")
            assert not app.sessions
        finally:
            server.shutdown()
            thread.join(5)
