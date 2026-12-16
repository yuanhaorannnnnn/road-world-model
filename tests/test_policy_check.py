"""The input check must survive wrong hypotheses and preserve forensic inputs."""

from dataclasses import replace
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, BadZipFile

import pytest

from roadworld import image_probe
from roadworld.engines import open_engines
from roadworld.policy_api import check_inputs
from roadworld.policy_check import (
    archive,
    collect,
    digest,
    encode,
    identity,
    observation_record,
    render,
    supply,
    summarize,
)
from roadworld.protocol import RequestError, VehicleControl
from roadworld.replay import _COMPARE
from roadworld.worlds import World
from tools.build_point_world import build
from tools.build_sample_world import sample
from tools.verify_policy import read, run, verify
from tools.verify_review import embedded_zip

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
PROBE = "roadworld.image_probe:controller"
CONFIG = {"control_source": {"provider": PROBE}}


@pytest.fixture(scope="module")
def road(tmp_path_factory):
    root = tmp_path_factory.mktemp("trial") / "hillside"
    build(root, "hillside", "Hill", *sample(), None, dict(dataset="generated", synthetic=True))
    engines, status = open_engines(root, None, None, 128, 12, components=CONFIG)
    assert engines is not None, status.get("error")
    return World("hillside", status, engines)


def exercise(road, factory=None, signals=True):
    engines = road.engines
    if factory:
        engines = replace(engines, controller_factory=factory)
    return collect(engines, identity(engines, CONFIG), signals_only=signals)


@pytest.fixture(scope="module")
def trial(road):
    return exercise(road)


def test_image_only_stimulus_observation_boundary_and_clock(trial):
    report, images, packets = trial
    raw = archive(*trial)
    assert verify(raw) == report
    conditions = report["summary"]["conditions"]
    assert report["summary"]["repeated"] and report["summary"]["complete"]
    assert conditions["black"] == conditions["both"]
    assert conditions["withheld"]["result"] == "same_commands"
    first = conditions["black"]
    assert first["result"] == "feedback_seen"
    assert (
        first["changed_input_s"],
        first["first_command_s"],
        first["effective_s"],
        first["first_pose_s"],
    ) == (0.05, 0.05, 0.08, 0.09)
    assert first["later_camera_delivery_s"] > first["first_pose_s"]
    assert first["later_scan_delivery_s"] > first["first_pose_s"]
    ref, changed = [report["runs"][k] for k in ("reference", "black")]
    obs = changed["observations"][0]
    assert obs["packet_sha256"] == ref["observations"][0]["packet_sha256"]
    assert obs["camera_sha256"] != obs["supplied_camera"] == report["black_sha256"]
    assert ref["commands"][0]["value"]["throttle"] > changed["commands"][0]["value"]["throttle"]
    for name, item in report["runs"].items():
        controller = image_probe.controller()
        for receipt, command in zip(item["observations"], item["commands"], strict=True):
            packet = json.loads(packets[receipt["packet_sha256"]])
            packet["camera"]["jpeg"] = images[packet["camera"].pop("jpeg_sha256")]
            signal = supply(packet, name, images[report["black_sha256"]], signals_only=True)
            assert controller(signal).as_dict() == command["value"]
            assert "world_from_front_actor" not in signal["camera"]["stamp"]
            assert "actor_visible_pixels" not in signal["camera"]["stamp"]
            assert "world_from_camera" not in signal["camera"]["stamp"]
            assert set(signal["vehicle"]) == {"bus"}
            if signal["lidar"]:
                assert "hit_actor_ids" not in signal["lidar"] and "points_world_m" not in signal["lidar"]
                assert len(signal["lidar"]["ranges_m"]) == report["beams"]


def test_provider_cannot_get_simulation_labels_through_restricted_argument(road):
    def truth():
        def step(obs):
            assert obs["camera"]["stamp"]["world_from_front_actor"]
            return VehicleControl()

        return step

    raw = archive(*exercise(road, truth))
    denied = verify(raw)
    assert all(r["terminal"] == "controller_failure" for r in denied["runs"].values())
    assert not denied["summary"]["complete"]
    assert set(c["result"] for c in denied["summary"]["conditions"].values()) == {"incomplete"}
    full = verify(archive(*exercise(road, truth, signals=False)))
    assert all(c["result"] == "same_commands" for c in full["summary"]["conditions"].values())


def test_inconsistent_controller_instances_refuse_attribution(road):
    values = iter((0.3, 0.4, 0.3, 0.3, 0.3))

    def inconsistent():
        value = next(values)
        return lambda _: VehicleControl(throttle=value)

    result = verify(archive(*exercise(road, inconsistent)))
    assert result["summary"]["complete"] and not result["summary"]["repeated"]
    assert set(c["result"] for c in result["summary"]["conditions"].values()) == {"unstable"}


@pytest.mark.parametrize(
    "field",
    [
        "timing",
        "missing",
        "pose",
        "camera",
        "extrinsics",
        "intrinsics",
        "scan",
        "ray",
        "profile",
        "body",
        "intervention",
        "summary",
        "archive",
        "clock",
        "command",
    ],
)
def test_altered_record_fails_after_rehashing(trial, field):
    report, images, packets = deepcopy(trial)
    runs = report["runs"]
    r = runs["black"]
    if field == "timing":
        r["commands"][0]["effective_time_s"] += 0.01
    if field == "command":
        del r["commands"][0]["value"]["brake"]
    if field == "missing":
        del r["commands"][-2:]
        r["terminal"] = "controller_failure"
    if field == "pose":
        r["poses"][15]["vehicle"]["position"][1] += 1
    if field in ("camera", "extrinsics", "intrinsics", "scan", "ray", "profile", "body", "clock"):
        previous = r["observations"][1]["packet_sha256"]
        packet = json.loads(packets.pop(previous))
        if field == "camera":
            packet["camera"]["stamp"]["world_from_front_actor"][1][3] += 1
        if field == "intrinsics":
            packet["camera"]["stamp"]["K"][0][0] += 1
        if field == "extrinsics":
            packet["camera"]["stamp"]["world_from_camera"][1][3] += 1
        if field == "scan":
            packet["lidar"]["beam_times_s"][5] += 1
        if field == "ray":
            hit = packet["lidar"]["status"].index("hit")
            packet["lidar"]["points_world_m"][hit][0] += 1
        if field == "profile":
            packet["lidar"]["elevation_rad"][4] += 0.1
        if field == "body":
            packet["vehicle"]["orientation"][0] += 1
        if field == "clock":
            packet["camera"]["stamp"]["delivery_time_s"] += 0.01
        packets[digest(encode(packet))] = encode(packet)
        for key, branch in runs.items():
            if branch["observations"][1]["packet_sha256"] == previous:
                branch["observations"][1] = observation_record(packet, report["black_sha256"], key, True)
    if field == "intervention":
        r["observations"][0]["supplied_packet_sha256"] = r["observations"][0]["packet_sha256"]
    if field == "archive":
        images[report["black_sha256"]] = b"\0"
    report["summary"] = summarize(runs)
    if field == "summary":
        report["summary"]["conditions"]["black"]["first_pose_s"] = 0.0
    with pytest.raises(ValueError):
        verify(archive(report, images, packets))


def test_reading_archive_never_imports_declared_provider(trial, tmp_path, monkeypatch):
    import importlib

    report, images, packets = deepcopy(trial)
    report["name"] = "untrusted:provider"
    data = archive(report, images, packets)
    page = tmp_path / "demo.html"
    page.write_bytes(render(WEB, data))

    def forbidden(*a, **kw):
        raise AssertionError("report triggered an import")

    monkeypatch.setattr(importlib, "import_module", forbidden)
    assert read(page, True) == (data, report)
    page.write_bytes(page.read_bytes() + b"<!--extra-->")
    assert read(page)[0] == data
    with pytest.raises(ValueError, match="viewer"):
        read(page, True)
    with pytest.raises((ValueError, BadZipFile)):
        verify(data[:-50])
    with ZipFile(BytesIO(data)) as z:
        assert set(z.namelist()) == {"index.json", "policy.json", "inputs.zip", "pictures.bin"}


def test_builtin_picker_never_invokes_an_active_controller_or_external_configuration(road, trial, tmp_path):
    def unexpected():
        raise AssertionError("an active provider leaked into this experiment")

    other = World(
        road.key,
        road.status,
        replace(road.engines, controller="elsewhere:run", controller_factory=unexpected),
    )
    for bad in (
        {},
        {"probe": "elsewhere:run"},
        {"probe": "image", "controller": PROBE},
        {"probe": []},
        {"probe": "scan", "signals_only": False},
    ):
        with pytest.raises(RequestError):
            check_inputs(other, bad, WEB)
    with _COMPARE:
        with pytest.raises(RequestError) as busy:
            check_inputs(other, {"probe": "image"}, WEB)
        assert busy.value.status == 409
    page = check_inputs(other, {"probe": "image"}, WEB)
    assert embedded_zip(page) == archive(*trial)
    assert other.engines.controller_factory is unexpected
    config = tmp_path / "provider.json"
    config.write_text(json.dumps({**CONFIG, "renderer": {"provider": "points"}}))
    with pytest.raises(ValueError, match="controller-only"):
        run(road.package, config)


def test_comparison_isolates_build_from_actual_callback_and_motion_differences(trial):
    from tools.verify_policy import difference

    original = trial[0]
    newer = deepcopy(original)
    newer["identity"]["physx_sha256"] = "1" * 64
    change = difference(original, newer)
    assert change["identity_only"] and change["identity"] == ["physx_sha256"] and change["cases"] == {}
    case = newer["runs"]["reference"]
    case["observations"][2]["packet_sha256"] = "2" * 64
    case["observations"][4]["supplied_packet_sha256"] = "3" * 64
    case["observations"][5]["supplied_camera"] = "4" * 64
    case["commands"][6]["value"]["brake"] = 1.0
    case["poses"][69]["vehicle"]["position"][0] += 0.01
    change = difference(original, newer)
    assert not change["identity_only"]
    assert change["sections"] == ["identity", "runs"]
    times = change["cases"]["reference"]["first"]
    assert times["packet_sha256"]["index"] == 2 and times["supplied_packet_sha256"]["index"] == 4
    assert times["supplied_camera"]["index"] == 5
    assert times["command"]["previous_s"] == 0.65 and times["applied"]["current_s"] == 0.68
    assert times["pose"]["current_s"] == 0.69
    assert "supplied_scan" not in times


def test_comparison_keeps_missing_suffix_unknown(trial):
    from tools.verify_policy import difference

    original = trial[0]
    newer = deepcopy(original)
    removed = newer["runs"]["reference"]["observations"].pop()
    times = difference(original, newer)["cases"]["reference"]["first"]
    assert times["packet_sha256"]["previous_s"] == removed["time_s"]
    assert times["packet_sha256"]["current_s"] is None


def test_source_inventory_is_scoped_and_archives_remain_readable(trial):
    from roadworld.policy_check import policy_sources

    doc, images, packets = trial
    old = deepcopy(doc)
    identity = old["identity"]
    assert identity["source_inventory"] == 3
    assert doc["camera"]["backend"] == "roadworld.gpu.oriented-discs.v1"
    for item in ("binary_sha256", "source_sha256", "backend", "gpu", "cuda_toolkit"):
        invalid = deepcopy(doc)
        del invalid["camera"][item]
        with pytest.raises(ValueError, match="incomplete GPU"):
            verify(archive(invalid, images, packets))
    for rev in (1, 2):
        identity["source_inventory"] = rev
        identity["code_sha256"] = {
            k: digest((ROOT / "roadworld" / k).read_bytes()) for k in policy_sources("points", revision=rev)
        }
        if rev == 1:
            del identity["source_inventory"]
        # An archive must not shed the native implementation's identity.
        with pytest.raises(ValueError, match="GPU evidence"):
            verify(archive(old, images, packets))
        camera = old["camera"]
        old["camera"] = {k: camera[k] for k in ("provider", "width", "height", "asset_sha256")}
        assert verify(archive(old, images, packets)) == old
        old["camera"] = camera
    incomplete = deepcopy(doc)
    del incomplete["identity"]["code_sha256"]["beam_motion.py"]
    with pytest.raises(ValueError):
        verify(archive(incomplete, images, packets))
    assert "scenery/light.py" in policy_sources("scenery")
    with pytest.raises(ValueError):
        policy_sources("scenery", revision=1)


def test_district_sensor_sources_and_asset_are_both_bound(trial):
    # Exercise the archive's structural checks without depending on the
    # city package. A separate integration run captures actual district data.
    from roadworld.policy_check import policy_sources

    assert {"gpu/driver.py", "gpu/district.py", "gpu/stream.py", "gpu/surfaces.py",
            "gpu/camera.py", "gpu/vehicles.py"} <= set(policy_sources("district"))
    sources = policy_sources("district", revision=2)
    assert {"district/camera.py", "district/raster.py", "district/filaments.py",
            "district/sampling.py", "district/package.py", "district/lod.py"} <= set(sources)
    with pytest.raises(ValueError):
        policy_sources("district", revision=1)
    ref, images, packets = trial
    doc = deepcopy(ref)
    doc["identity"]["source_inventory"] = 2
    doc["camera"] = {k: doc["camera"][k] for k in ("width", "height")}
    doc["camera"].update(provider="district", backend="roadworld.district.cpu.v2",
                         asset_sha256=digest(b"index"))
    doc["identity"]["code_sha256"] = {
        k: digest((ROOT / "roadworld" / k).read_bytes()) for k in sources
    }
    assert verify(archive(doc, images, packets)) == doc
    for field in ("backend", "asset_sha256"):
        incomplete = deepcopy(doc)
        del incomplete["camera"][field]
        with pytest.raises(ValueError, match="incomplete district camera"):
            verify(archive(incomplete, images, packets))
    del doc["identity"]["code_sha256"]["district/filaments.py"]
    with pytest.raises(ValueError, match="incomplete code"):
        verify(archive(doc, images, packets))
