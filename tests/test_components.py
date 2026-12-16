from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
import pytest

from roadworld import camera, physx_adapter
from roadworld.protocol import PROTOCOL_VERSION, WORLD_FRAME_ID, VehicleControl
from roadworld.api import Application, Server
from roadworld.components import component_config
from roadworld.engines import open_engines
from test_runtime import RecordingPhysics


class TestPatternCamera:
    __test__ = False
    renderer_name = "fixture"
    checkpoint_format = "fixture"
    rasterize_mode = "fixture"

    def __init__(self, checkpoint, calibration, *, value=40):
        self.K = np.asarray(calibration["K"])
        self.width = calibration["width"]
        self.height = calibration["height"]
        self.extrinsic = calibration["ego_from_camera"]
        self.value = value

    def draw(self, ego, time, *, world_from_camera=None):
        shape = (self.height, self.width)
        pose = ego @ self.extrinsic if world_from_camera is None else world_from_camera
        return camera.CameraFrame(np.full((*shape, 3), self.value, dtype=np.uint8),
                                  np.full(shape, np.nan), np.ones(shape), pose, time)


def fixture_pattern_renderer(package, manifest, calibration, *, checkpoint=None, value=40):
    assert checkpoint is None
    return TestPatternCamera(None, calibration, value=value), {"asset_format": "test-pattern"}


def fixture_vehicle(vertices, triangles, spawn, yaw, *, actors, multiplier=1):
    assert vertices.shape == (3, 3) and triangles.tolist() == [[0, 1, 2]]
    assert spawn[0] == 0 and yaw == 0

    class ReferenceVehicle(RecordingPhysics):
        def step(self, control, dt):
            return super().step(replace(control, throttle=control.throttle * multiplier), dt)

    return ReferenceVehicle(actors)


def image_controller(*, throttle):
    last_sequence = 0

    def plan(observation):
        nonlocal last_sequence
        frame = observation["camera"]
        stamp = frame["stamp"]
        assert stamp["protocol_version"] == observation["protocol_version"] == PROTOCOL_VERSION
        assert stamp["run_id"] == observation["run_id"]
        assert stamp["sequence"] > last_sequence
        assert stamp["delivery_time_s"] <= observation["time_s"]
        assert frame["jpeg"].startswith(b"\xff\xd8")
        assert isinstance(observation["vehicle"]["bus"], dict)
        if observation["lidar"]:
            assert observation["lidar"]["delivery_time_s"] <= observation["time_s"]
        last_sequence = stamp["sequence"]
        return VehicleControl(throttle=throttle)

    return plan


def invalid_controller():
    return lambda observation: {"throttle": 2.0}


@pytest.fixture
def road(tmp_path, monkeypatch):
    monkeypatch.setattr(physx_adapter, "PhysXSimulator", fixture_vehicle)
    mesh = np.array([[0, 0, 0], [20, 0, 0], [0, 1, 0]])
    np.savez(tmp_path / "mesh.npz", vertices=mesh, triangles=[[0, 1, 2]])
    np.savez(tmp_path / "coverage.npz", x_m=[0., 20.], y_m=[-1., 1.],
             vertex_z_m=[[0., 0.], [0., 0.]], valid_cells=[[True]])
    np.savez(tmp_path / "lidar.npz", points=[[1., 0., 0.]], normals=[[0., 0., 1.]])
    identity = np.eye(4).tolist()
    rig = {"frame_timestamp_s": [0.], "world_from_gaussian": identity,
           "cameras": [{"id": "FRONT", "width": 96, "height": 64, "K": [[60, 0, 48], [0, 60, 32], [0, 0, 1]],
                        "ego_from_camera": identity}]}
    (tmp_path / "rig.json").write_text(json.dumps(rig))
    checkpoint = b"fixture asset"
    (tmp_path / "weights").write_bytes(checkpoint)
    manifest = {"schema_version": 1, "id": "flat", "source": "test", "calibration": "rig.json",
                "derived_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                                   for path in tmp_path.iterdir() if path.name != "weights"},
                "spawn": {"source_frame": 0, "x_m": 0, "y_m": 0, "yaw_rad": 0,
                          "road_z_m": 0, "recorded_ego_origin_z_m": 0.59},
                "contact": {"mesh": "mesh.npz", "coverage": "coverage.npz"},
                "lidar": {"surface": "lidar.npz", "unsupported_directions": "fixture"},
                "rgb": {"checkpoint": "weights", "checkpoint_sha256": sha256(checkpoint).hexdigest(),
                        "source_camera_id": "FRONT", "validity": "fixture"}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


@pytest.mark.parametrize(("role", "provider", "options"), [
    ("renderer", "fixture_pattern_renderer", {"value": 160}),
    ("simulator", "fixture_vehicle", {"multiplier": 2}),
    ("control_source", "image_controller", {"throttle": 0.35}),
    ("control_source", "external", {}),
])
def test_switch_one_component_from_config_via_http(road, role, provider, options):
    name = provider if provider == "external" else f"{__name__}:{provider}"
    config = road / "components.json"
    # Use the supported external renderer boundary for the test card. It is
    # not a gsplat implementation and must not enter a built-in camera family.
    components = {"renderer": {"provider": f"{__name__}:fixture_pattern_renderer"}}
    components[role] = {"provider": name, "options": options}
    config.write_text(json.dumps(components))
    engines, status = open_engines(road, None, None, None, 8, components=component_config(config))
    assert status["ready"], status["error"]
    assert status["camera"]["runtime"] == "gpu"
    assert status["camera"]["backend"] == "roadworld.gpu.external.v1"
    status_role = {"renderer": "camera", "simulator": "physics", "control_source": "control_source"}[role]
    assert status[status_role]["provider"] == name
    if role == "renderer":
        assert "checkpoint" not in status["camera"]

    with Server(("127.0.0.1", 0), Application(engines, status, recordings=road / "recordings")) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def request(path, payload=None):
            data = json.dumps(payload).encode() if payload is not None else None
            with urlopen(Request(base + path, data=data), timeout=5) as response:
                body = response.read()
                return body if response.headers.get_content_type() == "image/jpeg" else json.loads(body)

        try:
            first = request("/api/sessions", {"view": "cockpit", "synchronous_mode": True})
            path = f'/api/sessions/{first["session_id"]}'
            is_plugin_controller = provider == "image_controller"
            advance = {"run_id": first["run_id"]}

            if is_plugin_controller:
                with pytest.raises(HTTPError) as error:
                    request(path + "/advance", {**advance, "control": {"throttle": 0.8}})
                assert error.value.code == 409
            elif provider != "external":
                advance["control"] = {"throttle": 0.5}

            second = request(path + "/advance", {**advance, "expected_tick": 0})
            stamp = second["observations"]["camera"]
            assert second["protocol_version"] == stamp["protocol_version"] == PROTOCOL_VERSION
            assert second["frame_id"] == stamp["frame_id"] == WORLD_FRAME_ID
            assert stamp["session_id"] == first["session_id"] and stamp["run_id"] == first["run_id"]
            assert stamp["encoding"] == "jpeg" and stamp["pixel_format"] == "rgb8"
            assert stamp["sensor_id"].endswith(":cockpit")
            jpeg = request(stamp["url"])
            if provider == "external":
                # The separate client consumes a delivered observation before commanding the next tick.
                assert second["control"]["applied"]["throttle"] == 0.
                advance["control"] = {"throttle": 0.45}
            third = request(path + "/advance", {**advance, "expected_tick": 1})
            scan = request(third["observations"]["lidar"]["url"])
            assert scan["frame_id"] == stamp["frame_id"] and scan["run_id"] == stamp["run_id"]
            assert scan["encoding"] == "json" and scan["coordinate_units"] == "m"
            trace = request(path + "/trace")
            assert trace["protocol_version"] == PROTOCOL_VERSION
            assert trace["actuation"][-1]["request_tick"] in (0, 1)

            if role == "renderer":
                assert Image.open(BytesIO(jpeg)).getpixel((0, 0)) == (160, 160, 160)
            if role == "simulator":
                assert third["vehicle"]["position"][0] == pytest.approx(0.17)
                assert third["observations"]["camera"]["world_from_ego"][0][3] > 0.07
            if is_plugin_controller or provider == "external":
                assert third["control"]["applied"]["throttle"] == (0.35 if is_plugin_controller else 0.45)
                reset = request(path + "/reset", {"run_id": first["run_id"]})
                next_step = request(path + "/advance", {"run_id": reset["run_id"]})
                assert next_step["control"]["applied"]["throttle"] == 0.
                if is_plugin_controller:
                    assert request(path + "/advance", {})["control"]["applied"]["throttle"] == 0.35
        finally:
            server.shutdown()
            thread.join()


def test_controller_failure_does_not_advance_physics(road):
    from roadworld.runtime import Session

    engines, _ = open_engines(road, None, None, None, 8, components={
        "renderer": {"provider": f"{__name__}:fixture_pattern_renderer"},
        "control_source": {"provider": f"{__name__}:invalid_controller"},
    })
    session = Session(engines, "collision", synchronous_mode=True)
    try:
        initial = session.advance({})
        failed = session.advance({})
        assert failed["time_s"] == initial["time_s"]
        assert failed["status"]["terminal"] == "controller_failure"
    finally:
        session.close()


def test_invalid_factory_stops_startup(road):
    engines, status = open_engines(road, None, None, None, 8, components={
        "renderer": {"provider": "roadworld.components:DEFAULT_COMPONENTS"},
    })
    assert engines is None
    assert "is not callable" in status["camera"]["error"]
