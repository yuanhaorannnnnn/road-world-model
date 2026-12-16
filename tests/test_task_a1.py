"""Offline reference adapter only for tests. Production keeps its mandatory GPU camera."""

from contextlib import contextmanager
from dataclasses import replace
import json
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest

from roadworld.api import Application, Handler
from roadworld.composite import render_vehicles
from roadworld.engines import open_engines
from roadworld.gpu import camera, driver
from roadworld.model_hub import ModelHub, endpoint, verdict
from roadworld.protocol import RequestError
from tools.build_point_world import build
from tools.build_sample_world import sample


class ReferenceCamera:
    def __init__(self, provider, source, config, status):
        assert provider == "points"
        self.source = source
        self.width, self.height = source.width, source.height
        self.K, self.ego_from_camera = source.K, source.ego_from_camera
        self.status = dict(status, runtime="cpu-test-only")

    def expose(self, ego, time, override, instances, readout, appearances):
        raw = self.source.draw(ego, time, world_from_camera=override)
        rgb, z, ids = render_vehicles(raw.rgb, raw.depth_z_m, raw.world_from_camera, self.K, instances)
        if readout:
            readout.observe(raw, self.K, rgb, ids, z)
        counts, boxes = {}, {}
        for v in instances:
            y, x = np.nonzero(ids == v.actor_id)
            counts[str(v.actor_id)] = len(x)
            if len(x):
                boxes[str(v.actor_id)] = tuple(map(int, (x.min(), y.min(), x.max() + 1, y.max() + 1)))
        return camera.Picture(replace(raw, rgb=rgb).jpeg(), raw.world_from_camera, counts, boxes, {}, {})


def reference(monkeypatch):
    monkeypatch.setattr(driver, "require_visible", lambda: None)
    monkeypatch.setattr(camera, "Camera", ReferenceCamera)


@pytest.fixture
def package(monkeypatch, tmp_path):
    reference(monkeypatch)
    root = tmp_path / "test-range"
    build(root, "test-range", "Hill", *sample(), None, dict(dataset="generated", synthetic=True))
    return root


@contextmanager
def serve(package, **kwargs):
    engines, status = open_engines(package, None, None, 128, 60)
    assert engines, status.get("error")
    app = Application(engines, status, **kwargs)
    server = SimpleNamespace(app=app, server_address=("127.0.0.1", 8080))

    def fetch(path, data=None):
        method = "GET" if data is None else "POST"
        body = json.dumps(data).encode() if data is not None else b""
        headers = (
            f"{method} /api/{path} HTTP/1.0\r\nHost: 127.0.0.1:8080\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        )
        output = BytesIO()
        conn = SimpleNamespace(makefile=lambda *_: BytesIO(headers.encode() + body), sendall=output.write)
        Handler(conn, ("127.0.0.1", 10000), server)
        head, raw = output.getvalue().split(b"\r\n\r\n", 1)
        status = int(head.split()[1])
        if status >= 400:
            raise HTTPError(path, status, raw.decode(), {}, None)
        return raw if b"application/zip" in head else json.loads(raw)

    try:
        yield app, fetch
    finally:
        app.close()


def test_registration_and_pins(package):
    with serve(package) as (app, fetch):
        body = dict(id="v1", name="image", version="1", plugin="image", kind="python_plugin")
        data = fetch("models/register", body)
        assert data["sensors"] == ["camera"]
        for invalid in (
            body,
            dict(body, id="bad", plugin="os:system"),
            dict(body, id="bad", code="x"),
            dict(
                id="web",
                name="ext",
                version="1",
                kind="http_external",
                endpoint="http://127.0.0.1:8000/policy",
            ),
        ):
            with pytest.raises(HTTPError):
                fetch("models/register", invalid)
        with pytest.raises(HTTPError) as err:
            fetch("sessions", dict(model_id="v1", model_sha256="old"))
        assert err.value.code == 409
        assert fetch("sessions", dict(model_id="v1", model_sha256=data["sha256"]))["session_id"]
        assert app.engines.controller == "manual"


def test_endpoint():
    for url in ("http://localhost:80/", "https://127.0.0.1:1/a", "http://127.0.0.1:8080@other/x"):
        with pytest.raises(ValueError):
            endpoint(url)
    hub = ModelHub(["http://127.0.0.1:9000/step"])
    with pytest.raises(RequestError):
        hub.register(
            dict(
                id="h", name="h", version="2", kind="http_external", endpoint="http://127.0.0.1:9000/other"
            )
        )


def probes(app, fetch):
    results = {}
    for model in fetch("models")["models"]:
        if model["kind"] == "human":
            continue
        body = dict(
            model_id=model["id"],
            sha256=model["sha256"],
            world_id=app.primary.key,
            world_version=app.primary.version,
        )
        results[model["id"]] = fetch("models/probe", body)
    for item in fetch("models")["models"]:
        if item["id"] in results:
            assert results[item["id"]] == item["last_probe"]
    return results


def test_signal_path(package):
    with serve(package) as pair:
        results = probes(*pair)
        assert results["ego-only"]["verdict"] == "shortcut_suspected"
        assert results["image"]["verdict"] == "sensor_response"
        assert results["image"]["summary"]["conditions"]["withheld"]["result"] == "same_commands"
        assert results["scan"]["verdict"] == "sensor_response"
        assert verdict(dict(results["scan"]["summary"], repeated=False)) == "inconclusive"


def recipe(app):
    return dict(
        schema="roadworld.synth-recipe.v1",
        world_id=app.primary.key,
        world_version=app.primary.version,
        split="blind",
        cameras=["front", "observer"],
        frames_per_variant=3,
        max_samples=6,
        dimensions=dict(offset_m=[0, 0.6], width=[128], fps=[10]),
    )


def wait(fetch, key):
    import time

    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        job = fetch("synthesize/jobs/" + key)
        if job["status"] in ("completed", "cancelled", "failed"):
            return job
        time.sleep(0.02)
    raise TimeoutError(key)


def compare(fetch, r, root, package):
    from zipfile import ZipFile
    from tools.synthesize_batch import main
    from roadworld.synthesize import verify

    key = fetch("synthesize/jobs", r)["id"]
    job = wait(fetch, key)
    assert job["status"] == "completed", job
    assert job["preview"]["camera"]["boxes"] and job["preview"]["jpeg_base64"]
    assert fetch("synthesize/jobs")["jobs"][0]["id"] == key
    api = root / "http"
    cli = root / "cli"
    with ZipFile(BytesIO(fetch(job["download"][5:]))) as archive:
        archive.extractall(api)
    recipe_file = root / "recipe.json"
    recipe_file.write_text(json.dumps(r))
    main(
        [
            "--recipe",
            str(recipe_file),
            "--library",
            str(package.parent),
            "--appearance",
            str(root / "empty"),
            "--out",
            str(cli),
        ]
    )
    reports = []
    for folder in (api, cli):
        main(["--verify", str(folder)])
        reports.append(json.loads((folder / "manifest.json").read_text()))
    assert reports[0]["frames"] == reports[1]["frames"]
    assert reports[0]["builds"] == reports[1]["builds"]
    assert reports[0]["variants"] == reports[1]["variants"]
    assert verify(api) == verify(cli)
    return reports


def test_round_trip(package, tmp_path):
    from roadworld.synthesize import verify

    with serve(package) as (app, fetch):
        r = recipe(app)
        results = compare(fetch, r, tmp_path, package)
        assert results[0]["samples"] == 6
        frame = tmp_path / "cli/v0000-f00001"
        labels = json.loads((frame / "labels.json").read_text())
        assert len(labels["history"]) == len(labels["future"]) == 1
        assert labels["cameras"]["front"]["boxes"][1]["visible_pixels"] > 0
        assert labels["cameras"]["observer"]["boxes"][0]["visible_pixels"] > 0
        observer = labels["cameras"]["observer"]
        assert observer["boxes"][0]["visible_xyxy"][3] < observer["height"]
        (frame / "front/source.png").write_bytes(b"changed")
        with pytest.raises(ValueError, match="checksum"):
            verify(tmp_path / "cli")


def test_gates_and_cancellation(package, monkeypatch):
    from threading import Event
    from roadworld import synthesize_api

    with serve(package) as (app, fetch):
        r = recipe(app)
        for bad in (
            dict(r, max_samples=1),
            dict(r, split="custom"),
            dict(r, world_version="a" * 64),
            dict(r, cameras=["../"]),
            dict(r, dimensions=dict(fps=[11])),
        ):
            with pytest.raises(HTTPError):
                fetch("synthesize/jobs", bad)
        job = wait(fetch, fetch("synthesize/jobs", dict(r, min_support=1, low_support="filter"))["id"])
        assert job["filtered"] == 6 and job["frames"] == 0
        entered, release = Event(), Event()
        original = synthesize_api.generate

        def hold(*args, **kwargs):
            entered.set()
            assert release.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(synthesize_api, "generate", hold)
        a = fetch("synthesize/jobs", r)["id"]
        assert entered.wait(5)
        b = fetch("synthesize/jobs", r)["id"]
        for ident in (a, b):
            fetch(f"synthesize/jobs/{ident}/cancel", {})
        release.set()
        for ident in (a, b):
            assert wait(fetch, ident)["status"] == "cancelled"
            with pytest.raises(HTTPError):
                fetch(f"synthesize/jobs/{ident}/download")


def test_scenarios(package, tmp_path):
    from roadworld.synthesize import generate, verify
    from roadworld.worlds import read_package

    world = read_package(package, None)
    with serve(package) as (app, fetch):
        r = recipe(app)
        x, y, _ = app.engines.spawn
        doc = dict(
            schema="roadworld.traffic.v1",
            duration_s=3,
            ego=dict(x_m=x, y_m=y, yaw_rad=app.engines.yaw),
            actors=[
                dict(id=i, pose=dict(x_m=x + side, y_m=y + 10, yaw_rad=app.engines.yaw))
                for i, side in ((3, -2), (4, 2))
            ],
        )
        for spec in (
            dict(scenario="traffic", traffic=doc),
            dict(
                scenario="cutin",
                dimensions=dict(width=[128], cutin_offset_m=[-3, 3], traffic_speed_mps=[2], yaw_deg=[2]),
            ),
            dict(scenario="solo", path="route", dimensions=dict(width=[128], exposure_ev=[-1, 1])),
        ):
            path = tmp_path / spec["scenario"]
            result = generate(dict(r, **spec), {world.key: world}, path)
            assert verify(path)["frames"] == result["samples"]
        labels = json.loads((tmp_path / "traffic/v0000-f00000/labels.json").read_text())
        assert [item["track_id"] for item in labels["boxes"]] == [2, 3, 4]


def test_vehicle2_and_projection():
    from tools.audit_physics_visual import run, silhouette

    for name in ("brake", "curb", "ramp", "pass"):
        report = run(name)
        assert max(report["peaks"]["coupled"].values()) < 1e-8
        assert min(report["peaks"]["planar"].values()) > 1
        assert 0 < report["silhouette"]["ego"]["mean_iou"] < 1
        if name == "curb":
            assert any(r["curb_contact"] for r in report["samples"])
        if name == "pass":
            pos = [r["relative_x_m"] for r in report["samples"]]
            assert min(pos) < 0 < max(pos)
    assert silhouette(np.zeros((4, 4), bool), np.empty((0, 2))) is None


def test_per_beam_and_mounted_camera(package):
    from scipy.spatial.transform import Rotation
    from roadworld.runtime import Session
    from roadworld.lidar import LidarConfig

    engines, status = open_engines(package, None, None, 128, 60)
    session = Session(engines, "solo", "cockpit", sensors=False)
    try:
        session.advance(dict(steps=24, control=dict(throttle=0.6, steering_rad=0.15)))
        pose = session._pose_at(1.2)
        assert abs(pose[2, 0]) + abs(pose[2, 1]) > 1e-4
        _, meta = session._run_camera(1180, 1200)
        np.testing.assert_allclose(meta["world_from_ego"], session._pose_at(1.19))
        initial = engines.inspect_camera()
        origin = session.journal["physics_samples"][0]["vehicle"]
        start = np.eye(4)
        start[:3, :3] = Rotation.from_quat(origin["orientation"]).as_matrix()
        start[:3, 3] = origin["position"]
        np.testing.assert_allclose(
            meta["world_from_camera"], session._pose_at(1.19) @ np.linalg.inv(start) @ initial, atol=1e-5
        )
        scan = session._acquire_lidar(1100, 1200)[0].scan
        mount = LidarConfig.preview(60).T_body_sensor
        expected = np.stack([session._pose_at(t) @ mount for t in scan.beam_times_s])
        np.testing.assert_allclose(scan.origins_world_m, expected[:, :3, 3], atol=1e-10)
        a, e = scan.azimuth_rad, scan.elevation_rad
        rays = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], axis=1)
        np.testing.assert_allclose(
            scan.directions_world, np.einsum("nij,nj->ni", expected[:, :3, :3], rays), atol=1e-10
        )
    finally:
        session.close()


def test_external_policy_wire_guard(monkeypatch):
    from roadworld import model_hub

    class Local:
        status = 200

        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("127.0.0.1", 8123, 0.1)

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/step")
            data = json.loads(body)
            assert data["version"] == "v3"
            obs = data["observation"]
            assert obs["camera"] == dict(stamp={}, jpeg_base64="YWJj")
            assert obs["vehicle"] == dict(bus=dict(speed_mps=1))

        def getresponse(self):
            return self

        def read(self, n):
            return b'{"version":"v3","control":{"throttle":0.2}}'

        def close(self):
            pass

    monkeypatch.setattr(model_hub, "HTTPConnection", Local)
    url = "http://127.0.0.1:8123/step"
    hub = ModelHub([url])
    record = hub.register(
        dict(id="http", name="external", version="v3", kind="http_external", endpoint=url, timeout_ms=100)
    )
    planner = hub.entries[record["id"]][1]()
    packet = dict(
        vehicle=dict(bus=dict(speed_mps=1), position=[1, 2, 3]),
        camera=dict(jpeg=b"abc", stamp={"truth": 1}),
        lidar=None,
    )
    assert planner(packet).throttle == 0.2
    Local.status = 302
    with pytest.raises(ValueError):
        planner(packet)


def test_sources_and_rotated_mount():
    from roadworld.synthesize import Readout, provenance

    lens = Readout("left")
    angle = lens.pose(np.eye(4))
    np.testing.assert_allclose(angle[:3, 2], [-1, 0, 0], atol=1e-10)
    lens.frame = SimpleNamespace(
        ray_source=np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 2]], np.uint8),
        fill=np.array([[0] * 9 + [255, 0]], np.uint8),
        blend=np.zeros((1, 11), np.uint8),
    )
    lens.ids = np.array([[0] * 10 + [2]])
    assert provenance(lens, "layered").tolist() == [[0, 1, 2, 0, 1, 2, 3, 3, 2, 3, 4]]


def test_invalid_inputs(package):
    with serve(package) as (app, fetch):
        for body in ({}, [], dict(recipe(app), dimensions={"width": [True]})):
            with pytest.raises(HTTPError) as err:
                fetch("synthesize/jobs", body)
            assert err.value.code == 400
        with pytest.raises(HTTPError) as err:
            fetch("models/probe", dict(world_id=app.primary.key, world_version="0" * 64))
        assert err.value.code == 409
