"""A2 tests use the A1 CPU camera only as an explicit test double."""
from base64 import b64decode, b64encode
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic, perf_counter, sleep
from types import SimpleNamespace
from urllib.error import HTTPError
from zipfile import ZipFile

from PIL import Image
import pytest

from test_task_a1 import serve
from roadworld import eval_matrix_api, model_hub
from roadworld.api import Handler
from roadworld.engines import open_engines
from roadworld.eval_matrix import generate, grid, trial
from roadworld.eval_evidence import verify
from roadworld.policy_check import supply
from roadworld.protocol import RequestError
from roadworld.worlds import read_package
from tools.evaluate_matrix import main

pytest_plugins = ["test_task_a1"]

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(
    os.getenv(
        "ROADWORLD_MODELS",
        (ROOT.parents[1] if ROOT.parent.name == ".worktrees" else ROOT) / ".artifacts/models",
    )
)


def spec(world, hub, keys=("image", "ego-only")):
    def model(key):
        return dict(id=key, sha256=hub.entries[key][0]["sha256"])

    return dict(
        schema="roadworld.eval-matrix.v1",
        width=128,
        lidar_steps=60,
        worlds=[dict(id=world.key, version=world.version)],
        scenarios=[dict(id="stationary", scenario="collision", duration_s=0.3, path="heading", offset_m=0)],
        models=list(map(model, keys)),
    )


def wait(fetch, key):
    end = monotonic() + 90
    while monotonic() < end:
        job = fetch("evaluate/jobs/" + key)
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        sleep(0.02)
    raise TimeoutError(key)


def request(handler, server, path, method="GET", body=b"", headers=None, client="127.0.0.1"):
    raw = f"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{server.server_port}\r\nContent-Length: {len(body)}\r\n"
    raw += "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items()) + "\r\n"
    stream = BytesIO()
    conn = SimpleNamespace(makefile=lambda *_: BytesIO(raw.encode() + body), sendall=stream.write)
    handler(conn, (client, 9999), server)
    head, data = stream.getvalue().split(b"\r\n\r\n", 1)
    return int(head.split()[1]), data


def test_roundtrip(package, tmp_path):
    with serve(package) as (app, fetch):
        r = spec(app.primary, app.models)
        r["scenarios"].append(dict(r["scenarios"][0], id="outside", offset_m=12))
        server = SimpleNamespace(app=app, server_address=("127.0.0.1", 8080), server_port=8080)
        assert request(Handler, server, "/api/evaluate/jobs", client="10.0.0.1")[0] == 403
        job = wait(fetch, fetch("evaluate/jobs", r)["id"])
        assert job["status"] == "completed", job
        assert job["counts"] == dict(completed=2, unsupported=2, interrupted=0)
        assert job["completed"] == job["total"] == 4
        assert fetch("evaluate/jobs")["jobs"] == [job]
        pair = job["divergences"][0]
        assert pair["first_command_diff_s"] == 0.05 and pair["actuation_s"] == 0.08
        assert pair["first_motion_diff_s"] == 0.09
        assert pair["first_input_diff_s"] == 0.15 and "bus" in pair["input_channels"]
        assert pair["thumbnails"]["a"] == pair["thumbnails"]["b"]
        assert not job["divergences"][-1]["comparable"]
        archive = tmp_path / "api.zip"
        archive.write_bytes(fetch(job["download"][5:]))
        code, page = request(Handler, server, job["report"])
        assert code == 200 and b"data:image/jpeg;base64," in page
        with ZipFile(archive) as z:
            assert z.read("report.html") == page
            assert z.read("pairs/p0000-a.jpg") == b64decode(pair["thumbnails"]["a"])
        recipe = tmp_path / "spec.json"
        recipe.write_text(json.dumps(r))
        out = tmp_path / "cli"
        main(["--spec", str(recipe), "--out", str(out), "--library", str(package.parent)])
        main(["--verify", str(archive)])
        assert verify(archive) == verify(out)
        html = out / "report.html"
        assert verify(html)["manifest_sha256"] == job["manifest_sha256"]
        trace = out / "traces/c0000.json"
        data = json.loads(trace.read_bytes())
        data["first"]["samples"][0]["speed_mps"] = 42
        trace.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            verify(out)
        html.write_bytes(page.replace(b"Roadworld", b"changed"))
        with pytest.raises(ValueError):
            verify(html)


def test_queue(package, monkeypatch):
    entered, release = Event(), Event()
    run = eval_matrix_api.generate

    def hold(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return run(*args, **kwargs)

    monkeypatch.setattr(eval_matrix_api, "generate", hold)
    with serve(package) as (app, fetch):
        r = spec(app.primary, app.models)
        for bad in (
            dict(r, models=[]),
            dict(r, models=r["models"] * 2),
            dict(r, worlds=[dict(r["worlds"][0], version="0" * 64)]),
            dict(r, models=[dict(id="image", sha256="0" * 64)]),
            dict(r, endpoint="http://localhost"),
            dict(r, width=True),
        ):
            with pytest.raises(HTTPError):
                fetch("evaluate/jobs", bad)
        try:
            ids = [fetch("evaluate/jobs", r)["id"] for _ in range(8)]
            assert entered.wait(5)
            with pytest.raises(HTTPError) as err:
                fetch("evaluate/jobs", r)
            assert err.value.code == 429
            for key in ids:
                fetch(f"evaluate/jobs/{key}/cancel", {})
        finally:
            release.set()
        for key in ids:
            assert wait(fetch, key)["status"] == "cancelled"
            with pytest.raises(HTTPError):
                fetch(f"evaluate/jobs/{key}/download")


def test_unstable_and_interrupted(package, monkeypatch, tmp_path):
    world = read_package(package, None)
    hub = model_hub.ModelHub()
    counter = iter([0.3, 0.4])

    def unstable():
        value = next(counter)
        return lambda packet: dict(throttle=value)

    def broken():
        return lambda packet: dict(throttle=-1)

    for k, factory in (("image", unstable), ("scan", broken)):
        monkeypatch.setitem(hub.entries, k, (hub.entries[k][0], factory))
    r = spec(world, hub, ("image", "scan", "human", "ego-only"))
    out = tmp_path / "out"
    result = generate(r, {world.key: world}, hub, out)
    assert result["counts"] == dict(completed=1, interrupted=2, unsupported=1)
    assert [c["reason"] for c in result["cells"][:2]] == ["unstable_replay", "controller_failure"]
    assert result["cells"][1]["elapsed_s"] == 0.05
    assert not any(pair["comparable"] for pair in result["divergences"])
    assert verify(out)["counts"] == result["counts"]


def variants():
    return [
        dict(
            id=name,
            scenario="cutin",
            path="heading",
            offset_m=0,
            duration_s=1.0,
            maneuver=dict(trigger_s=t, distance_m=9, speed_mps=2, change_s=1.0, offset_m=3.0),
        )
        for name, t in (("late", 0.7), ("early", 0.2))
    ]


def test_counterfactual(package, tmp_path):
    world = read_package(package, None)
    hub = model_hub.ModelHub()
    r = spec(world, hub, ("image",))
    r["scenarios"] = variants()
    result = generate(r, {world.key: world}, hub, tmp_path / "out")
    assert [c["trigger_s"] for c in result["cells"]] == [0.7, 0.2]
    (pair,) = result["divergences"]
    assert pair["kind"] == "scenario" and 0.2 < pair["first_input_diff_s"] < 0.7
    assert pair["thumbnails"] and pair["comparable"]
    with pytest.raises(RequestError):
        grid(dict(r, scenarios=[dict(variants()[0], maneuver=dict(trigger_s=0.507))]))


def signals(package, duration_s=0.4):
    engine, status = open_engines(package, None, None, 256, 120)
    assert engine, status.get("error")
    packets = []

    def record(obs):
        packets.append(obs)
        return dict(throttle=0.45)

    trial(
        replace(engine, controller="external", controller_factory=lambda: record),
        dict(scenario="collision", duration_s=duration_s),
        lambda: False,
    )
    return packets


def wire(obs):
    data = dict(obs)
    camera = dict(obs["camera"])
    camera["jpeg_base64"] = b64encode(camera.pop("jpeg")).decode()
    data["camera"] = camera
    return data


def policies():
    if not MODELS.is_dir():
        pytest.skip("set ROADWORLD_MODELS to the local weight directory")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("timm")
    from tools.adapters.openpilot_policy import OpenPilotPolicy
    from tools.adapters.tfv5_policy import TFv5Policy

    return {
        "op10": OpenPilotPolicy(MODELS / "openpilot/v0.10.0"),
        "op11": OpenPilotPolicy(MODELS / "openpilot/v0.11.0"),
        "tfv5": TFv5Policy(MODELS / "tfv5"),
    }


def intervene(models, packets):
    obs = packets[-1]
    assert obs["lidar"] and "hit" in obs["lidar"]["status"]
    black = BytesIO()
    with Image.open(BytesIO(obs["camera"]["jpeg"])) as image:
        Image.new("RGB", image.size).save(black, "JPEG")
    results = {}
    for key, p in models.items():

        def run(case):
            return p.step(wire(supply(obs, case, black.getvalue(), signals_only=True)))

        base = run("reference")
        elapsed = []
        for _ in range(5):
            start = perf_counter()
            assert run("reference") == base
            elapsed.append((perf_counter() - start) * 1000)
        dark = run("black")
        withheld = run("withheld")
        assert base != dark
        assert (base != withheld) == (key == "tfv5")
        results[key] = dict(
            base=base, black=dark, withheld=withheld, median_ms=sorted(elapsed)[2], samples_ms=elapsed
        )
        if key != "tfv5":
            assert p.plan.shape == (33, 15)
            first = p.step(wire(packets[0]), session_id="a")
            p.step(wire(packets[2]), session_id="a")
            assert p.features_buffer[0, -2].any()
            assert p.step(wire(packets[0]), session_id="a") == first
            assert not p.features_buffer[0, :-1].any()
            assert p.step(wire(packets[2]), session_id="b") == p.step(wire(packets[2]), session_id="c")
            assert not p.features_buffer[0, :-1].any()
    assert results["op10"]["base"] != results["op11"]["base"]
    return results


def loopback(monkeypatch, models):
    from tools.adapters.common import handler

    versions = {"op10": "v0.10.0", "op11": "v0.11.0", "tfv5": "all_towns-0030"}
    ports = {8100 + i: handler(policy, versions[key]) for i, (key, policy) in enumerate(models.items())}

    class Transport:
        def __init__(self, host, port, timeout):
            self.port = port

        def request(self, method, path, body, headers):
            packet = json.loads(body)["observation"]
            assert set(packet) == {"time_s", "tick", "protocol_version", "camera", "vehicle", "lidar"}
            assert set(packet["vehicle"]) == {"bus"}
            assert "world_from_camera" not in packet["camera"]["stamp"]
            assert "X-Roadworld-Stream" in headers
            self.status, self.raw = request(
                ports[self.port], SimpleNamespace(server_port=self.port), path, method, body, headers
            )

        def getresponse(self):
            return self

        def read(self, n):
            return self.raw[:n]

        def close(self):
            pass

    monkeypatch.setattr(model_hub, "HTTPConnection", Transport)
    urls = [f"http://127.0.0.1:{port}/step" for port in ports]
    hub = model_hub.ModelHub(urls)
    for key, url in zip(models, urls):
        hub.register(
            dict(
                id=key,
                name=key,
                version=versions[key],
                kind="http_external",
                endpoint=url,
                timeout_ms=2000,
                sensors=["camera", "lidar"] if key == "tfv5" else ["camera"],
            )
        )
    return hub


def test_real_weights(package, monkeypatch, tmp_path):
    models = policies()
    packets = signals(package)
    results = intervene(models, packets)
    print("CPU", json.dumps(results))
    hub = loopback(monkeypatch, models)
    world = read_package(package, None)
    r = spec(world, hub, models)
    out = tmp_path / "real"
    data = generate(r, {world.key: world}, hub, out)
    assert data["counts"]["completed"] == 3
    pair = data["divergences"][0]
    assert pair["first_command_diff_s"] == 0.05 and pair["actuation_s"] == 0.08
    assert pair["first_motion_diff_s"] is not None
    assert verify(out)["counts"] == data["counts"]


def test_early_stop_preserves_pending_command(package):
    from roadworld.eval_matrix import divergence

    engine, status = open_engines(package, None, None, 128, 60)
    assert engine, status
    r = dict(scenario="collision", duration_s=0.1)

    def run(value):
        selected = replace(
            engine, controller="external", controller_factory=lambda: lambda _: dict(throttle=value)
        )
        trace = trial(selected, r, lambda: False)
        command = trace["commands"][0]
        command.update(effective_time_s=None, result="queued")
        trace["samples"] = trace["samples"][:8]
        return trace

    a = dict(
        id="a",
        model="a",
        world="test",
        status="interrupted",
        terminal="physics_failure",
        collision=False,
        min_center_distance_m=10.0,
    )
    pair = divergence(a, dict(a, id="b", model="b"), run(0.2), run(0.3))
    assert pair["scheduled_actuation_s"] == 0.08
    assert pair["actuation_s"] is None and pair["first_motion_diff_s"] is None


def test_preprocessing():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("timm")
    import cv2
    import numpy as np
    from tools.adapters.openpilot_policy import yuv420
    from tools.adapters.tfv5_policy import histogram

    frame = np.random.default_rng(7).integers(0, 256, (256, 512, 3), dtype=np.uint8)
    yuv = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420)
    planes = yuv420(frame)
    assert planes.shape == (6, 128, 256) and planes.dtype == np.uint8
    assert list(planes[:, 0, 0]) == [
        yuv[y, x] for y, x in ((0, 0), (1, 0), (0, 1), (1, 1), (256, 0), (320, 0))
    ]
    config = SimpleNamespace(
        max_height_lidar=100,
        lidar_split_height=0.2,
        lidar_resolution_width=256,
        lidar_resolution_height=256,
        min_x=-32,
        max_x=32,
        min_y=-32,
        max_y=32,
        hist_max_per_pixel=5,
    )
    scan = dict(
        status=["hit", "hit", "no_return"],
        ranges_m=[2, 2, None],
        azimuth_rad=[0, np.pi / 2, 0],
        elevation_rad=[-np.pi / 2, 0, 0],
    )
    low, high = histogram(scan, config)
    assert low[128, 128] == pytest.approx(0.2) and high[120, 128] == pytest.approx(0.2)
    assert not histogram(None, config).any()


def test_openpilot_big_recurrent(package):
    root = MODELS / "openpilot/v1.0-big"
    if not (root / "big_driving_supercombo.onnx").is_file():
        pytest.skip("set ROADWORLD_MODELS to include openpilot/v1.0-big")
    pytest.importorskip("onnxruntime")
    import numpy as np
    from tools.adapters.openpilot_policy import OpenPilotPolicy

    policy = OpenPilotPolicy(root)
    packets = signals(package, duration_s=0.6)
    obs = packets[3]
    assert policy.recurrent
    assert policy.ps["plan"] == slice(917, 1907) and policy.ps["action"] == slice(2062, 2066)
    base = policy.step(wire(obs), session_id="a")
    assert policy.plan.shape == (33, 15) and policy.action.shape == (4,)
    plan, action = policy.plan.copy(), policy.action.copy()
    samples = []
    for _ in range(5):
        start = perf_counter()
        assert policy.step(wire(supply(obs, "reference", b"", signals_only=True)), session_id="a") == base
        samples.append((perf_counter() - start) * 1000)
    black = BytesIO()
    with Image.open(BytesIO(obs["camera"]["jpeg"])) as image:
        Image.new("RGB", image.size).save(black, "JPEG")
    dark = policy.step(wire(supply(obs, "black", black.getvalue(), signals_only=True)), session_id="a")
    assert base != dark and not np.array_equal(policy.plan, plan)
    print(
        "BIG",
        json.dumps(
            dict(
                base=base,
                black=dark,
                action=action.tolist(),
                black_action=policy.action.tolist(),
                median_ms=sorted(samples)[2],
                samples_ms=samples,
            )
        ),
    )
    # Roll back, carry all returned queues forward, interleave an independent stream.
    first = policy.step(wire(packets[0]), session_id="a")
    state = next(iter(policy.streams.values()))[1]
    assert state["state_img_q"].any() and state["state_feat_q"].any()
    # One prior frame can have zero effect. Exercise a full five-frame image queue.
    def continue_stream():
        for packet in packets[1:]:
            result = policy.step(wire(packet), session_id="a")
        return result

    following = continue_stream()
    assert following != policy.step(wire(packets[-1]), session_id="fresh")
    assert policy.step(wire(obs), session_id="b") == base
    np.testing.assert_array_equal(policy.action, action)
    assert policy.step(wire(packets[0]), session_id="a") == first
    assert continue_stream() == following
    policy.reset()
    assert not policy.streams and policy.step(wire(obs), session_id="a") == base
