"""Offline Studio contracts. No native physics, GPU, listening sockets or model weights."""

from contextlib import nullcontext
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call
from urllib.error import HTTPError

import pytest

from roadworld import model_hub
from roadworld.api import Application, Handler
from roadworld.model_hub import ModelHub
from roadworld.protocol import RequestError
from roadworld.runtime import Engines
from roadworld.synthesize import variants
from test_runtime import RecordingPhysics
from tools import studio_models as launcher


ROOT = Path(__file__).resolve().parents[1]
PAIRED = ("driving_vision.onnx", "driving_policy.onnx")
FILES = {
    "openpilot/v0.10.0": PAIRED,
    "openpilot/v0.11.0": PAIRED,
    "openpilot/v1.0-big": ("big_driving_supercombo.onnx",),
    "tfv5": ("model_0030_0.pth", "config.json"),
}
IDS = ["openpilot-v0-10-0", "openpilot-v0-11-0", "openpilot-v1-0-big", "tfv5"]


@pytest.fixture
def staged(tmp_path, monkeypatch):
    root = tmp_path / "staged models"
    for subdir, files in FILES.items():
        (root / subdir).mkdir(parents=True)
        for name in files:
            (root / subdir / name).touch()
    monkeypatch.setenv("ROADWORLD_MODELS_DIR", str(root))
    monkeypatch.setenv("ROADWORLD_ADAPTER_PYTHON", sys.executable)
    monkeypatch.delenv("ROADWORLD_MODEL_DEVICE", raising=False)
    return root


def dry_run(*args):
    return subprocess.run(["./studio.sh", *args, "--dry-run"], cwd=ROOT, text=True,
                          capture_output=True, timeout=10)


def test_shell_syntax():
    subprocess.run(["bash", "-n", "studio.sh"], cwd=ROOT, check=True)


def test_full_plan_and_model_hub(staged):
    result = dry_run("--with-models", "--port", "8930", "--road", "a path")
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["studio_port"] == 8930
    assert not plan["skipped"]
    assert [m["id"] for m in plan["models"]] == IDS
    urls = [f"http://127.0.0.1:{port}/step" for port in range(18901, 18905)]
    flags = [arg for url in urls for arg in ("--model-endpoint", url)]
    assert plan["endpoint_args"] == flags
    assert plan["studio_command"] == ["./studio.sh", "--port", "8930", "--road", "a path", *flags]
    hub = ModelHub(endpoints=urls)
    for i, (model, directory) in enumerate(zip(plan["models"], FILES)):
        version = ["0.10.0", "0.11.0", "1.0-big", "0030"][i]
        module = "tfv5_policy" if i == 3 else "openpilot_policy"
        assert model["port"] == 18901 + i
        assert model["command"] == [
            sys.executable, "-m", f"tools.adapters.{module}", "--host", "127.0.0.1",
            "--port", str(18901 + i), "--model-dir", str(staged / directory),
            "--version", version, "--device", "cuda",
        ]
        payload = model["registration"]
        assert payload == dict(id=IDS[i], name="TransFuser++ TFv5" if i == 3 else f"openpilot v{version}",
                               kind="http_external", endpoint=urls[i], version=version, timeout_ms=1500,
                               sensors=["camera", "lidar"] if i == 3 else ["camera"])
        assert hub.register(payload)["sha256"]
        with pytest.raises(RequestError) as exc:
            ModelHub().register(payload)
        assert exc.value.status == 403


@pytest.mark.parametrize("mode", ["--sample", "--lab"])
def test_partial_and_flag_order(staged, monkeypatch, mode):
    (staged / "openpilot/v0.10.0").rename(staged / "absent")
    (staged / "openpilot/v1.0-big/big_driving_supercombo.onnx").unlink()
    monkeypatch.setenv("ROADWORLD_MODEL_DEVICE", "cpu")
    result = dry_run("--gsplat", mode, "--port=9001", "--with-models", "--base-port", "21000")
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["studio_command"] == ["./studio.sh", "--gsplat", mode, "--port=9001", *plan["endpoint_args"]]
    assert plan["studio_port"] == 9001
    assert [m["port"] for m in plan["models"]] == [21001, 21003]
    assert all(m["command"][-1] == "cpu" for m in plan["models"])
    assert [m["id"] for m in plan["skipped"]] == [IDS[0], IDS[2]]
    assert all(m["id"] in result.stderr for m in plan["skipped"])


def test_dry_run_no_side_effects(staged, monkeypatch, capsys):
    monkeypatch.setattr(launcher.socket, "socket", lambda *a: pytest.fail("socket"))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **kw: pytest.fail("Popen"))
    monkeypatch.setattr(launcher, "LOGS", staged / "logs")
    monkeypatch.setenv("ROADWORLD_ADAPTER_PYTHON", "/missing")
    monkeypatch.setenv("ROADWORLD_MODELS_DIR", "/missing")
    assert launcher.main(["--models-root", str(staged), "--python", sys.executable,
                          "--device=cpu", "--dry-run", "--", "--lab"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["studio_port"] == 8927
    assert plan["models"][0]["command"][-1] == "cpu"
    assert not launcher.LOGS.exists()


def test_invalid_launch_inputs(staged):
    bad_python = staged / "python"
    bad_python.touch(mode=0o600)
    for args, hint in [
        (["--models-root", str(staged / "empty")], "No complete models"),
        (["--python", str(staged / "missing")], "ROADWORLD_ADAPTER_PYTHON"),
        (["--python", str(bad_python)], "not executable"),
        (["--port", "18904"], "share port"),
        (["--port=65536"], "--port"),
        (["--base-port", "65533"], "--base-port"),
        (["--cpu"], "--cpu"),
    ]:
        result = dry_run("--with-models", *args)
        assert result.returncode != 0 and hint in result.stderr, result


@pytest.fixture
def plan(staged, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "LOGS", tmp_path / "logs")
    options = SimpleNamespace(models_root=staged, python=Path(sys.executable), device="cpu",
                              base_port=18901, studio="./studio.sh")
    return launcher.launch_plan(options, ["--port=8930"])


def test_busy_port_prevents_all_spawns(plan, monkeypatch):
    sock = Mock()
    sock.bind.side_effect = OSError("already in use")
    monkeypatch.setattr(launcher.socket, "socket", lambda: nullcontext(sock))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **kw: pytest.fail("Popen"))
    with pytest.raises(RuntimeError, match="18901.*already in use"):
        launcher.supervise(plan)
    sock.bind.assert_called_once_with(("127.0.0.1", 18901))


@pytest.fixture
def children(monkeypatch):
    """Exercise real process-group cleanup, substituting sleepers for the GPU programs."""
    processes = []
    popen = subprocess.Popen

    def spawn(cmd, **kwargs):
        assert kwargs["start_new_session"]
        process = popen([sys.executable, "-c", "import time; time.sleep(20)"], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    monkeypatch.setattr(launcher, "check_port", lambda port: None)
    monkeypatch.setattr(launcher, "listening", lambda port: True)
    try:
        yield processes
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_supervision_and_signal_cleanup(plan, children, monkeypatch, sig):
    requests = []

    def send(request, timeout):
        if not requests:
            assert request == "http://127.0.0.1:8930/api/models"
            requests.append(request)
            response = BytesIO()
            response.status = 200
            return response
        assert request.full_url == requests[0] + "/register"
        assert request.get_method() == "POST"
        assert request.get_header("Host") == "127.0.0.1:8930"
        assert request.get_header("Content-type") == "application/json"
        requests.append(json.loads(request.data))
        if len(requests) == 2:
            raise HTTPError(request.full_url, 409, "registered", {}, BytesIO())
        if len(requests) == 5:
            signal.getsignal(sig)(sig, None)
        response = BytesIO()
        response.status = 201
        return response

    def opener(proxy):
        assert proxy.proxies == {}
        return SimpleNamespace(open=send)

    before = signal.getsignal(sig)
    monkeypatch.setattr(launcher, "build_opener", opener)
    assert launcher.supervise(plan) == 128 + sig
    assert signal.getsignal(sig) == before
    assert requests[1:] == [m["registration"] for m in plan["models"]]
    assert len(children) == 5 and all(child.returncode is not None for child in children)


def test_early_exit_shows_log_and_reaps_peers(plan, children, monkeypatch):
    def readiness(port):
        Path(plan["models"][1]["log"]).write_text("CUDA initialization failed")
        children[1].kill()
        children[1].wait()
        return False

    monkeypatch.setattr(launcher, "listening", readiness)
    with pytest.raises(RuntimeError, match="(?s)openpilot-v0-11-0.*log.*CUDA initialization failed"):
        launcher.supervise(plan)
    assert len(children) == 4 and all(child.returncode is not None for child in children)


def test_registration_failure_reaps_all(plan, children, monkeypatch):
    ready = BytesIO()
    ready.status = 200
    opener = Mock()
    opener.open.side_effect = [ready, HTTPError("register", 403, "denied", {}, BytesIO(b"unauthorized"))]
    monkeypatch.setattr(launcher, "build_opener", lambda proxy: opener)
    with pytest.raises(RuntimeError, match="openpilot-v0-10-0.*403.*unauthorized"):
        launcher.supervise(plan)
    assert len(children) == 5 and all(child.returncode is not None for child in children)


def test_studio_retry_and_adapter_warning(plan, children, monkeypatch, capsys):
    ready = BytesIO()
    ready.status = 200
    opener = Mock()
    opener.open.side_effect = [ConnectionRefusedError(), HTTPError("models", 503, "", {}, BytesIO()), ready]
    monkeypatch.setattr(launcher, "build_opener", lambda proxy: opener)

    def registered(opener, host, payload):
        if payload["id"] == IDS[-1]:
            children[0].kill()
            children[0].wait()

    def tick(delay):
        if delay == 0.5:
            children[-1].terminate()
            children[-1].wait()

    monkeypatch.setattr(launcher, "register", registered)
    monkeypatch.setattr(launcher, "time", SimpleNamespace(monotonic=launcher.time.monotonic, sleep=tick))
    assert launcher.supervise(plan) == 128 + signal.SIGTERM
    assert opener.open.call_count == 3
    warning = capsys.readouterr().err.split("Warning:")[-1]
    assert IDS[0] + " exited" in warning and plan["models"][0]["log"] in warning
    assert all(child.returncode is not None for child in children)


def test_unresponsive_group_gets_killed(monkeypatch):
    child = Mock(pid=123)
    child.wait.side_effect = [subprocess.TimeoutExpired("adapter", 3), -signal.SIGKILL]
    send = Mock()
    monkeypatch.setattr(launcher.os, "killpg", send)
    launcher.shutdown([child], signal.SIGTERM)
    assert send.call_args_list == [call(123, signal.SIGTERM), call(123, signal.SIGKILL)]
    assert child.wait.call_count == 2


def recipe(**changes):
    base = dict(schema="roadworld.synth-recipe.v1", world_id="range", world_version="a" * 64,
                split="blind", frames_per_variant=3, max_samples=1000)
    return dict(base, **changes)


@pytest.mark.parametrize("scenario", ["straight", "solo", "collision", "cutin"])
@pytest.mark.parametrize("path", ["route"])
@pytest.mark.parametrize("lidar_steps", [8, 60, 720])
def test_synthesize_ui_grid(scenario, path, lidar_steps):
    fps = [1, 2, 4, 5, 10, 20]
    ev = [-3, -1, 0, 1, 3]
    views = ["front", "left", "right", "rear", "observer"]
    for cameras in [views, *([v] for v in views)]:
        rows = variants(recipe(scenario=scenario, path=path, lidar_steps=lidar_steps, cameras=cameras,
                               dimensions=dict(fps=fps, exposure_ev=ev)))
        assert len(rows) == len(fps) * len(ev)
        assert {(row["fps"], row["exposure_ev"]) for row in rows} == set(product(fps, ev))


@pytest.mark.parametrize("fps", [0, 3, 6, 11, 21, True, 10.0])
def test_invalid_fps(fps):
    with pytest.raises(RequestError, match="fps"):
        variants(recipe(dimensions=dict(fps=[fps])))


@pytest.mark.parametrize("fps", [1, 2, 4, 5, 10])
def test_duration_limit(fps):
    # At 20 fps, 300 seconds already exceeds the independent 6000-frame cap.
    boundary = recipe(max_samples=10000, frames_per_variant=300 * fps + 1, dimensions=dict(fps=[fps]))
    assert len(variants(boundary)) == 1
    with pytest.raises(RequestError, match="300 seconds"):
        variants(dict(boundary, frames_per_variant=300 * fps + 2))


def post(app, path, payload):
    body = json.dumps(payload).encode()
    headers = (f"POST /api/{path} HTTP/1.0\r\nHost: 127.0.0.1:8930\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n")
    output = BytesIO()
    conn = SimpleNamespace(makefile=lambda *_: BytesIO(headers.encode() + body), sendall=output.write)
    Handler(conn, ("127.0.0.1", 10000), SimpleNamespace(app=app, server_address=("127.0.0.1", 8930)))
    head, raw = output.getvalue().split(b"\r\n\r\n", 1)
    return int(head.split()[1]), json.loads(raw)


def test_model_bound_session_controls(plan, monkeypatch):
    payload = plan["models"][0]["registration"]
    engines = Engines(RecordingPhysics, lambda x, y: 0, lambda *args: (b"camera", {}),
                      lambda *args: {}, {"ready": True}, (0, 0, .6), None)
    app = Application(engines, engines.status, model_endpoints=[payload["endpoint"]])
    connection = Mock()
    response = connection.getresponse.return_value
    response.status = 200
    response.read.return_value = json.dumps(dict(version=payload["version"], control=dict(throttle=0.4))).encode()
    monkeypatch.setattr(model_hub, "HTTPConnection", Mock(return_value=connection))
    try:
        status, registered = post(app, "models/register", payload)
        assert status == 201
        pin = dict(model_id=payload["id"], model_sha256=registered["sha256"], scenario="solo")
        status, created = post(app, "sessions", pin)
        assert status == 201, created
        assert engines.controller == "manual"
        key = created["session_id"]
        status, snapshot = post(app, f"sessions/{key}/advance", {"steps": 2})
        assert status == 200 and snapshot["control"]["requested"]["throttle"] == 0.4
        assert connection.request.call_args.args[:2] == ("POST", "/step")
        assert json.loads(connection.request.call_args.args[2])["version"] == payload["version"]
        manual = dict(control=dict(throttle=0.2))
        with app.session(key) as session:
            with pytest.raises(RequestError, match="configured controller") as exc:
                session.advance(manual)
            assert exc.value.status == 409
        assert post(app, f"sessions/{key}/advance", manual)[0] == 409
        with pytest.raises(RequestError) as exc:
            app.create_session(dict(pin, model_sha256="0" * 64))
        assert exc.value.status == 409
    finally:
        app.close()


def test_synthesize_rejects_heading_and_validates_drivers():
    with pytest.raises(RequestError, match="path"):
        variants(recipe(path="heading"))

    valid_model = dict(id="tfv5", sha256="b" * 64)
    assert len(variants(recipe(model=valid_model))) == 1
    with pytest.raises(RequestError, match="model id"):
        variants(recipe(model=dict(id="human", sha256="b" * 64)))
    with pytest.raises(RequestError, match="model sha256"):
        variants(recipe(model=dict(id="tfv5", sha256="not-a-sha")))

    valid_rec = dict(
        schema="roadworld.controls.v1",
        world_id="range",
        world_version="a" * 64,
        tick_ms=100,
        controls=[dict(steering_rad=0.0, throttle=0.4, brake=0.0)],
    )
    assert len(variants(recipe(recording=valid_rec))) == 1
    with pytest.raises(RequestError, match="not both"):
        variants(recipe(model=valid_model, recording=valid_rec))
    with pytest.raises(RequestError, match="match recipe world") as exc:
        variants(recipe(recording=dict(valid_rec, world_id="other")))
    assert exc.value.status == 409
    with pytest.raises(RequestError, match="tick_ms"):
        variants(recipe(recording=dict(valid_rec, tick_ms=75)))
    with pytest.raises(RequestError, match="non-empty"):
        variants(recipe(recording=dict(valid_rec, controls=[])))
