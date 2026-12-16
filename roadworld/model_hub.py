"""Process-local, immutable model bindings. Only startup can authorize an HTTP destination."""

import base64
from copy import deepcopy
from dataclasses import replace
from http.client import HTTPConnection
import inspect
import json
from pathlib import Path
import re
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

from . import image_probe, policy_check, scan_example
from .protocol import RequestError, control_request, fields, number
from .replay import _COMPARE
from .runtime import ACTUATOR_DELAY_MS, CAMERA_DELAY_MS, LIDAR_DELAY_MS
from .scene import file_sha256


def ego_only():
    def step(packet):
        return {"throttle": 0.45 if packet["vehicle"]["bus"]["speed_mps"] < 5 else 0.0}

    return step


PLUGINS = {
    "image": (image_probe.controller, ["camera"]),
    "scan": (scan_example.controller, ["lidar"]),
    "ego-only": (ego_only, []),
    "human": (None, []),
}


def local(handler, method):
    address, port = handler.server.server_address
    host = handler.headers.get("Host")
    if (
        address != "127.0.0.1"
        or handler.client_address[0] != address
        or host not in (f"localhost:{port}", f"127.0.0.1:{port}")
        or handler.headers.get("Origin") not in (None, "http://" + host)
    ):
        raise RequestError("仅限本机工作台。", 403)
    if method == "POST" and handler.headers.get_content_type() != "application/json":
        raise RequestError("需要 JSON。", 415)


def endpoint(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}/[a-zA-Z0-9_./-]*", value)
        or not urlsplit(value).port
    ):
        raise ValueError("Expected http://127.0.0.1:PORT/path")
    return value


def external(config):
    url = urlsplit(config["endpoint"])
    # Opaque recurrence key per factory, never expose the simulator session or run ID.
    headers = {"Content-Type": "application/json", "X-Roadworld-Stream": uuid4().hex}

    def step(observation):
        packet = policy_check.supply(observation, "reference", b"", signals_only=True)
        camera = packet["camera"]
        camera["jpeg_base64"] = base64.b64encode(camera.pop("jpeg")).decode("ascii")
        conn = HTTPConnection("127.0.0.1", url.port, timeout=config["timeout_ms"] / 1000)
        try:
            body = dict(version=config["version"], observation=packet)
            conn.request("POST", url.path, policy_check.encode(body), headers)
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError("invalid local policy response")
            raw = response.read(4097)
            if len(raw) > 4096:
                raise ValueError("policy response too large")
            answer = json.loads(raw)
            fields(answer, ("version", "control"))
            if answer.get("version") != config["version"] or not answer.get("control"):
                raise ValueError("missing control or unexpected model version")
            return control_request(answer["control"])
        finally:
            conn.close()

    return step


def verdict(summary):
    results = [entry["result"] for entry in summary["conditions"].values()]
    if not summary["complete"] or not summary["repeated"] or "inconclusive" in results:
        return "inconclusive"
    if all(result == "same_commands" for result in results):
        return "shortcut_suspected"
    return "sensor_response"


class ModelHub:
    def __init__(self, endpoints=()):
        self.endpoints = frozenset(map(endpoint, endpoints))
        self.lock = Lock()
        self.entries = {}
        for key, kind in (
            ("human", "human"),
            ("ego-only", "rule"),
            ("image", "python_plugin"),
            ("scan", "python_plugin"),
        ):
            self.register(dict(id=key, name=key, kind=kind, plugin=key, version="1"))

    def register(self, body):
        common = ("id", "name", "version", "kind")
        fields(body, (*common, "plugin", "endpoint", "timeout_ms", "sensors"))
        key = body.get("id")
        if not isinstance(key, str) or not re.fullmatch("[A-Za-z0-9_-]{1,64}", key):
            raise RequestError("invalid model id")
        for field in ("name", "version"):
            value = body.get(field)
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 96
                or not value.isprintable()
            ):
                raise RequestError("invalid " + field)
        config = deepcopy(body)
        if body.get("kind") == "http_external":
            fields(body, (*common, "endpoint", "timeout_ms", "sensors"))
            url = body.get("endpoint")
            if not isinstance(url, str) or url not in self.endpoints:
                raise RequestError("endpoint not authorized at startup", 403)
            sensors = body.get("sensors", ["camera", "lidar"])
            if not isinstance(sensors, list) or any(s not in ("camera", "lidar") for s in sensors):
                raise RequestError("invalid sensors")
            config["timeout_ms"] = number(body.get("timeout_ms", 500), "timeout_ms", 10, 2000)

            def factory():
                return external(config)

            source = external
        else:
            fields(body, (*common, "plugin"))
            plugin = body.get("plugin")
            if not isinstance(plugin, str) or plugin not in PLUGINS:
                raise RequestError("unknown plugin")
            kind = {"human": "human", "ego-only": "rule"}.get(plugin, "python_plugin")
            if body.get("kind") != kind:
                raise RequestError("wrong plugin kind")
            factory, sensors = PLUGINS[plugin]
            source = factory or ego_only
        config.update(
            sensors=list(sensors),
            source_sha256=file_sha256(Path(inspect.getfile(source))),
            latency_ms=dict(camera=CAMERA_DELAY_MS, lidar=LIDAR_DELAY_MS, actuator=ACTUATOR_DELAY_MS),
        )
        config["sha256"] = policy_check.digest(policy_check.encode(config))
        with self.lock:
            if key in self.entries or len(self.entries) >= 128:
                raise RequestError("model id exists or catalog full", 409)
            self.entries[key] = dict(config, last_probe=None), factory
        return deepcopy(config)

    def list(self):
        with self.lock:
            return [deepcopy(item) for item, _ in self.entries.values()]

    def bind(self, engines, key, sha):
        with self.lock:
            if not isinstance(key, str) or key not in self.entries:
                raise RequestError("unknown model", 404)
            entry, factory = self.entries[key]
            if sha != entry["sha256"]:
                raise RequestError("model version mismatch", 409)
        provider = "external" if factory is None else f"roadworld.model_hub:{key}@{sha}"
        return replace(engines, controller=provider, controller_factory=factory)

    def probe(self, world, body):
        key = body.get("model_id")
        if not _COMPARE.acquire(blocking=False):
            raise RequestError("experiment busy", 409)
        try:
            start = perf_counter()
            active = world.prepare().engines
            if not active:
                raise RequestError("world sensors unavailable", 422)
            engine = self.bind(active, key, body.get("sha256"))
            if not engine.controller_factory:
                raise RequestError("human driver cannot be replayed as a policy", 422)
            stamp = policy_check.identity(engine, body)
            report, _, _ = policy_check.collect(engine, stamp, signals_only=True)
            result = {
                name: report[name]
                for name in (
                    "world",
                    "version",
                    "camera",
                    "identity",
                    "summary",
                    "duration_s",
                    "delay_s",
                    "signals_only",
                )
            }
            result.update(
                model_id=key,
                sha256=body["sha256"],
                verdict=verdict(report["summary"]),
                report_sha256=policy_check.digest(policy_check.encode(report)),
                elapsed_ms=round((perf_counter() - start) * 1000, 3),
                terminals={case: run["terminal"] for case, run in report["runs"].items()},
            )
            with self.lock:
                self.entries[key][0]["last_probe"] = result
            return result
        except ValueError as exc:
            if isinstance(exc, RequestError):
                raise
            raise RequestError(str(exc), 422) from exc
        finally:
            _COMPARE.release()


def handle(handler, method, path):
    local(handler, method)
    app = handler.server.app
    if method == "GET" and not path:
        return handler._json(dict(models=app.models.list()))
    if method == "POST" and path == ["register"]:
        return handler._json(app.models.register(handler._body()), 201)
    if method == "POST" and path == ["probe"]:
        body = handler._body()
        fields(body, ("model_id", "sha256", "world_id", "world_version"))
        if not isinstance(body.get("world_id"), str):
            raise RequestError("missing world_id")
        world = app.select(dict(world=[body["world_id"]], version=[body.get("world_version")]))
        return handler._json(app.models.probe(world, body))
    raise RequestError("unknown model endpoint", 404)
