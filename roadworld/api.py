"""Local HTTP entry point for the driving UI and external planners."""

import argparse
from uuid import uuid4
from contextlib import contextmanager
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from math import isfinite
import mimetypes
from pathlib import Path
import re
from shutil import copyfileobj
import signal
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, quote, urlsplit

from .protocol import RequestError, choice, fields
from .maneuver import maneuver_document
from .replay import ComparisonStopped, compare, replay_camera
from .paired_view import paired_view
from .review import review
from .crossings import crossing_report
from .feedback import scan_report
from .road_profile import road_profile
from .transfer import measure
from .evidence import alignment_summary, read_evidence
from .photo_checks import check_image
from .depth_checks import sample_bytes
from .pose_checks import pose_bytes
from .cutin_editor import DEFAULT_CUTIN, run_cutin
from .runtime import ARCHIVED_TRACES, SCENARIOS, Session, VIEWS
from .worlds import World, discover, vehicle_asset
from .takeover import Takeover
from .scenario_editor import contact_tiles, default_document, editor_document
from .openx import export_reference_xodr, export_xosc, import_xosc
from .recording import recording_zip
from .view import capture, preview_frame


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROAD = ROOT / "assets" / "waymo002-v1"
DEFAULT_RECORDINGS = ROOT / ".artifacts" / "recordings"
MAX_SESSIONS = 12
RECENT_SESSION_S = 8
LOG = logging.getLogger("roadworld")


def accepts_lidar_image(header):
    accepted = set()
    for clause in header.lower().split(","):
        media_type, *parameters = clause.split(";")
        weight = next((item.strip()[2:] for item in parameters if item.strip().startswith("q=")), "1")
        try:
            if float(weight) > 0:
                accepted.add(media_type.strip())
        except ValueError:
            continue
    return "application/json" not in accepted and bool(accepted & {"image/*", "image/png"})


@dataclass
class _SessionSlot:
    session: Session | Takeover
    touched: float
    active: int = 0
    world: World | None = None
    channel: str = "driving"


class Application:
    def __init__(
        self,
        engines,
        status,
        web=ROOT / "web",
        *,
        recordings=DEFAULT_RECORDINGS,
        library=None,
        load_world=None,
        load_dynamics=None,
        evidence=None,
        appearance=None,
        renderer=None,
        build_mode="off",
        mark_example=None,
        returns=None,
        capture_loader=None,
        capture_example=None,
        traffic_dir=None,
        objects_dir=None,
        layers_dir=None,
        galleries=(),
        model_endpoints=(),
    ):
        self.engines = engines
        self.status = {
            **status,
            "session_capacity": MAX_SESSIONS,
            "archived_traces_per_session": ARCHIVED_TRACES,
            "session_eviction_idle_s": RECENT_SESSION_S,
        }
        self.web = Path(web).resolve()
        self.recordings = Path(recordings).resolve()
        self.sessions = {}
        self.lock = Lock()
        from .future_api import BranchLibrary

        self.futures = BranchLibrary()
        from .bench_jobs import Benchmarks

        self.benchmarks = Benchmarks()
        from .model_hub import ModelHub

        self.models = ModelHub(model_endpoints)
        from .synthesize_api import Queue

        self.synthesis = Queue(appearance, models=self.models)
        from .eval_matrix_api import Queue as EvaluationQueue

        self.evaluation = EvaluationQueue(appearance)
        from .actor_library import ObjectLibrary

        self.objects = ObjectLibrary(objects_dir, build_mode != "off")
        self.traffic_dir = Path(traffic_dir).resolve() if traffic_dir else None
        self.study_progress = None

        catalog_only = bool(status.get("catalog_only"))
        self.primary = World(
            "" if catalog_only else status.get("road", {}).get("id", "default"), self.status, engines
        )
        from .scenario_library import ScenarioLibrary

        self.scenarios = ScenarioLibrary(Path(library).resolve().parent / "scenarios" if library is not None else None)
        self.library = library
        self.load_dynamics = load_dynamics
        self.workshop = None
        if build_mode != "off" and library is not None and load_world and renderer in (None, "points"):
            from .workshop import Workshop

            self.workshop = Workshop(self, load_world, build_mode)
        self.reconstructions = None
        if self.workshop and appearance is not None and capture_loader and renderer is None:
            from .reconstruction_jobs import ReconstructionJobs

            self.reconstructions = ReconstructionJobs(self, appearance, capture_loader, capture_example)
        self.worlds, self.library_errors = discover(library, self.primary, load_world, galleries=galleries)
        if catalog_only:
            # No implicit access to a sibling corpus when an operator supplies
            # a standalone library. Discovery itself starts no renderer.
            self.worlds.pop("")
            self.primary = next(iter(self.worlds.values()), self.primary)
        from .visual_layers import attach_layers, parent_key

        for root in layers_dir if isinstance(layers_dir, list) else [layers_dir]:
            attach_layers(self.worlds, root, load_world, self.library_errors)
        self.mark_example = {}
        if mark_example:
            from .marking import example
            from zipfile import BadZipFile

            try:
                key, data = example(mark_example, self.worlds)
                self.mark_example[key] = data
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                IndexError,
                OverflowError,
                BadZipFile,
            ) as exc:
                self.library_errors.append({"directory": "mark-example", "error": str(exc)})
        self.replays = {}
        self.preview_assets = set()
        for world in self.worlds.values():
            world.configured_renderer = renderer
            if world.version and world.manifest.get("gaussian_binding"):
                try:
                    world.visual_parent = parent_key(world, self.worlds)
                except (ValueError, KeyError, TypeError, OSError, AttributeError):
                    LOG.warning("Could not verify appearance parent for %s", world.key)
            if appearance is None or not world.version:
                continue
            try:
                if renderer == "projective" or (
                    renderer is None and world.manifest["rgb"].get("renderer") == "points"
                ):
                    world.bind_appearance(appearance)
            except (TypeError, AttributeError, ValueError, KeyError, OSError, OverflowError) as error:
                self.library_errors.append({"directory": world.key, "error": str(error)})
                world.load = None
                world.engines = None
                world.status = {**world.status, "error": str(error), "ready": False}
        self.fit_points = {}
        if returns:
            from .returns import FitPoints

            for world in self.worlds.values():
                if not world.appearance or not (returns / world.version).is_dir():
                    continue
                try:
                    self.fit_points[world.key] = FitPoints(returns, world)
                except (OSError, TypeError, AttributeError, KeyError, ValueError, OverflowError) as exc:
                    self.library_errors.append({"directory": world.key + "/fit-points", "error": str(exc)})
        self.references = {}
        self.alignments = {}
        self.appearance_checks = {}
        self.depth_checks = {}
        self.evidence = evidence
        if evidence is not None:
            for key, world in self.worlds.items():
                if not world.version:
                    continue
                for kind, suffix, store in (
                    ("comparison", ".json", self.references),
                    ("alignment", ".alignment.json", self.alignments),
                    ("appearance-check", ".appearance-check.json", self.appearance_checks),
                    ("context-check", ".context-check.json", self.depth_checks),
                ):
                    source = evidence / f"{world.version}{suffix}"
                    if not source.is_file():
                        continue
                    try:
                        store[key] = read_evidence(source, world, kind)
                    except (
                        ValueError,
                        KeyError,
                        OSError,
                        TypeError,
                        IndexError,
                        AttributeError,
                        OverflowError,
                    ) as error:
                        self.library_errors.append({"directory": source.name, "error": str(error)})

    def add_replay(self, world, payload, *, scan=False):
        report = scan_report(world, payload) if scan else compare(world, payload)
        return self.keep_replay(report)

    def keep_replay(self, report):
        report["id"] = uuid4().hex
        with self.lock:
            self.replays[report["id"]] = report
            if len(self.replays) > 8:
                self.replays.pop(next(iter(self.replays)))
        return report

    def replay(self, world, key):
        with self.lock:
            result = self.references.get(world.key) if key == "registered" else self.replays.get(key)
        if not result or result["world"] != world.key or result["version"] != world.version:
            raise RequestError("回放不存在或已过期，请重新运行对照", 404)
        return result

    def recent(self):
        with self.lock:
            reports = list(self.replays.values())[::-1]
        return [
            {
                **{key: r[key] for key in ("id", "name", "world", "version", "inputs", "kind")},
                "triggers": {
                    name: next(
                        (
                            e["time_s"]
                            for e in run["events"]
                            if e["type"] == ("chassis_collision" if r["kind"] == "scan" else "cutin_trigger")
                        ),
                        None,
                    )
                    for name, run in r["runs"].items()
                },
            }
            for r in reports
        ]

    @property
    def road_surface(self):
        return self.primary.surface

    def select(self, params):
        if not self.worlds:
            raise RequestError("世界库为空，请接入一个道路包。", 503)
        if len(params.get("world", [])) > 1:
            raise RequestError("choose a single world")
        key = params.get("world", [self.primary.key])[0]
        world = self.worlds.get(key)
        if world is None:
            raise RequestError("unknown world", 404)
        if "version" in params and params["version"] != [world.version]:
            raise RequestError("world version changed; reopen it in the library", 409)
        world.objects = self.objects
        return world

    def lidar_mode(self, world, payload, params):
        from .lidar import MODES

        fields(payload, ("mode",))
        mode = choice(payload.get("mode"), "mode", MODES)
        world.prepare()
        if not world.engines or not getattr(world.engines.render_lidar, "for_mode", None):
            raise RequestError("LiDAR switching unavailable", 503)
        scanner, metadata = world.engines.render_lidar.for_mode(mode)
        with self.lock:
            active = {key: slot.session for key, slot in self.sessions.items()
                      if slot.world is world and slot.channel == "driving"}
            if "session_id" in params:
                ids = params["session_id"]
                if len(ids) != 1 or ids[0] not in active:
                    raise RequestError("unknown driving session", 404)
                selected = active[ids[0]]
            elif len(active) > 1:
                raise RequestError("select the active session with ?session_id=", 409)
            else:
                selected = next(iter(active.values()), None)
            lidar = {**world.status["lidar"], **metadata}
            update = dict(lidar_mode=mode, lidar=lidar)
            # Replace the scanner at a scan boundary. Do not relabel queued samples
            # or change a different session's renderer when devices share a BVH.
            if selected:
                with selected.lock:
                    selected.engines = replace(selected.engines, render_lidar=scanner,
                                               status={**selected.engines.status, **update})
            world.engines = replace(world.engines, render_lidar=scanner,
                                    status={**world.engines.status, **update})
            world.status.update(update)
            if world is self.primary:
                self.engines = world.engines
            return update

    def create_session(self, payload, world=None):
        world = (world or self.primary).prepare()
        fields(
            payload,
            ("scenario", "view", "synchronous_mode", "asynchronous_mode", "editor", "maneuver", "traffic",
             "model_id", "model_sha256"),
        )
        scenario = choice(
            payload.get("scenario", "straight"), "scenario", (*SCENARIOS, "editor", "cutin", "traffic")
        )
        if (scenario == "traffic") != ("traffic" in payload):
            raise RequestError("多车驾驶需要完整的交通场景。")
        from .traffic import document

        traffic = document(payload["traffic"]) if scenario == "traffic" else None
        from .actor_library import resolve

        world.objects = self.objects
        appearances = resolve(world, traffic)
        if (scenario == "editor") != ("editor" in payload):
            raise RequestError("editor data is required only for the editor scenario")
        if "maneuver" in payload and scenario != "cutin":
            raise RequestError("maneuver data is only allowed for the cut-in scenario")
        maneuver = maneuver_document(payload.get("maneuver", {})) if scenario == "cutin" else None
        editor = editor_document(payload["editor"]) if scenario == "editor" else None
        view = choice(payload.get("view", "chase"), "view", VIEWS)
        synchronous_mode = payload.get("synchronous_mode", False)
        if type(synchronous_mode) is not bool:
            raise RequestError("synchronous_mode must be a boolean")
        asynchronous_mode = payload.get("asynchronous_mode", False)
        if type(asynchronous_mode) is not bool:
            raise RequestError("asynchronous_mode must be a boolean")
        if synchronous_mode and asynchronous_mode:
            raise RequestError("choose either synchronous_mode or asynchronous_mode")
        if world.engines is None:
            raise RequestError(world.status.get("error") or "simulation is unavailable", 503)
        engines = world.engines
        if {"model_id", "model_sha256"} & payload.keys():
            engines = self.models.bind(engines, payload.get("model_id"), payload.get("model_sha256"))

        def create():
            return Session(
                engines,
                scenario,
                view,
                synchronous_mode=synchronous_mode,
                asynchronous_mode=asynchronous_mode,
                recording_root=self.recordings,
                editor=editor,
                maneuver=maneuver,
                traffic=traffic,
                appearances=appearances,
            )

        return self.admit_session(world, create)

    def admit_session(self, world, create, *, channel="driving"):
        # Both UI entry points share capacity. Never advance a solver while
        # holding the application-wide slot lock.
        with self.lock:
            evict = None
            if len(self.sessions) >= MAX_SESSIONS:
                evict = min(
                    (slot for slot in self.sessions.values() if not slot.active),
                    key=lambda slot: slot.touched,
                    default=None,
                )
                if evict is None:
                    raise RequestError("all session slots have active requests", 503)
                if monotonic() - evict.touched < RECENT_SESSION_S:
                    raise RequestError("all session slots were used recently, retry shortly", 503)
            try:
                session = create()
            except RequestError:
                raise
            except Exception as error:
                raise RequestError(f"simulation session creation failed: {error}", 503) from error
            try:
                snapshot = session.snapshot()
            except Exception:
                session.close()
                raise
            if evict is not None:
                self.sessions.pop(evict.session.session_id).session.close()
            self.sessions[session.session_id] = _SessionSlot(session, monotonic(), world=world, channel=channel)
            return snapshot

    @contextmanager
    def session(self, session_id, world=None, *, channel="driving"):
        with self.lock:
            try:
                slot = self.sessions[session_id]
            except KeyError as error:
                raise RequestError("unknown session", 404) from error
            if slot.channel != channel:
                raise RequestError("unknown session", 404)
            if world is not None and slot.world is not world:
                raise RequestError("session belongs to another world", 409)
            slot.active += 1
        try:
            yield slot.session
        finally:
            with self.lock:
                slot.active -= 1
                slot.touched = monotonic()

    def delete_session(self, session_id, world=None, *, channel="driving"):
        with self.lock:
            slot = self.sessions.get(session_id)
            if slot is None:
                raise RequestError("unknown session", 404)
            if slot.channel != channel:
                raise RequestError("unknown session", 404)
            if world is not None and slot.world is not world:
                raise RequestError("session belongs to another world", 409)
            if slot.active:
                raise RequestError("session has active requests, retry after they finish", 409)
            del self.sessions[session_id]
        slot.session.close()

    def close(self):
        self.evaluation.close()
        self.synthesis.close()
        self.benchmarks.close()
        self.objects.close()
        if self.reconstructions is not None:
            self.reconstructions.close()
        if self.workshop is not None:
            self.workshop.close()
        with self.lock:
            for slot in self.sessions.values():
                slot.session.close()
            self.sessions.clear()


class Handler(BaseHTTPRequestHandler):
    def _write(self, status, data, content_type, headers=(), *, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _json(self, value, status=200, headers=()):
        data = json.dumps(value, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()
        self._write(status, data, "application/json; charset=utf-8", headers)

    def _body(self, *, limit=65536):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > limit:
                raise RequestError("invalid request body length", 413)
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError) as error:
            if isinstance(error, RequestError):
                raise
            raise RequestError("invalid JSON request") from error

    def _file(self, path):
        relative = path.removeprefix("/") or "index.html"
        file = (self.server.app.web / relative).resolve()
        if (
            not file.is_relative_to(self.server.app.web)
            or not file.is_file()
            or any(
                part.startswith(".") or part == "node_modules"
                for part in file.relative_to(self.server.app.web).parts
            )
        ):
            raise RequestError("file not found", 404)
        app = self.server.app
        if app.library is not None and file.is_relative_to(app.web / "preview/data"):
            with app.lock:
                if file not in app.preview_assets:
                    raise RequestError("preview is not active in this library", 404)
        mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        # Stream large point assets rather than holding a full copy per client.
        with file.open("rb") as stream:
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(file.stat().st_size))
            hashed = bool(re.search(r"-[a-f0-9]{16}\.(ply|glb|png|webp|spz)$", file.name))
            self.send_header(
                "Cache-Control", "private, max-age=31536000, immutable" if hashed else "no-store"
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            copyfileobj(stream, self.wfile, length=256 * 1024)

    def _handle(self, method):
        parsed = urlsplit(self.path)
        params = parse_qs(parsed.query)
        path = [segment for segment in parsed.path.split("/") if segment]
        app = self.server.app
        if not path or path[0] != "api":
            if method == "GET":
                if not path and (app.library is None or {"mode", "scenario"} & params.keys()):
                    return self._file("/drive.html")
                return self._file(parsed.path + "index.html" if parsed.path.endswith("/") else parsed.path)
            raise RequestError("method not allowed", 405)
        if path[:2] == ["api", "scenarios"]:
            from .scenario_library import handle

            return handle(self, method, path[2:], params)
        if path[:2] == ["api", "evaluate"]:
            from .eval_matrix_api import handle

            return handle(self, method, path[2:])
        if path[:2] == ["api", "synthesize"]:
            from .synthesize_api import handle

            return handle(self, method, path[2:])
        if path[:2] == ["api", "models"]:
            from .model_hub import handle

            return handle(self, method, path[2:])
        if path[:2] == ["api", "objects"]:
            from .actor_library import handle

            return handle(self, method, path[2:])
        if path[:2] == ["api", "reconstruction"]:
            from .reconstruction_api import handle

            return handle(self, method, path[2:])
        if path[:2] == ["api", "builds"]:
            from .build_api import handle

            return handle(self, method, path[2:])
        if path == ["api", "worlds"] and method == "GET":
            return self._json(
                {
                    "default": app.primary.key or None,
                    "reconstruction": app.reconstructions is not None,
                    "futures": True,
                    "traffic": True,
                    "benchmarks": self.server.server_address[0] == "127.0.0.1",
                    "sweeps": True,
                    "objects": app.objects.temporary is not None or bool(app.objects.assets),
                    "build_mode": app.workshop.mode if app.workshop else "off",
                    "recent": app.recent(),
                    "worlds": [
                        {
                            **w.describe(),
                            "registered": w.key in app.references,
                            "mark_example": w.key in app.mark_example,
                            "fit_points": w.key in app.fit_points,
                            "checked_views": len(app.appearance_checks.get(w.key, {}).get("rows", [])),
                            "pose_checked": "camera_shift" in app.appearance_checks.get(w.key, {}),
                            "depth_checked": w.key in app.depth_checks,
                            "alignment": alignment_summary(app.alignments.get(w.key)),
                        }
                        for w in app.worlds.values()
                    ],
                    "errors": app.library_errors,
                }
            )
        world = app.select(params)
        if path == ["api", "road", "sweep"] and method == "POST":
            from .sweep import handle

            return handle(self, params, world)
        if path[:2] == ["api", "benchmarks"]:
            from .bench_api import handle

            return handle(self, method, path[2:], params, world)
        if path[:2] == ["api", "traffic"]:
            from .traffic_api import handle

            return handle(self, method, path[2:], params, world)
        if path[:2] == ["api", "takeovers"]:
            from .takeover_api import handle

            return handle(self, method, path[2:], params, world)
        if path[:2] == ["api", "futures"]:
            from .future_api import handle

            return handle(self, method, path[2:], params, world)
        if path == ["api", "road", "returns"] and method == "POST":
            from .returns import inspect

            if set(params) != {"world", "version"}:
                raise RequestError("original fit points require a world ID and version")
            if world.key not in app.fit_points:
                raise RequestError("这个版本没有配套的原始点。", 404)
            return self._write(
                200,
                inspect(world, app.fit_points[world.key], self._body()),
                "application/zip",
                (("Content-Disposition", 'attachment; filename="returns.zip"'),),
            )
        if path == ["api", "road", "mark-preview"] and method == "POST":
            from .marking import preview

            if set(params) != {"world", "version"}:
                raise RequestError("mark previews require a world ID and version")
            return self._json(preview(world, self._body(), app.replay))
        if path == ["api", "road", "mark-example"] and method == "GET":
            if world.key not in app.mark_example or set(params) != {"world", "version"}:
                raise RequestError("当前世界未安装演示图像包。", 404)
            return self._write(
                200,
                app.mark_example[world.key],
                "application/zip",
                (("Content-Disposition", 'attachment; filename="mark-example.zip"'),),
            )
        if path == ["api", "road", "view.jpg"] and method == "POST":
            jpeg, info = preview_frame(world, self._body())
            return self._write(
                200,
                jpeg,
                "image/jpeg",
                (("X-Roadworld-View", json.dumps(info, allow_nan=False, separators=(",", ":"))),),
            )
        if path == ["api", "road", "view"] and method == "POST":
            return self._write(
                200,
                capture(world, self._body()),
                "application/zip",
                (("Content-Disposition", 'attachment; filename="view.zip"'),),
            )
        if len(path) >= 2 and path[1] in ("experiments", "comparisons"):
            return self._handle_experiment(method, path, params, world)
        if path == ["api", "lidar", "mode"] and method == "POST":
            return self._json(app.lidar_mode(world, self._body(), params))
        if path == ["api", "status"] and method == "GET":
            return self._json(world.prepare().status)
        if method == "GET" and path[:2] == ["api", "road"] and len(path) == 3:
            return self._road_asset(path[2], params, world)
        if path == ["api", "scenario-editor", "cutin"]:
            if method == "GET":
                return self._json(DEFAULT_CUTIN)
            if method == "POST":
                return self._json(run_cutin(self._body()))
        if len(path) == 3 and path[:2] == ["api", "scenario-editor"]:
            return self._handle_editor(method, path[2], world.prepare())
        if path == ["api", "sessions"] and method == "POST":
            payload = self._body(limit=2 * 1024 * 1024)
            if isinstance(payload, dict) and "model_id" in payload:
                from .model_hub import local

                local(self, method)
            return self._json(
                app.create_session(payload, world), status=HTTPStatus.CREATED
            )
        scoped = world if {"world", "version"} & params.keys() else None
        if method == "GET" and len(path) == 4 and path[:2] == ["api", "recordings"] and path[3] == "download":
            return self._recording_download(path[2], scoped)
        if path[:2] != ["api", "sessions"] or len(path) not in (3, 4):
            raise RequestError("endpoint not found", 404)
        if len(path) == 3 and method == "DELETE":
            app.delete_session(path[2], scoped)
            return self._write(204, b"", "application/json")
        with app.session(path[2], scoped) as session:
            return self._handle_session(method, path[3] if len(path) == 4 else None, params, session)

    def _handle_experiment(self, method, path, params, world):
        app = self.server.app
        if path == ["api", "experiments", "scan"] and method == "POST":
            return self._json(app.add_replay(world, self._body(), scan=True), 201)
        if path == ["api", "experiments", "inputs"] and method == "POST":
            if set(params) != {"world", "version"}:
                raise RequestError("input checks require a world ID and version")
            from .policy_api import check_inputs

            return self._write(
                200,
                check_inputs(world, self._body(), app.web),
                "text/html; charset=utf-8",
                (("Content-Disposition", 'attachment; filename="policy.html"'),),
            )
        if path == ["api", "experiments", "study"] and method in ("GET", "POST"):
            if set(params) != {"world", "version"}:
                raise RequestError("a study requires a versioned source world")
            from .study_api import handle

            return handle(self)
        if path == ["api", "experiments", "transfer"] and method == "POST":
            if not {"world", "version"} <= params.keys():
                raise RequestError("cross-world measurements require a world ID and version")
            summary, full = measure(world, self._body(), load_dynamics=app.load_dynamics)
            if full is not None:
                if summary["outcome"] == "completed":
                    summary["id"] = app.keep_replay(full)["id"]
                elif summary["outcome"] == "interrupted":
                    summary["failure"] = full
            return self._json(summary)
        if path == ["api", "comparisons"]:
            if method == "POST":
                return self._json(app.add_replay(world, self._body()), 201)
            if method == "GET":
                return self._json(world.proposed(params.get("path", [None])[0]))
        if method == "GET" and path[:2] == ["api", "comparisons"] and len(path) in (3, 4):
            report = app.replay(world, path[2])
            if len(path) == 3:
                return self._json(report)
            if path[3] == "npc.ply":
                asset = vehicle_asset("npc", tuple(report["actor_half_extents"]))
                return self._write(200, asset, "application/octet-stream")
            if path[3] == "pair.zip":
                return self._write(200, paired_view(world, report, params), "application/zip")
            if path[3] == "review.html":
                result = review(app.web, world, report, params, app.alignments.get(world.key))
                return self._write(
                    200,
                    result,
                    "text/html; charset=utf-8",
                    (("Content-Disposition", 'attachment; filename="roadworld-review.html"'),),
                )
            if path[3] == "crossings":
                return self._json(crossing_report(world, report, app.alignments.get(world.key)))
            if path[3] == "camera":
                coverage = {}
                jpeg, anchor = replay_camera(world, report, params, coverage_out=coverage)
                return self._write(
                    200,
                    jpeg,
                    "image/jpeg",
                    (
                        ("X-Actor-Anchor", json.dumps(anchor)),
                        ("X-View-Coverage", json.dumps(coverage, allow_nan=False, separators=(",", ":"))),
                    ),
                )
        raise RequestError("endpoint not found", 404)

    def _road_asset(self, asset, params, world):
        app = self.server.app
        if asset == "district":
            from .district.package import handle

            return handle(self, params, world)
        if asset == "scenery.glb":
            if not {"world", "version"} <= params.keys():
                raise RequestError("请指定道路与版本。", 409)
            return self._write(200, world.landscape(), "model/gltf-binary")
        if asset == "fit-review":
            from .visual_layers import handle

            return handle(self, params, world)
        if asset == "profile":
            return self._json(road_profile(world, params))
        if asset == "route":
            engine = world.prepare().engines
            if engine is None:
                raise RequestError("当前世界未就绪", 503)
            return self._json(engine.route.document() if engine.route is not None else None)
        if asset == "alignment":
            return self._json(app.alignments.get(world.key))
        if asset == "context-check":
            doc = app.depth_checks.get(world.key)
            if "samples" not in params:
                return self._json(doc)
            if params["samples"] != ["1"] or not doc:
                raise RequestError("没有匹配的深度检查样本", 404)
            try:
                raw = sample_bytes(app.evidence / (world.version + ".context-check.json"), doc)
            except (OSError, ValueError) as error:
                raise RequestError("深度样本与核验记录不一致", 409) from error
            return self._write(
                200,
                raw,
                "application/octet-stream",
                (("Content-Disposition", f'attachment; filename="{world.version}.context-check.npz"'),),
            )
        if asset == "appearance-check":
            doc = app.appearance_checks.get(world.key)
            if "samples" in params:
                if params["samples"] != ["1"] or "view" in params or not doc or "camera_shift" not in doc:
                    raise RequestError("没有匹配的机位错位样本", 404)
                try:
                    raw = pose_bytes(app.evidence / (world.version + ".appearance-check.json"), doc)
                except (OSError, ValueError) as error:
                    raise RequestError("机位对照样本与记录不一致", 409) from error
                return self._write(
                    200,
                    raw,
                    "application/octet-stream",
                    (
                        (
                            "Content-Disposition",
                            f'attachment; filename="{world.version}.appearance-check.pose.npz"',
                        ),
                    ),
                )
            if "view" not in params:
                return self._json(doc)
            values = params["view"]
            if len(values) != 1 or not re.fullmatch(r"[0-9]{1,8}", values[0]):
                raise RequestError("expected a single check view index")
            try:
                data = check_image(app.evidence, doc, int(values[0]))
            except FileNotFoundError as error:
                raise RequestError("没有该视角的对照图", 404) from error
            except (OSError, ValueError) as error:
                raise RequestError("对照图与核验记录不一致", 409) from error
            return self._write(200, data, "image/png")
        if asset == "preview":
            data = world.prepare().preview(app.web)
            if data and not world.manifest.get("splat_preview"):
                with app.lock:
                    app.preview_assets.update(
                        (app.web / name.lstrip("/")).resolve() for name in data["assets"].values()
                    )
            return self._json(data)
        if asset.startswith("splat-") and world.valid_splat(asset[6:], asset):
            if set(params) != {"world", "version"}:
                raise RequestError("预览需要世界标识和版本。", 409)
            return self._write(
                200,
                world.read_asset(asset).getvalue(),
                "image/png" if asset.endswith(".png") else "application/octet-stream",
            )
        if asset in ("ego.ply", "npc.ply"):
            return self._write(200, vehicle_asset(asset[:-4]), "application/octet-stream")
        if asset in ("mesh.ply", "points.ply"):
            return self._write(200, world.geometry(asset == "mesh.ply"), "application/octet-stream")
        if asset == "surfels.ply":
            return self._write(200, world.geometry(False, discs=True), "application/octet-stream")
        if asset == "context.ply":
            return self._write(200, world.visual_context(), "application/octet-stream")
        if asset == "cover.jpg":
            return self._write(200, world.cover(), "image/jpeg")
        if asset == "surface":
            try:
                x, y = (float(params[key][0]) for key in ("x", "y"))
                if not (isfinite(x) and isfinite(y)):
                    raise ValueError
            except (KeyError, ValueError):
                raise RequestError("x and y must be finite numbers in road coordinates") from None
            z, normal = world.surface.heights((x, y))
            return self._json(
                {
                    "position": [x, y, float(z)] if isfinite(z) else None,
                    "normal": normal.tolist() if isfinite(z) else None,
                }
            )
        raise RequestError("unknown road asset", 404)

    def _handle_editor(self, method, action, app):
        if app.engines is None:
            raise RequestError("road world is unavailable", 503)
        road_id = app.status["road"]["id"]
        height_at = app.engines.height_at
        if method == "GET" and action == "default":
            return self._json(default_document(app.engines))
        if method == "GET" and action == "coverage":
            return self._json({"id": road_id, "tiles": contact_tiles(app.surface)})
        if method == "GET" and action == "road":
            xml = export_reference_xodr(
                road_id, app.surface, app.engines.spawn[1], origin=app.engines.spawn[:2], yaw=app.engines.yaw
            )
            filename = (
                f'filename="{road_id}.xodr"'
                if re.fullmatch(r"[A-Za-z0-9._-]+", road_id)
                else "filename*=UTF-8''" + quote(road_id, safe="") + ".xodr"
            )
            return self._write(
                200, xml.encode(), "application/xml", (("Content-Disposition", f"attachment; {filename}"),)
            )
        if method == "POST" and action == "import":
            data = self._body()
            fields(data, ("xosc",))
            return self._json(import_xosc(data.get("xosc"), road_id, height_at))
        if method == "POST" and action == "export":
            return self._json({"xosc": export_xosc(editor_document(self._body()), road_id, height_at)})
        raise RequestError("endpoint not found", 404)

    def _recording_download(self, ident, world):
        if not re.fullmatch(r"[0-9a-f]{32}", ident):
            raise RequestError("unknown recording", 404)
        directory = (self.server.app.recordings / ident).resolve()
        if not directory.is_relative_to(self.server.app.recordings):
            raise RequestError("unknown recording", 404)
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise RequestError("unknown recording", 404) from error
        if world and (manifest.get("road_id") != world.key or manifest.get("world_version") != world.version):
            raise RequestError("recording belongs to another world or version", 409)
        if manifest["status"] != "saved":
            raise RequestError("recording has not been finalized", 409)
        archive, size = recording_zip(directory)
        with archive:
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f'attachment; filename="roadworld-camera-{ident}.zip"')
            self.end_headers()
            copyfileobj(archive, self.wfile)

    def _handle_session(self, method, action, params, session):
        run_id = params.get("run_id", [None])[0]
        if method == "POST" and action in ("advance", "reset"):
            return self._json(getattr(session, action)(self._body()))
        if method == "POST" and action == "recording":
            return self._json(session.start_recording(self._body()))
        if method == "POST" and action == "finish":
            return self._json(session.finish(self._body()))
        if method == "POST" and action == "control":
            return self._json(session.update_async(self._body()))
        if method == "GET":
            if action is None:
                return self._json(session.snapshot())
            if action == "trace":
                trace = session.trace(run_id)
                headers = ()
                if params.get("download") == ["1"]:
                    headers = (
                        ("Content-Disposition", f'attachment; filename="roadworld-{trace["run_id"]}.json"'),
                    )
                return self._json(trace, headers=headers)
            if action in ("camera", "lidar"):
                try:
                    sequence = int(params["sequence"][0]) if "sequence" in params else None
                except ValueError as error:
                    raise RequestError("sequence must be an integer") from error
                data = session.observation(action, sequence, run_id)
                if action == "camera":
                    return self._write(200, data, "image/jpeg")
                if params.get("format") == ["png"] or accepts_lidar_image(self.headers.get("Accept", "")):
                    from .lidar_preview import png

                    return self._write(200, png(data), "image/png", (("Vary", "Accept"),))
                return self._json(data, headers=(("Vary", "Accept"),))
        raise RequestError("endpoint or method not supported", 404)

    def _request(self):
        method = self.command
        try:
            origin = self.headers.get("Origin")
            if method != "GET" and origin is not None and urlsplit(origin).netloc != self.headers.get("Host"):
                raise RequestError("request origin does not match this simulator", 403)
            self._handle(method)
        except ComparisonStopped as error:
            self._json(error.report, error.status)
        except RequestError as error:
            self._json({"error": str(error)}, error.status)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            LOG.exception("Request failed: %s %s", method, self.path)
            self._json({"error": "internal simulation error, see service log"}, status=500)

    do_GET = do_POST = do_DELETE = _request

    def log_message(self, format_string, *args):
        LOG.debug(format_string, *args)


class Server(ThreadingHTTPServer):
    def __init__(self, address, app):
        super().__init__(address, Handler)
        self.app = app

    def server_close(self):
        super().server_close()
        self.app.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--evidence-dir", type=Path, help="local verified comparison bundles")
    parser.add_argument("--capture-example", type=Path, help="local synthetic capture template directory")
    parser.add_argument("--objects-dir", type=Path, help="local folder of audited rigid Gaussian object runs")
    parser.add_argument(
        "--layers-dir",
        type=Path,
        action="append",
        help="optional additional visual versions of installed roads",
    )
    parser.add_argument(
        "--traffic-dir", type=Path, help="private version-keyed reviewed traffic layers, localhost only"
    )
    parser.add_argument(
        "--mark-example", type=Path, help="explicit synthetic annotation exercise for localhost"
    )
    parser.add_argument(
        "--appearance-dir", type=Path, help="optional local masked RGBD packs, keyed by road digest"
    )
    parser.add_argument(
        "--returns-dir", type=Path, help="optional private fit-point indices for localhost inspection"
    )
    parser.add_argument("--worlds-dir", type=Path, help="trusted directory of additional local road packages")
    parser.add_argument("--gallery-dir", type=Path, action="append", default=[],
                        help="read-only package collection, separate from the writable library (repeatable)")
    parser.add_argument(
        "--build-mode",
        choices=("off", "session", "library"),
        default="off",
        help="local geometry previews with session storage or optional creation of new packages in --worlds-dir",
    )
    parser.add_argument(
        "--road", type=Path, help="primary world. A standalone --worlds-dir needs no default road"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="defaults to the checkpoint declared by the road manifest"
    )
    parser.add_argument("--camera-config", type=Path)
    parser.add_argument(
        "--components", type=Path, help="select renderer, simulator and/or control source from JSON"
    )
    parser.add_argument(
        "--camera-width", type=int, help="override the calibrated source camera width (96–3840)"
    )
    parser.add_argument("--recordings-dir", type=Path, default=DEFAULT_RECORDINGS)
    parser.add_argument("--lidar-mode", choices=("geometric", "physical"), default="geometric")
    parser.add_argument("--lidar-azimuth-steps", type=int, default=60)
    from .model_hub import endpoint

    parser.add_argument("--model-endpoint", type=endpoint, action="append", default=[],
                        help="allow this exact local policy URL for Model Hub registration")
    args = parser.parse_args(argv)
    if not 8 <= args.lidar_azimuth_steps <= 720:
        parser.error("--lidar-azimuth-steps must be in [8, 720]")
    if args.build_mode != "off" and (args.host != "127.0.0.1" or args.worlds_dir is None):
        parser.error("local builds require --host 127.0.0.1 and --worlds-dir")
    if args.mark_example and args.host != "127.0.0.1":
        parser.error("the annotation tutorial requires --host 127.0.0.1")
    if args.returns_dir and args.host != "127.0.0.1":
        parser.error("raw point inspection requires --host 127.0.0.1")
    if args.traffic_dir and args.host != "127.0.0.1":
        parser.error("annotated traffic requires --host 127.0.0.1")
    if args.objects_dir and args.host != "127.0.0.1":
        parser.error("vehicle appearances require --host 127.0.0.1")
    if args.layers_dir and args.host != "127.0.0.1":
        parser.error("visual layers require --host 127.0.0.1")
    if args.gallery_dir and (args.host != "127.0.0.1" or args.worlds_dir is None):
        parser.error("local galleries require --host 127.0.0.1 and --worlds-dir")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    from .components import component_config
    from functools import partial
    from .engines import open_dynamics, open_engines

    try:
        components = component_config(args.components)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.worlds_dir is not None and args.road is None:
        if args.checkpoint is not None or args.camera_config is not None:
            parser.error("a checkpoint or custom camera configuration needs an explicit --road")
        engines, status = None, {"ready": False, "catalog_only": True}
    else:
        engines, status = open_engines(
            args.road or DEFAULT_ROAD,
            args.checkpoint,
            args.camera_config,
            args.camera_width,
            args.lidar_azimuth_steps,
            components=components,
            appearance_dir=args.appearance_dir,
            lidar_mode=args.lidar_mode,
        )
        if not status["ready"]:
            LOG.error("Simulation initialization incomplete: %s", status["error"])

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    previous_handler = signal.signal(signal.SIGTERM, stop)
    try:

        def load_world(package, observations=args.appearance_dir):
            return open_engines(
                package,
                None,
                None,
                args.camera_width,
                args.lidar_azimuth_steps,
                components=components,
                appearance_dir=observations,
                lidar_mode=args.lidar_mode,
            )

        app = Application(
            engines,
            status,
            recordings=args.recordings_dir,
            library=args.worlds_dir,
            load_world=load_world,
            load_dynamics=partial(open_dynamics, components=components),
            evidence=args.evidence_dir,
            appearance=args.appearance_dir,
            renderer=components.get("renderer", {}).get("provider"),
            build_mode=args.build_mode,
            mark_example=args.mark_example,
            capture_loader=load_world,
            capture_example=args.capture_example,
            traffic_dir=args.traffic_dir,
            objects_dir=args.objects_dir,
            layers_dir=args.layers_dir,
            galleries=args.gallery_dir,
            model_endpoints=args.model_endpoint,
            returns=args.returns_dir,
        )
        from .lidar import LidarConfig
        from .scheduling import sensor_batches

        beams = len(LidarConfig.preview(azimuth_steps=args.lidar_azimuth_steps).beam_phase)
        with Server((args.host, args.port), app) as server, sensor_batches(beams):
            LOG.info("Serving roadworld at http://%s:%d", *server.server_address)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    main()
