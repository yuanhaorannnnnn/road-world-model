"""Local HTTP entry point for the driving UI and external planners."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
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
from urllib.parse import parse_qs, urlsplit

from .protocol import RequestError, choice, fields
from .cutin_editor import DEFAULT_CUTIN, run_cutin
from .runtime import ARCHIVED_TRACES, SCENARIOS, Session, VIEWS
from .scene import RoadSurface
from .scenario_editor import contact_tiles, default_document, editor_document
from .openx import export_reference_xodr, export_xosc, import_xosc
from .recording import recording_zip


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
    session: Session
    touched: float
    active: int = 0


class Application:
    def __init__(self, engines, status, web=ROOT / "web", *, recordings=DEFAULT_RECORDINGS):
        self.engines = engines
        self.status = {
            **status, "session_capacity": MAX_SESSIONS, "archived_traces_per_session": ARCHIVED_TRACES,
            "session_eviction_idle_s": RECENT_SESSION_S,
        }
        self.web = Path(web).resolve()
        self.recordings = Path(recordings).resolve()
        self.sessions = {}
        self.lock = Lock()

    @cached_property
    def road_surface(self):
        road = self.status.get("road", {})
        if not road.get("ready"):
            raise RequestError("road asset is not ready", 503)
        return RoadSurface(Path(road["path"]) / road["contact"]["coverage"])

    def create_session(self, payload):
        fields(payload, ("scenario", "view", "synchronous_mode", "asynchronous_mode", "editor"))
        scenario = choice(payload.get("scenario", "straight"), "scenario", (*SCENARIOS, "editor"))
        if (scenario == "editor") != ("editor" in payload):
            raise RequestError("editor data is required only for the editor scenario")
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
        if self.engines is None:
            raise RequestError(self.status["error"] or "simulation is unavailable", 503)
        with self.lock:
            evict = None
            if len(self.sessions) >= MAX_SESSIONS:
                evict = min((slot for slot in self.sessions.values() if not slot.active),
                            key=lambda slot: slot.touched, default=None)
                if evict is None:
                    raise RequestError("all session slots have active requests", 503)
                if monotonic() - evict.touched < RECENT_SESSION_S:
                    raise RequestError("all session slots were used recently, retry shortly", 503)
            try:
                session = Session(self.engines, scenario, view, synchronous_mode=synchronous_mode,
                                  asynchronous_mode=asynchronous_mode, recording_root=self.recordings, editor=editor)
            except RequestError:
                raise
            except Exception as error:
                raise RequestError(f"simulation session creation failed: {error}", 503) from error
            snapshot = session.snapshot()
            if evict is not None:
                self.sessions.pop(evict.session.session_id).session.close()
            self.sessions[session.session_id] = _SessionSlot(session, monotonic())
            return snapshot

    @contextmanager
    def session(self, session_id):
        with self.lock:
            try:
                slot = self.sessions[session_id]
            except KeyError as error:
                raise RequestError("unknown session", 404) from error
            slot.active += 1
        try:
            yield slot.session
        finally:
            with self.lock:
                slot.active -= 1
                slot.touched = monotonic()

    def delete_session(self, session_id):
        with self.lock:
            slot = self.sessions.get(session_id)
            if slot is None:
                raise RequestError("unknown session", 404)
            if slot.active:
                raise RequestError("session has active requests, retry after they finish", 409)
            del self.sessions[session_id]
        slot.session.close()

    def close(self):
        with self.lock:
            for slot in self.sessions.values():
                slot.session.close()
            self.sessions.clear()


class Handler(BaseHTTPRequestHandler):
    def _write(self, status, data, content_type, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _json(self, value, status=200, headers=()):
        data = json.dumps(value, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()
        self._write(status, data, "application/json; charset=utf-8", headers)

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 65536:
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
        if not file.is_relative_to(self.server.app.web) or not file.is_file():
            raise RequestError("file not found", 404)
        mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        self._write(200, file.read_bytes(), mime)

    def _handle(self, method):
        parsed = urlsplit(self.path)
        params = parse_qs(parsed.query)
        path = [segment for segment in parsed.path.split("/") if segment]
        if not path or path[0] != "api":
            if method == "GET":
                return self._file(parsed.path + "index.html" if parsed.path == "/scenario-editor/" else parsed.path)
            raise RequestError("method not allowed", 405)
        app = self.server.app
        if path == ["api", "status"] and method == "GET":
            return self._json(app.status)
        if path == ["api", "road", "surface"] and method == "GET":
            try:
                x, y = (float(params[key][0]) for key in ("x", "y"))
                if not (isfinite(x) and isfinite(y)):
                    raise ValueError
            except (KeyError, ValueError):
                raise RequestError("x and y must be finite numbers in road coordinates") from None
            z, normal = app.road_surface.heights((x, y))
            return self._json({"position": [x, y, float(z)] if isfinite(z) else None,
                               "normal": normal.tolist() if isfinite(z) else None})
        if path == ["api", "scenario-editor", "cutin"]:
            if method == "GET":
                return self._json(DEFAULT_CUTIN)
            if method == "POST":
                return self._json(run_cutin(self._body()))
        if len(path) == 3 and path[:2] == ["api", "scenario-editor"]:
            return self._handle_editor(method, path[2], app)
        if path == ["api", "sessions"] and method == "POST":
            return self._json(app.create_session(self._body()), status=HTTPStatus.CREATED)
        if method == "GET" and len(path) == 4 and path[:2] == ["api", "recordings"] and path[3] == "download":
            return self._recording_download(path[2])
        if path[:2] != ["api", "sessions"] or len(path) not in (3, 4):
            raise RequestError("endpoint not found", 404)
        if len(path) == 3 and method == "DELETE":
            app.delete_session(path[2])
            return self._write(204, b"", "application/json")
        with app.session(path[2]) as session:
            return self._handle_session(method, path[3] if len(path) == 4 else None, params, session)

    def _handle_editor(self, method, action, app):
        if app.engines is None:
            raise RequestError("road world is unavailable", 503)
        road_id = app.status["road"]["id"]
        height_at = app.engines.height_at
        if method == "GET" and action == "default":
            return self._json(default_document(app.engines))
        if method == "GET" and action == "coverage":
            return self._json({"id": road_id, "tiles": contact_tiles(app.road_surface)})
        if method == "GET" and action == "road":
            xml = export_reference_xodr(road_id, app.road_surface, app.engines.spawn[1])
            return self._write(200, xml.encode(), "application/xml",
                               (("Content-Disposition", f'attachment; filename="{road_id}.xodr"'),))
        if method == "POST" and action == "import":
            data = self._body()
            fields(data, ("xosc",))
            return self._json(import_xosc(data.get("xosc"), road_id, height_at))
        if method == "POST" and action == "export":
            return self._json({"xosc": export_xosc(editor_document(self._body()), road_id, height_at)})
        raise RequestError("endpoint not found", 404)

    def _recording_download(self, ident):
        if not re.fullmatch(r"[0-9a-f]{32}", ident):
            raise RequestError("unknown recording", 404)
        directory = self.server.app.recordings / ident
        try:
            manifest = json.loads((directory / "manifest.json").read_text())
        except FileNotFoundError as error:
            raise RequestError("unknown recording", 404) from error
        if manifest["status"] != "saved":
            raise RequestError("recording has not been finalized", 409)
        archive, size = recording_zip(directory)
        with archive:
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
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
                    headers = (("Content-Disposition", f'attachment; filename="roadworld-{trace["run_id"]}.json"'),)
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
    parser.add_argument("--road", type=Path, default=DEFAULT_ROAD)
    parser.add_argument("--checkpoint", type=Path, help="defaults to the checkpoint declared by the road manifest")
    parser.add_argument("--camera-config", type=Path)
    parser.add_argument("--components", type=Path, help="select renderer, simulator and/or control source from JSON")
    parser.add_argument("--camera-width", type=int, help="override the calibrated source camera width (96–1920)")
    parser.add_argument("--recordings-dir", type=Path, default=DEFAULT_RECORDINGS)
    parser.add_argument("--lidar-azimuth-steps", type=int, default=60)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    from .components import component_config
    from .engines import open_engines

    try:
        components = component_config(args.components)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    engines, status = open_engines(args.road, args.checkpoint, args.camera_config, args.camera_width,
                                   args.lidar_azimuth_steps, components=components)
    if not status["ready"]:
        LOG.error("Simulation initialization incomplete: %s", status["error"])
    def stop(_signum, _frame):
        raise KeyboardInterrupt

    previous_handler = signal.signal(signal.SIGTERM, stop)
    try:
        with Server((args.host, args.port), Application(engines, status, recordings=args.recordings_dir)) as server:
            LOG.info("Serving roadworld at http://%s:%d", *server.server_address)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    main()
