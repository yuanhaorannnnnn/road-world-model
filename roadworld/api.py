"""Local HTTP entry point for the driving UI and external planners."""

import argparse
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from .runtime import ARCHIVED_TRACES, RequestError, SCENARIOS, Session, VIEWS, choice, fields


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROAD = ROOT / "assets" / "waymo002-v1"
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


class Application:
    def __init__(self, engines, status, web=ROOT / "web"):
        self.engines = engines
        self.status = {
            **status, "session_capacity": MAX_SESSIONS, "archived_traces_per_session": ARCHIVED_TRACES,
            "session_eviction_idle_s": RECENT_SESSION_S,
        }
        self.web = Path(web).resolve()
        self.sessions = {}
        self.active = {}
        self.touched = {}
        self.lock = Lock()

    def create_session(self, payload):
        fields(payload, ("scenario", "view"))
        scenario = choice(payload.get("scenario", "straight"), "scenario", SCENARIOS)
        view = choice(payload.get("view", "chase"), "view", VIEWS)
        if self.engines is None:
            raise RequestError(self.status["error"] or "simulation is unavailable", 503)
        with self.lock:
            evict = None
            if len(self.sessions) >= MAX_SESSIONS:
                idle = self.touched.keys() - self.active.keys()
                if not idle:
                    raise RequestError("all session slots have active requests", 503)
                evict = min(idle, key=self.touched.__getitem__)
                if monotonic() - self.touched[evict] < RECENT_SESSION_S:
                    raise RequestError("all session slots were used recently, retry shortly", 503)
            try:
                session = Session(self.engines, scenario, view)
            except Exception as error:
                raise RequestError(f"PhysX session creation failed: {error}", 503) from error
            snapshot = session.snapshot()
            if evict is not None:
                self.sessions.pop(evict).close()
                del self.touched[evict]
            self.sessions[session.session_id] = session
            self.touched[session.session_id] = monotonic()
            return snapshot

    @contextmanager
    def session(self, session_id):
        with self.lock:
            try:
                session = self.sessions[session_id]
            except KeyError as error:
                raise RequestError("unknown session", 404) from error
            self.active[session_id] = self.active.get(session_id, 0) + 1
        try:
            yield session
        finally:
            with self.lock:
                self.active[session_id] -= 1
                if not self.active[session_id]:
                    del self.active[session_id]
                self.touched[session_id] = monotonic()

    def delete_session(self, session_id):
        with self.lock:
            if session_id in self.active:
                raise RequestError("session has active requests, retry after they finish", 409)
            session = self.sessions.pop(session_id, None)
            self.touched.pop(session_id, None)
        if session is None:
            raise RequestError("unknown session", 404)
        session.close()

    def close(self):
        with self.lock:
            for session in self.sessions.values():
                session.close()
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
                return self._file(parsed.path)
            raise RequestError("method not allowed", 405)
        app = self.server.app
        if path == ["api", "status"] and method == "GET":
            return self._json(app.status)
        if path == ["api", "sessions"] and method == "POST":
            return self._json(app.create_session(self._body()), status=HTTPStatus.CREATED)
        if path[:2] != ["api", "sessions"] or len(path) not in (3, 4):
            raise RequestError("endpoint not found", 404)
        if len(path) == 3 and method == "DELETE":
            app.delete_session(path[2])
            return self._write(204, b"", "application/json")
        with app.session(path[2]) as session:
            return self._handle_session(method, path, params, session)

    def _handle_session(self, method, path, params, session):
        run_id = params.get("run_id", [None])[0]
        if len(path) == 3:
            if method == "GET":
                return self._json(session.snapshot())
        else:
            action = path[3]
            if method == "POST" and action == "advance":
                return self._json(session.advance(self._body()))
            if method == "POST" and action == "reset":
                return self._json(session.reset(self._body()))
            if method == "GET" and action == "trace":
                trace = session.trace(run_id)
                headers = ()
                if params.get("download") == ["1"]:
                    headers = (("Content-Disposition", f'attachment; filename="roadworld-{trace["run_id"]}.json"'),)
                return self._json(trace, headers=headers)
            if method == "GET" and action in ("camera", "lidar"):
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

    def _request(self, method):
        try:
            if method != "GET" and "Origin" in self.headers:
                origin = urlsplit(self.headers["Origin"])
                if origin.netloc != self.headers.get("Host"):
                    raise RequestError("request origin does not match this simulator", 403)
            self._handle(method)
        except RequestError as error:
            self._json({"error": str(error)}, error.status)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            LOG.exception("Request failed: %s %s", method, self.path)
            self._json({"error": "internal simulation error, see service log"}, status=500)

    def do_GET(self):
        self._request("GET")

    def do_POST(self):
        self._request("POST")

    def do_DELETE(self):
        self._request("DELETE")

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
    parser.add_argument("--camera-width", type=int, default=480)
    parser.add_argument("--lidar-azimuth-steps", type=int, default=60)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    from .engines import open_engines

    engines, status = open_engines(args.road, args.checkpoint, args.camera_config, args.camera_width, args.lidar_azimuth_steps)
    if not status["ready"]:
        LOG.error("Simulation initialization incomplete: %s", status["error"])
    with Server((args.host, args.port), Application(engines, status)) as server:
        LOG.info("Serving roadworld at http://%s:%d", *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
