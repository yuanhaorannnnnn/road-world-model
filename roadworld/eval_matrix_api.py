"""Bounded, serial local evaluation and verified offline downloads."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import logging
from pathlib import Path
from shutil import copyfileobj, rmtree
from tempfile import TemporaryDirectory
from threading import Event, Lock
from uuid import uuid4

from .eval_matrix import bindings, counts, generate
from .eval_evidence import pack, verify
from .model_hub import local
from .protocol import RequestError


class Job:
    def __init__(self, n):
        self.id = uuid4().hex
        self.lock = Lock()
        self.cancel = Event()
        self.tmp = TemporaryDirectory(prefix="roadworld-eval-")
        self.root = Path(self.tmp.name) / "evidence"
        self.archive = Path(self.tmp.name) / "matrix.zip"
        self.state = dict(
            id=self.id, status="queued", completed=0, total=n, cells=[], counts=counts([]), divergences=[]
        )

    def describe(self):
        with self.lock:
            return deepcopy(self.state)

    def stop(self):
        with self.lock:
            if self.state["status"] in ("queued", "running", "verifying"):
                self.cancel.set()
                self.state.update(status="cancelling")

    def progress(self, cell):
        with self.lock:
            self.state["cells"].append(cell)
            self.state["counts"][cell["status"]] += 1
            self.state["completed"] += 1

    def update(self, status, **fields):
        with self.lock:
            if self.cancel.is_set():
                raise InterruptedError
            self.state.update(status=status, **fields)

    def run(self, spec, catalog, hub, appearance):
        try:
            self.update("running")
            result = generate(
                spec,
                catalog,
                hub,
                self.root,
                appearance=appearance,
                cancel=self.cancel.is_set,
                progress=self.progress,
            )
            self.update("verifying")
            pack(self.root, self.archive, self.cancel.is_set)
            check = verify(self.archive)
            rmtree(self.root / "traces")
            if (self.root / "pairs").exists():
                rmtree(self.root / "pairs")
            url = "/api/evaluate/jobs/" + self.id
            self.update(
                "completed",
                divergences=result["divergences"],
                report=url + "/report.html",
                download=url + "/download",
                manifest_sha256=check["manifest_sha256"],
            )
        except InterruptedError:
            with self.lock:
                self.state.update(status="cancelled")
        except Exception:
            logging.getLogger(__name__).exception("evaluation failed: %s", self.id)
            with self.lock:
                self.state.update(status="failed", error="evaluation failed; check service log")
        finally:
            if self.state["status"] != "completed":
                self.tmp.cleanup()


class Queue:
    def __init__(self, appearance):
        self.appearance = appearance
        self.lock = Lock()
        self.jobs = {}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluate")

    def submit(self, spec, catalog, hub):
        rows = bindings(spec, catalog, hub)
        frames = sum(round(s["duration_s"] * 1000 + 99) // 100 for _, s, _ in rows)
        if (
            frames * spec.get("width", 512) ** 2 > 800_000_000
            or frames * spec.get("lidar_steps", 120) > 400_000
        ):
            raise RequestError("HTTP evaluation too large; use CLI", 413)
        with self.lock:
            if len(self.jobs) >= 8:
                old = next(
                    (
                        k
                        for k, j in self.jobs.items()
                        if j.describe()["status"] in ("completed", "failed", "cancelled")
                    ),
                    None,
                )
                if not old:
                    raise RequestError("queue full", 429)
                self.jobs.pop(old).tmp.cleanup()
            job = Job(len(rows))
            job.state["lidar_mode"] = spec.get("lidar_mode", "geometric")
            self.jobs[job.id] = job
            self.worker.submit(job.run, spec, catalog, hub, self.appearance)
            return job.describe()

    def close(self):
        with self.lock:
            jobs = list(self.jobs.values())
            for job in jobs:
                job.stop()
        self.worker.shutdown(wait=True)
        for job in jobs:
            job.tmp.cleanup()


def handle(handler, method, path):
    local(handler, method)
    app = handler.server.app
    queue = app.evaluation
    if method == "POST" and path == ["jobs"]:
        spec = handler._body(limit=1024**2)
        with app.lock:
            catalog = dict(app.worlds)
        return handler._json(queue.submit(spec, catalog, app.models), 202)
    if method == "POST" and path[2:] == ["cancel"]:
        handler._body()
    stream = None
    with queue.lock:
        if path == ["jobs"] and method == "GET":
            result = dict(jobs=[j.describe() for j in reversed(queue.jobs.values())])
        elif len(path) >= 2 and path[0] == "jobs" and path[1] in queue.jobs:
            job = queue.jobs[path[1]]
            if method == "POST" and path[2:] == ["cancel"]:
                job.stop()
            elif method == "GET" and path[2:] in (["download"], ["report.html"]):
                if job.describe()["status"] != "completed":
                    raise RequestError("report unavailable", 409)
                zipped = path[-1] == "download"
                file = job.archive if zipped else job.root / "report.html"
                size = file.stat().st_size
                stream = file.open("rb")
            elif path[2:] or method != "GET":
                raise RequestError("unknown evaluation operation", 404)
            result = job.describe()
        else:
            raise RequestError("unknown evaluation job", 404)
    if stream is None:
        return handler._json(result)
    with stream:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/zip" if zipped else "text/html; charset=utf-8")
        if zipped:
            handler.send_header("Content-Disposition", 'attachment; filename="roadworld-matrix.zip"')
        handler.send_header("Content-Length", str(size))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.end_headers()
        copyfileobj(stream, handler.wfile)
