"""One bounded local worker. A job is downloadable only after independent readback."""

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import logging
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from threading import Event, Lock
from uuid import uuid4
from zipfile import ZipFile

from PIL import Image

from .model_hub import local
from .protocol import RequestError
from .synthesize import bindings, generate, verify


class Job:
    def __init__(self, total):
        self.id = uuid4().hex
        self.lock = Lock()
        self.cancel = Event()
        self.tmp = TemporaryDirectory(prefix="roadworld-synth-")
        self.root = Path(self.tmp.name) / "dataset"
        self.archive = Path(self.tmp.name) / "export.zip"
        self.state = dict(id=self.id, status="queued", completed=0, total=total)

    def describe(self, detail=True):
        with self.lock:
            return {k: v for k, v in self.state.items() if detail or k != "preview"}

    def stop(self):
        with self.lock:
            if self.state["status"] in ("running", "queued", "verifying"):
                self.cancel.set()
                self.state["status"] = "cancelling"

    def progress(self, n, key, frame):
        update = dict(completed=n)
        if frame and "preview" not in self.state:
            view = next(iter(frame["cameras"]))
            data = BytesIO()
            with Image.open(self.root / key / view / "rgb.png") as image:
                image.thumbnail((360, 240))
                image.save(data, format="JPEG")
            update["preview"] = dict(
                id=key,
                view=view,
                jpeg_base64=b64encode(data.getvalue()).decode(),
                camera=frame["cameras"][view],
                boxes=frame["boxes"],
                time_s=frame["time_s"],
                low_support=frame["low_support"],
            )
        with self.lock:
            self.state.update(update)

    def run(self, recipe, catalog, appearance, models=None):
        try:
            with self.lock:
                if self.cancel.is_set():
                    raise InterruptedError
                self.state.update(status="running")
            report = generate(
                recipe,
                catalog,
                self.root,
                appearance=appearance,
                models=models,
                progress=self.progress,
                cancel=self.cancel.is_set,
            )
            with self.lock:
                self.state.update(status="verifying")
            result = verify(self.root)
            with ZipFile(self.archive, "x") as archive:
                for p in sorted(self.root.rglob("*")):
                    if self.cancel.is_set():
                        raise InterruptedError
                    if p.is_file():
                        archive.write(p, p.relative_to(self.root).as_posix())
            with self.lock:
                if self.cancel.is_set():
                    raise InterruptedError
                self.state.update(
                    status="completed",
                    **result,
                    samples_per_s=report["samples_per_s"],
                    download=f"/api/synthesize/jobs/{self.id}/download",
                )
        except InterruptedError:
            with self.lock:
                self.state.update(status="cancelled")
        except Exception as exc:
            logging.getLogger(__name__).exception("synthesis failed: %s", self.id)
            with self.lock:
                self.state.update(
                    status="failed",
                    error=str(exc) if isinstance(exc, ValueError) else "synthesis failed, see service log",
                )
        finally:
            if self.state["status"] != "completed":
                self.tmp.cleanup()
            else:
                from shutil import rmtree

                rmtree(self.root)


class Queue:
    def __init__(self, appearance, models=None):
        self.appearance = appearance
        self.models = models
        self.jobs = {}
        self.lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="synthesize")

    def submit(self, recipe, catalog):
        grid = bindings(recipe, catalog)
        if "model" in recipe:
            if self.models is None:
                raise RequestError("model hub unavailable", 503)
            m = recipe["model"]
            entry = next((item for item in self.models.list() if item["id"] == m["id"]), None)
            if not entry:
                raise RequestError("unknown model", 404)
            if entry["sha256"] != m["sha256"]:
                raise RequestError("model version mismatch", 409)
        total = len(grid) * recipe["frames_per_variant"]
        # Bound the HTTP spool separately from operator-run CLI jobs.
        pixels = (
            sum(v["width"] ** 2 for v, _ in grid)
            * recipe["frames_per_variant"]
            * len(recipe.get("cameras", ["front"]))
        )
        if pixels > 250_000_000 or total * recipe.get("lidar_steps", 60) > 250_000:
            raise RequestError("HTTP export too large, use the batch CLI", 413)
        with self.lock:
            if len(self.jobs) >= 8:
                expired = next(
                    (
                        k
                        for k, j in self.jobs.items()
                        if j.describe()["status"] in ("cancelled", "failed", "completed")
                    ),
                    None,
                )
                if not expired:
                    raise RequestError("queue full", 429)
                self.jobs.pop(expired).tmp.cleanup()
            job = Job(total)
            job.state["lidar_mode"] = recipe.get("lidar_mode", "geometric")
            self.jobs[job.id] = job
            self.worker.submit(job.run, recipe, catalog, self.appearance, self.models)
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
    queue = app.synthesis
    if path == ["jobs"] and method == "POST":
        with app.lock:
            catalog = dict(app.worlds)
        return handler._json(queue.submit(handler._body(limit=1024 * 1024), catalog), 202)
    stream = None
    with queue.lock:
        if path == ["jobs"] and method == "GET":
            result = dict(jobs=[j.describe(False) for j in reversed(queue.jobs.values())])
        elif len(path) >= 2 and path[0] == "jobs" and path[1] in queue.jobs:
            job = queue.jobs[path[1]]
            if method == "POST" and path[2:] == ["cancel"]:
                handler._body()
                job.stop()
            elif method == "GET" and path[2:] == ["download"]:
                if job.describe()["status"] != "completed":
                    raise RequestError("export unavailable", 409)
                size = job.archive.stat().st_size
                stream = job.archive.open("rb")
            elif method != "GET" or path[2:]:
                raise RequestError("unknown job operation", 404)
            result = job.describe()
        else:
            raise RequestError("unknown synthesis job", 404)
    if stream is None:
        return handler._json(result)
    with stream:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/zip")
        handler.send_header("Content-Disposition", 'attachment; filename="roadworld-dataset.zip"')
        handler.send_header("Content-Length", str(size))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        copyfileobj(stream, handler.wfile, length=1024 * 1024)
