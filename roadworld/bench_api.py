"""Local evaluation API. No uploaded code, archive, filesystem path or training request."""

from shutil import copyfileobj

from .bench_jobs import preflight, LIMIT
from .bench_plan import normalize
from .protocol import RequestError, fields


def _archive(handler, job):
    with job.lock:
        if not job.checked:
            raise RequestError("全部试验与证据核对完成后即可下载。", 409)
        size = job.zip.stat().st_size
        stream = job.zip.open("rb")
    with stream:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/zip")
        handler.send_header("Content-Disposition", 'attachment; filename="roadworld-benchmark.zip"')
        handler.send_header("Content-Length", str(size))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        copyfileobj(stream, handler.wfile, length=1024 * 1024)


def handle(handler, method, path, params, world):
    if handler.server.server_address[0] != "127.0.0.1":
        raise RequestError("评测队列仅在本机 Studio 服务开放。", 403)
    if set(params) != {"world", "version"} or any(len(v) != 1 for v in params.values()):
        raise RequestError("请固定场景的来源世界与版本。", 409)
    app = handler.server.app
    runs = app.benchmarks
    if method == "GET" and not path:
        return handler._json(dict(jobs=runs.recent(world), limit=LIMIT))
    if method == "POST":
        if handler.headers.get_content_type() != "application/json":
            raise RequestError("请使用 JSON 提交评测计划。", 415)
        if not path or path == ["preview"]:
            body = handler._body(limit=4 * 1024 * 1024)
            with app.lock:
                catalog = dict(app.worlds)
            if path:
                plan = normalize(body, catalog)
                if plan["origin"]["id"] != world.key:
                    raise RequestError("来源世界不符。", 409)
                return handler._json(dict(plan=plan, spec=preflight(plan)))
            return handler._json(runs.start(world, body, catalog).describe(), 201)
        body = handler._body()
    if not path:
        raise RequestError("请选择一份评测计划。", 404)
    job = runs.get(path[0], world)
    operation = path[1:]
    if method == "GET":
        if not operation:
            return handler._json(job.describe())
        if operation == ["plan"]:
            return handler._json(
                job.store.plan,
                headers=(("Content-Disposition", 'attachment; filename="evaluation-plan.json"'),),
            )
        if operation == ["evidence.zip"]:
            return _archive(handler, job)
        if (
            len(operation) == 4
            and operation[0] in ("trace", "data")
            and all(0 < len(v) < 5 and v.isascii() and v.isdigit() for v in operation[1:])
        ):
            args = tuple(int(v) for v in operation[1:])
            with job.lock:
                if operation[0] == "trace":
                    record = job.series(*args)
                else:
                    data = job.read(job.index(*args))
            if operation[0] == "trace":
                return handler._json(record)
            return handler._json(
                data, headers=(("Content-Disposition", 'attachment; filename="trial.json"'),)
            )
    if method == "DELETE" and not operation:
        runs.discard(job)
        return handler._json(dict(discarded=True))
    if method == "POST":
        if operation == ["open"]:
            if not app.futures.compute.acquire(blocking=False):
                raise RequestError("本机正在核对另一条轨迹。", 409)
            try:
                with job.lock:
                    return handler._json(job.open(app, body), 201)
            finally:
                app.futures.compute.release()
        fields(body, ())
        if operation == ["pause"]:
            job.pause()
            return handler._json(job.describe())
        if operation == ["resume"]:
            runs.resume(job)
            return handler._json(job.describe())
    raise RequestError("没有这项评测操作。", 404)
