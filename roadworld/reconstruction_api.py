"""Local data-only endpoints. The CLI selects all worker and output locations."""

from .capture_bundle import MAX_ARCHIVE
from .protocol import RequestError


def local_request(handler, method):
    host = handler.headers.get("Host", "")
    port = handler.server.server_address[1]
    if host not in (f"localhost:{port}", f"127.0.0.1:{port}") or handler.client_address[0] != "127.0.0.1":
        raise RequestError("只允许从本机工作区打开。", 403)
    if method != "GET" and handler.headers.get("Origin") != "http://" + host:
        raise RequestError("请从本机工作区操作。", 403)


def handle(handler, method, path):
    local_request(handler, method)
    jobs = handler.server.app.reconstructions
    if method == "GET" and not path:
        return handler._json(jobs.config() if jobs else dict(mode="off"))
    if not jobs:
        raise RequestError("该工作区未开启相机重建。", 404)
    if method == "GET":
        if path == ["example.zip"]:
            return handler._write(
                200,
                jobs.example_file(),
                "application/zip",
                (("Content-Disposition", 'attachment; filename="roadworld-capture.zip"'),),
            )
        if len(path) == 1:
            return handler._json(jobs.describe(path[0]))
        if len(path) == 2 and path[1] == "survey.f32":
            return handler._write(200, jobs.points(path[0]), "application/octet-stream")
        if len(path) == 2 and path[1] == "report":
            return handler._json(
                jobs.report(path[0]),
                headers=(("Content-Disposition", 'attachment; filename="reconstruction.json"'),),
            )
        if (len(path) == 3 and path[1] == "source") or (len(path) == 4 and path[1] == "sample"):
            return handler._write(200, jobs.image(*path), "image/jpeg")
    if method == "DELETE" and len(path) == 1:
        jobs.discard(path[0])
        return handler._write(204, b"", "application/octet-stream")
    if method == "POST":
        if path == ["inspect"]:
            if handler.headers.get_content_type() != "application/octet-stream":
                raise RequestError("请选择采集 ZIP 文件。", 415)
            try:
                size = int(handler.headers["Content-Length"])
            except (ValueError, TypeError) as error:
                raise RequestError("缺少采集包大小。") from error
            if not 0 < size <= MAX_ARCHIVE:
                raise RequestError("请使用 256 MiB 以内的采集包。", 413)
            digest = handler.headers.get("X-Roadworld-Digest")
            return handler._json(jobs.inspect(handler.rfile.read(size), digest), 201)
        if handler.headers.get_content_type() != "application/json":
            raise RequestError("请使用 JSON 确认参数。", 415)
        body = handler._body()
        if path == ["train"]:
            return handler._json(jobs.train(body), 202)
        if len(path) == 2:
            key, action = path
            if action == "build":
                return handler._json(jobs.begin(key, body), 202)
            if action == "register":
                return handler._json(jobs.register(key, body), 201)
            if action in ("stop", "resume") and body == {}:
                return handler._json(jobs.control(key, action), 202)
    raise RequestError("没有这个重建资源。", 404)
