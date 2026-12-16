"""HTTP adapter for local world authoring, isolated from live driving routes."""

import json
from urllib.parse import unquote

from .protocol import RequestError
from .point_import import MAX_UPLOAD


def handle(handler, method, path):
    workshop = handler.server.app.workshop
    if method == "GET" and not path:
        return handler._json(workshop.config() if workshop else {"mode": "off"})
    if not workshop:
        raise RequestError("本服务未开启世界构建。", 404)
    # A normal Studio page sends a same-origin POST to its own loopback port.
    # Do not accept mutating requests via another host or an embedded form.
    port = handler.server.server_address[1]
    host = handler.headers.get("Host", "")
    if host not in (f"127.0.0.1:{port}", f"localhost:{port}") or handler.client_address[0] != "127.0.0.1":
        raise RequestError("构建台仅限本机回环地址访问。", 403)
    if method != "GET" and handler.headers.get("Origin") != "http://" + host:
        raise RequestError("请从当前工作区打开构建台。", 403)
    if not path and method == "POST":
        media = handler.headers.get_content_type()
        if media == "application/json":
            spec = handler._body()
            if not isinstance(spec, dict) or "design" not in spec:
                raise RequestError("请提供参数化道路设计。")
            return handler._json(workshop.stage(spec), 201)
        if media != "application/octet-stream":
            raise RequestError("请使用点云 NPZ 文件。", 415)
        try:
            header = handler.headers["X-Roadworld-Spec"]
            if not header or len(header) > 8192:
                raise ValueError
            spec = json.loads(unquote(header, errors="strict"))
            length = int(handler.headers["Content-Length"])
        except (ValueError, TypeError, UnicodeError) as e:
            raise RequestError("缺少有效的点云说明。") from e
        if not 1 <= length <= MAX_UPLOAD:
            raise RequestError("文件须在 32 MiB 以内。", 413)
        return handler._json(workshop.stage(spec, handler.rfile.read(length)), 201)
    if len(path) == 1 and method == "DELETE":
        workshop.discard(path[0])
        return handler._write(204, b"", "application/octet-stream")
    if len(path) == 2 and method == "GET":
        raw, media = workshop.read(*path)
        return handler._write(200, raw, media)
    if len(path) == 2 and method == "POST" and path[1] == "register":
        if handler.headers.get_content_type() != "application/json":
            raise RequestError("请使用 JSON 确认世界版本。", 415)
        return handler._json(workshop.register(path[0], handler._body()), 201)
    raise RequestError("未找到构建资源。", 404)
