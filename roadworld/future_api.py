"""Version-scoped, local counterfactual workspaces for the existing Studio server."""

from collections import OrderedDict
import json
from threading import Lock

from .future_export import archive, restore
from .futures import Futures
from .protocol import RequestError, fields


class BranchLibrary:
    def __init__(self):
        self.lock = Lock()
        self.compute = Lock()
        self.labs = OrderedDict()

    def remember(self, lab):
        with self.lock:
            self.labs[lab.token] = lab
            self._bound()
        return lab

    def _bound(self):
        def total():
            return sum(len(n.result.frames) for lab in self.labs.values() for n in list(lab.nodes.values()))

        while len(self.labs) > 1 and (len(self.labs) > 6 or total() > 90_000):
            self.labs.popitem(last=False)

    def find(self, token, world):
        with self.lock:
            lab = self.labs.get(token)
            if not lab or lab.world is not world or lab.version != world.version:
                raise RequestError("分支已过期或与当前道路版本不一致。请用复跑清单重新创建。", 404)
            self.labs.move_to_end(token)
            return lab

    def recent(self, world):
        with self.lock:
            return [
                dict(
                    id=l.token,
                    nodes=len(l.nodes),
                    name=l.nodes["base"].name,
                    scenario=l.scene["scenario"],
                    time_ms=l.nodes["base"].action["at_ms"],
                )
                for l in reversed(self.labs.values())
                if l.world is world and l.version == world.version
            ]


def _attachment(handler, doc, filename):
    return handler._json(doc, headers=(("Content-Disposition", f'attachment; filename="{filename}"'),))


def create(app, world, path, body):
    if path == ["live"]:
        fields(body, ("session", "run_id", "tick", "future_ms"))
        key = body.pop("session", None)
        if not isinstance(key, str):
            raise RequestError("缺少驾驶会话。")
        with app.session(key, world) as session:
            return Futures.from_session(world, session, body)
    engine = world.for_dynamics(app.load_dynamics).engines
    if path == ["restore"]:
        return restore(world, engine, body)
    if path == ["replay"]:
        fields(body, ("run",))
        if not isinstance(body.get("run"), str):
            raise RequestError("请选择切入对照记录。")
        return Futures.from_replay(world, engine, app.replay(world, body["run"]))
    if not path:
        return Futures.start(world, engine, body)
    raise RequestError("没有这条分支记录。", 404)


def handle(handler, method, path, params, world):
    app = handler.server.app
    library = app.futures
    image = len(path) == 3 and path[2] == "camera.jpg"
    if (
        not {"world", "version"} <= params.keys()
        or set(params) - {"world", "version"} - ({"view", "ms"} if image else set())
        or any(len(values) != 1 for values in params.values())
    ):
        raise RequestError("请给出确切的世界版本和取景参数。", 409)
    if method == "POST":
        if handler.headers.get_content_type() != "application/json":
            raise RequestError("请使用 JSON 提交分支输入。", 415)
        body = handler._body(
            limit=4 * 1024 * 1024 if path == ["restore"] else 2 * 1024 * 1024 if not path else 65536
        )
        if not library.compute.acquire(blocking=False):
            raise RequestError("本机正在核对另一条轨迹。", 409)
        try:
            if len(path) == 2 and path[1] == "branch":
                lab = library.find(path[0], world)
                lab.fork(body)
                library.remember(lab)
            else:
                lab = library.remember(create(app, world, path, body))
            return handler._json(lab.describe(), 201)
        finally:
            library.compute.release()
    if method == "GET":
        if not path:
            return handler._json(library.recent(world))
        lab = library.find(path[0], world)
        if len(path) == 1:
            return handler._json(lab.describe())
        if len(path) == 2 and path[1] == "plan":
            return _attachment(handler, lab.plan(), "roadworld-futures.json")
        if len(path) == 2 and path[1] == "archive":
            return handler._write(
                200,
                archive(lab),
                "application/zip",
                (("Content-Disposition", 'attachment; filename="roadworld-futures.zip"'),),
            )
        if len(path) == 3:
            node = lab.get(path[1])
            if path[2] == "frames":
                return handler._json(dict(id=node.key, frames=node.result.frames))
            if path[2] == "evidence":
                return handler._json(
                    dict(**node.describe(), actuation=node.result.inputs, scans=node.result.scans)
                )
            if image:
                value = params.get("ms", [""])[0]
                if not value.isascii() or not value.isdigit() or len(value) > 6:
                    raise RequestError("取景需要整数毫秒。")
                data, meta = lab.camera(node.key, int(value), params.get("view", ["chase"])[0])
                return handler._write(
                    200,
                    data,
                    "image/jpeg",
                    (("X-Roadworld-Frame", json.dumps(meta, allow_nan=False, separators=(",", ":"))),),
                )
    raise RequestError("没有这条分支记录。", 404)
