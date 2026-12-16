"""Isolated local drafts for Studio. A preview never enters the catalog by itself."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
from threading import Lock
from uuid import uuid4
from zipfile import ZipFile, ZipInfo

import numpy as np

from .maneuver import DEFAULTS as MANEUVER
from .point_import import MAX_UPLOAD, construct, point_archive, specification
from .protocol import RequestError, fields
from .road_design import DEFAULTS, LIMITS, make_road
from .worlds import World, read_package


@dataclass
class Draft:
    token: str
    folder: tempfile.TemporaryDirectory
    description: dict
    spec: dict
    world: World
    registered: str | None = None

    def metadata(self):
        info = self.world.describe()
        road = self.world.manifest
        path = np.asarray(json.loads(self.world.read_asset(road["calibration"]).read())["route_xyz_m"])
        spawn = np.array([info["spawn"]["x_m"], info["spawn"]["y_m"]])
        at = int(np.argmin(np.linalg.norm(path[:, :2] - spawn, axis=1)))
        remainder = np.linalg.norm(np.diff(path[at:, :2], axis=0), axis=1).sum()
        covered = np.isfinite(self.world.surface.heights(path[:, :2])[0])
        return dict(
            ticket=self.token,
            world=info,
            inputs=self.description,
            spec=self.spec,
            storage=self.registered,
            reference_xy=path[:, :2].tolist(),
            remaining_m=float(remainder),
            supported_samples=int(covered.sum()),
            # A necessary route length, not a guarantee that the surface is supported.
            nominal_reach_m=MANEUVER["distance_m"] + MANEUVER["speed_mps"] * MANEUVER["duration_s"],
        )

    def example(self):
        if "design" not in self.spec:
            raise RequestError("未保留上传的原始点云。", 404)
        raw = point_archive(make_road(self.spec["design"]))
        if sha256(raw).hexdigest() != self.description["sha256"]:
            raise RequestError("参数化点云版本已变化，请重新构建。", 409)
        return raw

    def files(self):
        doc = self.world.manifest
        for key in sorted(doc["derived_sha256"]):
            if Path(key).name != key or key.startswith("."):
                raise RequestError("生成文件名无效。", 409)
            yield key, self.world.read_asset(key).getvalue()
        raw = (self.world.package / "manifest.json").read_bytes()
        if sha256(raw).hexdigest() != self.world.version:
            raise RequestError("预览版本已改变，请重新构建。", 409)
        yield "manifest.json", raw

    def archive(self):
        result = BytesIO()
        with ZipFile(result, "w") as out:
            for name, data in self.files():
                out.writestr(ZipInfo(self.world.key + "/" + name), data)
        return result.getvalue()


class Workshop:
    """Only locally built point worlds have write or download tickets.

    A single build at a time bounds simultaneous decoding, grid construction
    and physics activation. Existing sessions are not locked during the build.
    """

    def __init__(self, app, loader, mode):
        self.app = app
        self.loader = loader
        self.mode = mode
        self.drafts = {}
        self.lock = Lock()
        self.closed = False

    def config(self):
        from .scenery.package import STYLES

        return dict(mode=self.mode, max_file_bytes=MAX_UPLOAD, design=DEFAULTS, limits=LIMITS, scenery=STYLES)

    def _unique(self, key):
        if key in self.app.worlds:
            raise RequestError("世界库中已存在这个标识，请改用新标识。", 409)

    def stage(self, options, raw=b""):
        spec = specification(options)
        if not self.lock.acquire(blocking=False):
            raise RequestError("另一个道路包正在处理，请稍后重试。", 409)
        try:
            if self.closed:
                raise RequestError("工作区已关闭。", 503)
            self._unique(spec["id"])
            token = uuid4().hex
            folder = tempfile.TemporaryDirectory(prefix="roadworld-local-")
            try:
                package = Path(folder.name) / "package"
                summary = construct(package, spec, raw)
                world = read_package(package, self.loader)
                draft = Draft(token, folder, summary, spec, world)
                description = draft.metadata()
                self.drafts[token] = draft
                return description
            except BaseException:
                folder.cleanup()
                raise
        finally:
            self.lock.release()

    def _entry(self, token):
        if self.closed or token not in self.drafts:
            raise RequestError("构建预览已失效，请返回世界库重新构建。", 404)
        return self.drafts[token]

    def read(self, token, asset):
        with self.lock:
            draft = self._entry(token)
            if asset == "world.zip":
                return draft.archive(), "application/zip"
            if asset == "input.npz":
                return draft.example(), "application/octet-stream"
            if asset in ("points.ply", "mesh.ply", "surfels.ply"):
                return draft.world.geometry(
                    asset == "mesh.ply", discs=asset == "surfels.ply"
                ), "application/octet-stream"
            if asset == "cover.jpg":
                return draft.world.cover(), "image/jpeg"
            if asset == "scenery.glb":
                return draft.world.landscape(), "model/gltf-binary"
            raise RequestError("未知的预览资源。", 404)

    def discard(self, token):
        with self.lock:
            draft = self._entry(token)
            if draft.registered:
                raise RequestError("世界已经加入库，不能通过预览删除。", 409)
            self.drafts.pop(token).folder.cleanup()

    def _persist(self, draft):
        # Allocate exclusively. Write only generated, hashed files and expose
        # the manifest last. Never replace an operator file or existing folder.
        root = self.app.library.resolve(strict=True)
        dest = root / draft.world.key
        try:
            dest.mkdir(mode=0o700)
        except FileExistsError as error:
            raise RequestError("目标目录已存在，请使用新的世界标识。", 409) from error
        created = []
        try:
            for name, data in draft.files():
                target = dest / name
                with target.open("xb") as out:
                    created.append(target)
                    out.write(data)
            result = read_package(dest, self.loader)
            if result.version != draft.world.version:
                raise RequestError("写入后的版本与预览不一致。", 409)
            return result
        except BaseException:
            for file in reversed(created):
                file.unlink(missing_ok=True)
            dest.rmdir()
            raise

    def register(self, token, body):
        fields(body, ("version", "persist"))
        save = body.get("persist", False)
        if type(save) is not bool:
            raise RequestError("请选择存储位置。")
        if save and self.mode != "library":
            raise RequestError("这个工作区仅支持会话内使用。可下载道路包另行保存。", 403)
        with self.lock:
            draft = self._entry(token)
            if body.get("version") != draft.world.version:
                raise RequestError("预览版本已变化，请重新构建。", 409)
            where = "library" if save else "session"
            if draft.registered:
                if where != draft.registered:
                    raise RequestError("这个世界已经加入库。", 409)
                return draft.metadata()
            self._unique(draft.world.key)
            # Probe the exact staged package before making it discoverable.
            if draft.world.prepare().engines is None:
                raise RequestError("道路已生成，但物理或相机未就绪。请检查起点覆盖与组件配置。", 422)
            if save:
                try:
                    draft.world = self._persist(draft)
                except OSError as error:
                    raise RequestError(
                        "无法保存到这个本地目录。可仅在当前会话使用或下载道路包。", 409
                    ) from error
            world = draft.world
            # No imagery has been supplied through the geometry form.
            world.appearance_bound = True
            with self.app.lock:
                if not self.app.worlds:
                    self.app.primary = world
                self.app.worlds = {**self.app.worlds, world.key: world}
                draft.registered = where
            if save:
                draft.folder.cleanup()
            return draft.metadata()

    def close(self):
        with self.lock:
            self.closed = True
            for draft in self.drafts.values():
                draft.folder.cleanup()
            self.drafts.clear()
