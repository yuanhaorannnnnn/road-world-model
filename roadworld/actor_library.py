"""Local, content-addressed object appearance. No uploaded object code or checkpoints."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED, BadZipFile
from zlib import error as CompressionError

import numpy as np

from .actor_fit import CAPTURE, check_run, train
from .actor_splats import METHOD, ObjectModel
from .capture_bundle import _reject_duplicate
from .point_import import _matrix
from .protocol import RequestError
from .traffic import _label, STYLES

MAX_BUNDLE = 32 * 1024**2


def capture_archive(root):
    spec = json.loads((root / "actor.json").read_text())
    if spec["schema"] != CAPTURE:
        raise ValueError("unknown object protocol")
    paths = {"actor.json", spec["points"]}
    for frame in spec["frames"]:
        paths.update(frame[k] for k in ("rgb", "mask", "valid") if k in frame)
    result = BytesIO()
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as z:
        for name in sorted(paths):
            p = (root / name).resolve()
            if not p.is_relative_to(root.resolve()):
                raise ValueError("external image")
            z.writestr(name, p.read_bytes())
    return result.getvalue()


def unpack(payload, out):
    if not 0 < len(payload) <= MAX_BUNDLE:
        raise RequestError("请提供不超过 32 MiB 的车辆采集包。", 413)
    with ZipFile(BytesIO(payload)) as z:
        files = z.infolist()
        names = set(z.namelist())
        if (
            "actor.json" not in names
            or len(names) != len(files)
            or len(names) > 482
            or sum(e.file_size for e in files) > 64 * 1024**2
        ):
            raise RequestError("采集包需要 actor.json、测点、相机图和可见掩码。")
        for e in files:
            name = e.filename
            if (
                not name.isprintable()
                or "\\" in name
                or ":" in name
                or e.orig_filename != name
                or any(p in ("", ".", "..") for p in name.split("/"))
                or len(name) > 160
                or e.flag_bits & 1
                or e.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                or ((e.external_attr >> 16) & 0o170000) not in (0, 0o100000)
            ):
                raise RequestError("请使用相对路径，不要打包链接和目录条目。")
        if z.getinfo("actor.json").file_size > 1024**2:
            raise RequestError("车辆采集说明过大。")
        spec = json.loads(z.read("actor.json"), object_pairs_hook=_reject_duplicate)
        if spec.get("schema") != CAPTURE or not 3 <= len(spec["frames"]) <= 160:
            raise RequestError("每个对象需要 3 到 160 个视角。")
        points = z.read(spec["points"])
        with ZipFile(BytesIO(points)) as raw:
            entries = raw.infolist()
            if (
                len(entries) > 2
                or not {"xyz.npy"} <= set(raw.namelist()) <= {"xyz.npy", "normals.npy"}
                or len(entries) != len(set(raw.namelist()))
                or sum(e.file_size for e in entries) > 24 * 1024**2
                or any(e.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or e.flag_bits & 1 for e in entries)
            ):
                raise RequestError("点文件需要 xyz 和可选的 normals。")
            arrays = dict(_matrix(raw, entry) for entry in entries)
            if "normals" in arrays and arrays["normals"].shape != arrays["xyz"].shape:
                raise RequestError("法向数量与点数不同。")
        used = {"actor.json", spec["points"]}
        spec["points"] = "points.npz"
        np.savez_compressed(out / "points.npz", **arrays)
        for index, row in enumerate(spec["frames"]):
            for key in ("rgb", "mask", "valid"):
                if key == "valid" and key not in row:
                    continue
                original = row[key]
                if Path(original).suffix.lower() not in (".jpg", ".png", ".jpeg"):
                    raise RequestError("只支持 PNG 和 JPEG。")
                dest = f"{index}-{key}.image"
                (out / dest).write_bytes(z.read(original))
                used.add(original)
                row[key] = dest
        if names != used:
            raise RequestError("采集包中存在未声明的文件。")
        (out / "actor.json").write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
    return spec


@dataclass(frozen=True)
class Entry:
    folder: Path
    model: ObjectModel
    card: dict

    def image(self, index):
        if not 0 <= index < self.card["checks"]:
            raise RequestError("没有此项留出记录。", 404)
        path = (self.folder / f"check-{index:03d}.png").resolve()
        if not path.is_relative_to(self.folder) or not path.is_file():
            raise RequestError("未保存对照图片。", 404)
        return path.read_bytes()

    def bundle(self):
        check_run(self.folder)
        result = BytesIO()
        with ZipFile(result, "w", compression=ZIP_DEFLATED) as z:
            for name in (
                "report.json",
                "object.npz",
                *(f"check-{i:03d}.{ext}" for i in range(self.card["checks"]) for ext in ("npz", "png")),
            ):
                path = (self.folder / name).resolve()
                if not path.is_relative_to(self.folder):
                    raise RequestError("对象结果包含外部引用。")
                z.writestr(name, path.read_bytes())
        return result.getvalue()


class ObjectLibrary:
    def __init__(self, root=None, allow_fit=False):
        self.assets = {}
        self.errors = []
        self.busy = Lock()
        self.lock = Lock()
        self.temporary = TemporaryDirectory(prefix="roadworld-appearance-") if allow_fit else None
        self.example = None
        if root:
            root = Path(root).resolve()
            if not root.is_dir():
                raise ValueError("object library directory not found")
            for p in sorted(root.iterdir()):
                if (
                    not p.is_dir()
                    or not (p / "report.json").is_file()
                    or not p.resolve().is_relative_to(root)
                ):
                    continue
                try:
                    self.register(p, False)
                except (ValueError, OSError, TypeError, KeyError, IndexError, BadZipFile, CompressionError):
                    self.errors.append("无法核对对象记录 · " + p.name)

    def register(self, path, ephemeral):
        report = check_run(path)
        source = report["source"]
        if report["schema"] != METHOD or source["model"] not in STYLES or not report["checks"]:
            raise ValueError("unexpected rigid model")
        trained = ObjectModel.read(path / "object.npz")
        from .actor_projection import bearing

        key = report["sha256"]
        card = dict(
            id=key,
            name=_label(source["name"]),
            model=source["model"],
            track=source.get("track"),
            source_sha256=source.get("source_sha256"),
            count=len(trained.xyz),
            bearings=[bearing(m).tolist() for m in trained.guide.matrices] if trained.guide else [],
            size_m=trained.size.tolist(),
            checks=len(report["checks"]),
            training=report["training"]["training_views"],
            summary=report["summary"],
            geometry=source["geometry"],
            silhouette=source["silhouette"],
            ephemeral=ephemeral,
        )
        with self.lock:
            entry = self.assets.setdefault(key, Entry(path.resolve(), trained, card))
        return entry.card

    def get(self, key):
        with self.lock:
            entry = self.assets.get(key)
        if not entry:
            raise RequestError("当前工作区没有场景引用的车辆外观。请载入原外观包。", 409)
        return entry

    def list(self):
        with self.lock:
            return dict(
                objects=[e.card for e in self.assets.values()],
                errors=self.errors,
                fit=self.temporary is not None,
            )

    def example_file(self):
        if not self.temporary:
            raise RequestError("本地拟合未开启。", 404)
        from tools.generate_actor_capture import create

        if not self.busy.acquire(False):
            raise RequestError("另一个对象正在构建。", 409)
        try:
            if self.example is None:
                with TemporaryDirectory(dir=self.temporary.name) as d:
                    root = Path(d) / "example"
                    create(root)
                    self.example = capture_archive(root)
            return self.example
        finally:
            self.busy.release()

    def fit(self, payload):
        if not self.temporary:
            raise RequestError("本地拟合未开启。", 404)
        if not self.busy.acquire(False):
            raise RequestError("另一个对象正在拟合。", 409)
        path = Path(self.temporary.name) / sha256(payload).hexdigest()
        try:
            if (path / "report.json").is_file():
                return self.register(path, True)
            if sum(int(entry.card["ephemeral"]) for entry in self.assets.values()) >= 6:
                raise RequestError("已保留 6 份临时外观，导出后请重启本机工作区。", 409)
            with TemporaryDirectory(dir=self.temporary.name) as d:
                source = Path(d) / "source"
                source.mkdir()
                unpack(payload, source)
                dest = Path(d) / "result"
                train(source, dest)
                dest.rename(path)
            return self.register(path, True)
        except RequestError:
            raise
        except (
            TypeError,
            ValueError,
            OSError,
            KeyError,
            IndexError,
            BadZipFile,
            CompressionError,
            ArithmeticError,
            RuntimeError,
            AttributeError,
            RecursionError,
            EOFError,
        ) as e:
            raise RequestError(
                "无法拟合。请核对点云、时刻分组、相机位姿和实例掩码，并检查文件是否完整。", 422
            ) from e
        finally:
            self.busy.release()

    def close(self):
        if self.temporary:
            with self.busy:
                self.temporary.cleanup()


def resolve(world, plan):
    result = {}
    for actor in (plan or {}).get("actors", []):
        key = actor.get("appearance")
        if key:
            if not world.objects:
                raise RequestError("缺少本地车辆外观库。", 409)
            result[actor["id"]] = world.objects.get(key).model
    return result


def handle(handler, method, path):
    from .reconstruction_api import local_request

    local_request(handler, method)
    library = handler.server.app.objects

    def send_zip(data, filename):
        return handler._write(
            200, data, "application/zip", (("Content-Disposition", f'attachment; filename="{filename}"'),)
        )

    if method == "GET":
        if not path:
            return handler._json(library.list())
        if path == ["example.zip"]:
            return send_zip(library.example_file(), "roadworld-actor-input.zip")
        if len(path) == 2:
            entry = library.get(path[0])
            if path[1] == "points.f32":
                model = entry.model
                values = np.column_stack((model.xyz, model.covariance.reshape(-1, 9), model.rgba)).astype(
                    "<f4"
                )
                return handler._write(200, values.tobytes(), "application/octet-stream")
            if path[1] == "result.zip":
                return send_zip(entry.bundle(), "object-" + path[0][:12] + ".zip")
            if (
                path[1].endswith(".png")
                and path[1][:-4].isascii()
                and path[1][:-4].isdigit()
                and len(path[1]) < 9
            ):
                return handler._write(200, entry.image(int(path[1][:-4])), "image/png")
    if method == "POST" and path == ["fit"]:
        if handler.headers.get_content_type() != "application/octet-stream":
            raise RequestError("需要 ZIP 采集包。", 415)
        try:
            size = int(handler.headers.get("Content-Length", "0"))
        except ValueError as e:
            raise RequestError("缺少文件大小。", 400) from e
        if not 0 < size <= MAX_BUNDLE:
            raise RequestError("需要小于 32 MiB 的采集包。", 413)
        return handler._json(library.fit(handler.rfile.read(size)), 201)
    raise RequestError("没有该外观记录。", 404)
