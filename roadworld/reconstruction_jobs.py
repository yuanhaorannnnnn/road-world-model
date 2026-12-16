"""Loopback-only, session-scoped local reconstruction jobs.

Raw captures and working copies live in a private temporary directory. An
explicit registration publishes a new world, never a replacement. The parent
retains one subprocess at a time; a GET only observes existing work.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import RLock
from uuid import uuid4

from .capture_bundle import MAX_ARCHIVE
from .photographs import Recipe
from .protocol import RequestError, fields
from .reconstruction import capture_preview, capture_settings, inspect_capture
from .scene import file_sha256
from .splat_fit import save_json
from .worlds import read_package

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "preview": Recipe(steps=192, primitives=96000, width=384),
    "standard": Recipe(),
    "detail": Recipe(steps=2400, primitives=640000, width=960),
}


def _read(path):
    return json.loads(path.read_bytes())


def _gpu_runtime():
    modules = ("torch", "gsplat")
    if os.environ.get("ROADWORLD_PORTABLE_SPLATS") != "cuda":
        modules += ("nvdiffrast", "street_gaussian")
    return (
        all(importlib.util.find_spec(name) is not None for name in modules)
        and Path("/dev/nvidiactl").exists()
        and os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1")
    )


@dataclass
class Job:
    key: str
    root: Path
    state: str
    kind: str = "capture"
    inspection: dict | None = None
    settings: dict | None = None
    result: dict | None = None
    problem: str | None = None
    storage: str | None = None
    process: subprocess.Popen | None = None

    @property
    def product(self):
        return self.root if self.kind == "capture" else self.root / "fit"

    def progress(self):
        path = self.root / "progress.json"
        return _read(path) if path.exists() else None

    def describe(self, full=True):
        name = (self.settings or {}).get("options", self.settings or {})
        item = dict(
            job=self.key,
            kind=self.kind,
            state=self.state,
            progress=self.progress(),
            error=self.problem,
            storage=self.storage,
            title=name.get("title", name.get("id")),
            parent=name.get("parent"),
        )
        if full:
            item.update(
                inspection=self.inspection,
                result=self.result,
                recipe=name.get("recipe"),
                source=name.get("origin"),
            )
        return item

    def refresh(self):
        if self.process is None:
            return False
        code = self.process.poll()
        if code is None:
            return True
        self.process = None
        if code == 0 and (self.root / "result.json").is_file():
            self.result = _read(self.root / "result.json")
            self.state = "done"
        elif code == 75 and (self.product / "resume.pt").is_file():
            self.state = "paused"
        elif self.state == "stopping":
            self.state = "cancelled"
        else:
            LOG.error(
                "Reconstruction worker failed (%s). %s",
                code,
                (self.root / "local.log").read_bytes()[-1200:].decode(errors="replace"),
            )
            path = self.root / "error.json"
            self.state = "failed"
            self.problem = (
                _read(path)["message"] if path.exists() else "本地重建中断。请检查计算资源与服务日志。"
            )
        return False

    def launch(self):
        save_json(self.root / "job.json", self.settings)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1")
        with (self.root / "local.log").open("ab") as stream:
            self.process = subprocess.Popen(
                [sys.executable, str(ROOT / "tools" / "reconstruction_worker.py"), str(self.root)],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=stream,
                env=env,
            )
        self.state = "running"
        return self.describe()

    def stop(self):
        if self.process is None:
            return
        self.process.terminate()
        self.state = "stopping"


class ReconstructionJobs:
    def __init__(self, app, appearance, loader, example=None):
        self.app = app
        self.appearance = Path(appearance).resolve()
        self.loader = loader
        self.mode = app.workshop.mode
        self.example = Path(example).resolve() if example else None
        self.private = TemporaryDirectory(prefix="roadworld-reconstruction-")
        self.root = Path(self.private.name)
        self.jobs = {}
        self.lock = RLock()
        self.closed = False
        self.gpu = _gpu_runtime()
        self.direct = os.environ.get("ROADWORLD_PORTABLE_SPLATS") == "cuda"

    def _idle(self):
        if self.closed:
            raise RequestError("工作区已关闭。", 503)
        if any(job.refresh() for job in self.jobs.values()):
            raise RequestError("本机正在重建另一个世界。请等待当前任务完成或将它暂停。", 409)

    def _create(self, state="ready", kind="capture"):
        if len(self.jobs) >= 12:
            raise RequestError("本次服务暂存的版本过多。请先关闭不用的草稿。", 409)
        key = uuid4().hex
        root = self.root / key
        root.mkdir(mode=0o700)
        return Job(key, root, state, kind)

    def _get(self, key):
        if self.closed or not isinstance(key, str) or key not in self.jobs:
            raise RequestError("找不到这次重建。未保存的草稿仅在当前服务中可用。", 404)
        job = self.jobs[key]
        job.refresh()
        return job

    def config(self):
        with self.lock:
            for j in self.jobs.values():
                j.refresh()
            return dict(
                mode=self.mode,
                gpu=self.gpu,
                fit_runtime=("gsplat" if self.direct else "streetcrafter") if self.gpu else None,
                example=bool(self.example),
                limit=MAX_ARCHIVE,
                profiles={k: asdict(r) for k, r in PROFILES.items()},
                jobs=[j.describe(False) for j in reversed(list(self.jobs.values()))],
            )

    def example_file(self):
        with self.lock:
            if not self.example:
                raise RequestError("当前工作区未安装合成采集包。", 404)
            out = self.root / "example.zip"
            if not out.exists():
                from tools.pack_capture import pack

                self._idle()
                pack(self.example, out, checks="checks.json", synthetic=True)
            return out.read_bytes()

    def inspect(self, raw, digest):
        with self.lock:
            self._idle()
            if not 0 < len(raw) <= MAX_ARCHIVE or sha256(raw).hexdigest() != digest:
                raise RequestError("采集包与传输前的摘要不一致。", 409)
            job = self._create()
            upload = job.root / "input.zip"
            try:
                upload.write_bytes(raw)
                job.inspection = inspect_capture(upload, job.root)
                upload.unlink()
                self.jobs[job.key] = job
                return job.describe()
            except BaseException:
                shutil.rmtree(job.root)
                raise

    def describe(self, key):
        with self.lock:
            return self._get(key).describe()

    def image(self, key, category, index, name=None):
        with self.lock:
            job = self._get(key)
            if not index.isdigit() or len(index) > 4:
                raise RequestError("未知的样本。", 404)
            i = int(index)
            if category == "source" and job.inspection and i < len(job.inspection["views"]):
                return capture_preview(job.root, job.inspection["views"][i]["frame"])
            if category == "sample" and job.result:
                results = job.result["comparison"]["views"] or [job.result.get("preview")]
                if i < len(results) and results[i] and name in results[i]["images"]:
                    raw = (job.product / f"{i}-{name}.jpg").read_bytes()
                    if sha256(raw).hexdigest() != results[i]["images"][name]:
                        raise RequestError("图像与本次检查记录不符。", 409)
                    return raw
            raise RequestError("没有这张检查图。", 404)

    def points(self, key):
        with self.lock:
            job = self._get(key)
            if not job.inspection:
                raise RequestError("本次任务没有采集点云。", 404)
            return (job.root / "survey.f32").read_bytes()

    def begin(self, key, body):
        with self.lock:
            self._idle()
            job = self._get(key)
            if job.state != "ready" or not job.inspection:
                raise RequestError("请先检查采集包。", 409)
            meta = job.inspection
            spec, width = capture_settings(body, meta["road_sha256"], meta["synthetic"])
            if type(width) is not int or not 96 <= width <= 1920 or meta["length_m"] <= spec["spawn_m"]:
                raise RequestError("请检查起点里程及照片宽度。")
            self.app.workshop._unique(spec["id"])
            job.settings = dict(kind="capture", options=body)
            return job.launch()

    def _training_source(self, body):
        parent = body.get("parent")
        version = body.get("version")
        if parent:
            job = self._get(parent)
            if (
                job.kind != "capture"
                or not job.result
                or version != job.result["version"]
                or body.get("world") != job.result["world"]
            ):
                raise RequestError("草稿版本与训练请求不一致。", 409)
            return (
                job.root / "worlds" / job.result["world"],
                job.root / "appearance",
                job.root,
                job.result["source"]["appearance"],
            )
        world = body.get("world")
        w = self.app.worlds.get(world) if isinstance(world, str) else None
        if not w or not w.appearance or not version or w.version != version or not w.appearance_digest:
            raise RequestError("所选世界没有匹配版本的标定照片。", 409)
        return w.package, w.appearance.parent, None, w.appearance_digest

    def train(self, body):
        fields(body, ("parent", "world", "version", "profile", "id", "title", "attach_review"))
        with self.lock:
            self._idle()
            if not self.gpu:
                raise RequestError("本次服务没有可用的本地 CUDA 训练组件。", 422)
            source, appearance, capture, digest = self._training_source(body)
            review = body.get("attach_review", False)
            if type(review) is not bool or (
                review and (not capture or not self._get(body["parent"]).result.get("checks"))
            ):
                raise RequestError("只有包含留出视角的采集草稿可以附上对照画面。", 422)
            profile = body.get("profile")
            if not isinstance(profile, str) or profile not in PROFILES:
                raise RequestError("请选择训练规模。")
            options = {k: body[k] for k in ("id", "title") if k in body}
            spec, _ = capture_settings(options, "0" * 64, False)
            self.app.workshop._unique(spec["id"])
            if (
                spec["id"] == body["world"]
                or file_sha256(source / "manifest.json") != body["version"]
                or file_sha256(appearance / body["version"] / "index.json") != digest
            ):
                raise RequestError("请核对输入版本，并给新世界独立的标识。", 409)
            job = self._create(kind="train")
            job.settings = dict(
                kind="train",
                origin=body["world"],
                parent=body.get("parent"),
                version=body["version"],
                source=str(source.resolve()),
                appearance=str(appearance.resolve()),
                capture=str(capture) if capture else None,
                index=digest,
                recipe=asdict(PROFILES[profile]),
                direct=self.direct,
                attach_review=review,
                id=spec["id"],
                title=spec["title"],
            )
            result = job.launch()
            self.jobs[job.key] = job
            return result

    def control(self, key, action):
        with self.lock:
            job = self._get(key)
            if action == "resume" and job.state == "paused":
                self._idle()
                return job.launch()
            if action == "stop" and job.state == "running":
                if job.kind == "train" and (job.progress() or {}).get("phase") not in (
                    "fit",
                    "rays",
                    "surface",
                ):
                    raise RequestError("当前阶段不支持暂停，请等待训练或检查完成。", 409)
                job.stop()
                return job.describe()
            raise RequestError("任务状态已经改变，请刷新进度。", 409)

    def discard(self, key):
        with self.lock:
            job = self._get(key)
            if (
                job.storage
                or job.process
                or any((j.settings or {}).get("parent") == key for j in self.jobs.values())
            ):
                raise RequestError("这个草稿仍被工作区或后续版本使用。", 409)
            self.jobs.pop(key)
            shutil.rmtree(job.root)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for job in self.jobs.values():
                if job.process and job.process.poll() is None:
                    job.stop()
                    try:
                        job.process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        job.process.kill()
                        job.process.wait()
            self.private.cleanup()

    def _stage_world(self, package, appearance, result):
        world = read_package(package, lambda path: self.loader(path, appearance))
        if world.version != result["version"] or world.key != result["world"]:
            raise RequestError("世界版本与创建记录不符。", 409)
        if result["renderer"] == "projective":
            world.bind_appearance(appearance)
            if world.appearance_digest != result["source"]["appearance"]:
                raise RequestError("纹理与预览不匹配。", 409)
        return world

    def _copy_new(self, source, dest, files):
        """Only the server-generated, hashed allowlist crosses into the library."""
        dest.mkdir(mode=0o700)
        created = []
        try:
            for name, digest in files.items():
                path = (source / name).resolve()
                if (
                    Path(name).name != name
                    or name.startswith(".")
                    or not path.is_relative_to(source.resolve())
                ):
                    raise ValueError("nonlocal asset")
                target = dest / name
                with path.open("rb") as src, target.open("xb") as dst:
                    created.append(target)
                    shutil.copyfileobj(src, dst)
                if file_sha256(target) != digest:
                    raise ValueError("source changed while registering")
        except BaseException:
            for target in reversed(created):
                target.unlink(missing_ok=True)
            dest.rmdir()
            raise
        return created

    def _persist(self, world, local, result):
        root = self.app.library.resolve(strict=True)
        package = root / world.key
        parent = result["source"]["version"]
        folder = self.appearance / parent
        if package.exists() or package.is_symlink():
            raise RequestError("保存位置已有同名世界。请选择其他标识。", 409)
        self.appearance.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            index = result["source"]["appearance"]
            if folder.exists():
                if (
                    not (folder / "index.json").resolve().is_relative_to(self.appearance)
                    or file_sha256(folder / "index.json") != index
                ):
                    raise RequestError("同一版路面的纹理文件已存在且内容不同。", 409)
                for name, digest in _read(folder / "index.json")["sha256"].items():
                    if (
                        not (folder / name).resolve().is_relative_to(folder.resolve())
                        or file_sha256(folder / name) != digest
                    ):
                        raise RequestError("原始纹理文件已改变。", 409)
            else:
                current = local / parent
                if file_sha256(current / "index.json") != index:
                    raise ValueError("guide mismatch")
                files = {**_read(current / "index.json")["sha256"], "index.json": index}
                created.append((folder, self._copy_new(current, folder, files)))
            assets = dict(world.manifest["derived_sha256"])
            if result["renderer"] == "layered" and world.manifest["rgb"].get("checkpoint"):
                assets["background.pt"] = result["checkpoint_sha256"]
            assets["manifest.json"] = world.version
            created.append((package, self._copy_new(world.package, package, assets)))
            return self._stage_world(package, self.appearance, result)
        except BaseException:
            for folder, files in reversed(created):
                for f in reversed(files):
                    f.unlink(missing_ok=True)
                folder.rmdir()
            raise

    def register(self, key, body):
        fields(body, ("version", "persist"))
        save = body.get("persist", False)
        if type(save) is not bool or save and self.mode != "library":
            raise RequestError("本工作区未开放本地持久化。", 403)
        with self.lock, self.app.workshop.lock:
            self._idle()
            job = self._get(key)
            r = job.result
            where = "library" if save else "session"
            if not r or r["version"] != body.get("version"):
                raise RequestError("请等待重建完成并确认版本。", 409)
            if job.storage:
                if job.storage != where:
                    raise RequestError("此版本已加入世界库。", 409)
                return job.describe()
            self.app.workshop._unique(r["world"])
            local = job.root / "appearance" if job.kind == "capture" else Path(job.settings["appearance"])
            world = self._stage_world(job.product / "worlds" / r["world"], local, r)
            # This probe creates a private PhysX session, checks the actual camera
            # and requires a delivered geometric scan. Failure publishes nothing.
            if world.prepare().engines is None:
                raise RequestError("相机、扫描或车辆起点检查未通过，世界未加入库。", 422)
            if world.status["camera"].get("appearance_sha256") != r["source"]["appearance"]:
                raise RequestError("相机没有载入选定的纹理版本。", 422)
            if save:
                try:
                    world = self._persist(world, local, r)
                except RequestError:
                    raise
                except (OSError, ValueError) as error:
                    raise RequestError(
                        "本地保存未完成。可检查文件与磁盘，或只在本次服务内使用。", 409
                    ) from error
            from .visual_layers import parent_key

            world.visual_parent = parent_key(world, self.app.worlds)
            with self.app.lock:
                if not self.app.worlds:
                    self.app.primary = world
                self.app.worlds = {**self.app.worlds, world.key: world}
                job.storage = where
            return job.describe()

    def report(self, key):
        with self.lock:
            job = self._get(key)
            if not job.result:
                raise RequestError("检查未完成。", 409)
            result = dict(schema="roadworld.reconstruction.v1", result=job.result)
            if job.kind == "train":
                result["fit"] = _read(job.product / "fit.json")
                checks = job.product / "checks" / "report.json"
            else:
                checks = job.root / "photo-report.json"
            if checks.is_file():
                result["evaluation"] = _read(checks)
            return result
