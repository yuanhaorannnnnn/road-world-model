"""One off-screen graphics context per process, bound to its selected CUDA device.

A frame is an atomic operation even when different worlds serve multiple clients.
Submit complete exposures to one thread. The HTTP server creates short-lived
threads on which CUDA and EGL would otherwise pay initialization for each frame.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from collections import deque
from weakref import finalize
from functools import lru_cache, wraps
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sysconfig
import threading

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "native" / "vision"
BUILD = ROOT / ".deps" / "roadworld-vision"
MODULE = "_roadworld_vision"
BINARY = BUILD / (MODULE + sysconfig.get_config_var("EXT_SUFFIX"))
_LOCK = threading.RLock()
_PENDING = deque()
_local = threading.local()


def _own_device():
    _local.owner = True


@lru_cache(maxsize=1)
def _worker():
    return os.getpid(), ThreadPoolExecutor(
        1, thread_name_prefix="roadworld-camera", initializer=_own_device
    )


def on_device(fn):
    """Run synchronously, retaining the caller's return value and exceptions."""

    @wraps(fn)
    def invoke(*args, **kwargs):
        if getattr(_local, "owner", False):
            return fn(*args, **kwargs)
        with _LOCK:
            owner, worker = _worker()
        if owner != os.getpid():
            raise RuntimeError("GPU camera inherited across fork. Start with a fresh process.")
        return worker.submit(fn, *args, **kwargs).result()

    return invoke


def retain(owner, key):
    """Finalizers can run on any thread. Only a bound context retires GL resources."""
    finalize(owner, _PENDING.append, key)
    return key


def sources():
    return sorted(
        f
        for f in NATIVE.rglob("*")
        if f.is_file() and (f.suffix in {".cpp", ".h", ".cu", ".glsl"} or f.name == "CMakeLists.txt")
    )


def source_key():
    h = sha256()
    for file in sources():
        h.update(file.relative_to(NATIVE).as_posix().encode("utf-8") + b"\0")
        h.update(sha256(file.read_bytes()).digest())
    return h.hexdigest()


@lru_cache(maxsize=1)
def load():
    advice = "从仓库根目录用当前 Python 执行 python -m tools.build_vision，再重启工作台。"
    if not BINARY.is_file():
        raise RuntimeError("GPU 相机组件尚未构建。" + advice)
    try:
        spec = spec_from_file_location(MODULE, BINARY)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    except (ImportError, OSError) as e:
        raise RuntimeError(f"GPU 相机组件加载失败。{advice} {e}") from e
    if module.source_key != source_key():
        raise RuntimeError("GPU 相机源码和已编译组件不一致。" + advice)
    return module


@lru_cache(maxsize=1)
def _engine():
    from ..scene import file_sha256

    lib = load()
    try:
        core = lib.Device(str(NATIVE / "glsl"))
    except RuntimeError as exc:
        raise RuntimeError(f"GPU 相机初始化失败。请检查 NVIDIA CUDA 和 EGL。{exc}") from exc
    version = dict(core.info)
    version.update(
        runtime="gpu",
        source_sha256=lib.source_key,
        binary_sha256=file_sha256(BINARY),
        device="cuda",
        codec="nvJPEG",
    )
    return core, version


def require_visible():
    if os.environ.get("ROADWORLD_PORTABLE_SPLATS") == "1":
        raise RuntimeError("CPU 任务相机已停用。请取消 ROADWORLD_PORTABLE_SPLATS=1。")
    if os.environ.get("CUDA_VISIBLE_DEVICES", "*").strip() in ("", "-1") or os.environ.get(
        "NVIDIA_VISIBLE_DEVICES", "*"
    ).strip() in ("", "none", "void"):
        raise RuntimeError("仿真相机需要 NVIDIA GPU。当前进程已禁用 GPU。")


@contextmanager
def transaction():
    require_visible()
    with _LOCK:
        ctx, info = _engine()
        ctx.bind()
        try:
            while _PENDING:
                ctx.drop(_PENDING.popleft())
            yield ctx, info.copy()
        finally:
            ctx.release()
