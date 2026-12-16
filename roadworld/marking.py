"""Read-only, version-bound lane measurements from original camera pixels.

The browser has the pictures. A preview uses only the compact camera records
and coordinates. Promoting that preview to evidence requires re-reading the
original files on disk with tools/measure_lanes.py.
"""

from hashlib import sha256
from io import BytesIO
import json
import math
import re
from threading import Lock
from zipfile import ZipFile, ZipInfo, ZIP_STORED

import numpy as np

from .alignment import assess, camera_model, intersect
from .crossings import crossing_report
from .protocol import RequestError, fields

KIT = "roadworld.mark-kit.v1"
MARKS = "roadworld.marks.v1"
PREVIEW = "roadworld.mark-preview.v1"
GROUPS = ("fit", "check")
CAMERA = ("size", "world_from_camera", "K", "distortion_k1_k2_p1_p2_k3", "image_sha256", "group")
MAX_KIT = 96 * 1024**2
MAX_FRAMES = 24
MAX_POINTS = 192
MAX_EDGES = 12
_LOCK = Lock()


def require(valid, problem):
    if not valid:
        raise ValueError(problem)


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _hash(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "摘要无效。")


def _key(value):
    require(
        isinstance(value, str)
        and value.strip() == value
        and value.isprintable()
        and 1 <= len(value) <= 64
        and value not in ("__proto__", "constructor", "prototype"),
        "名称为空或无效。",
    )


def _numbers(values):
    # Normalise integral floats and negative zeros after browser JSON round trips.
    if isinstance(values, list):
        return [_numbers(v) for v in values]
    require(type(values) in (float, int) and math.isfinite(values), "标定数据须为有限数值。")
    return float(values) if values else 0.0


def frame_digest(frames):
    """Bind the native camera, role and exact image even in converted sequences."""
    cameras = {}
    seen = set()
    require(isinstance(frames, dict) and 2 <= len(frames) <= MAX_FRAMES, "需要 2 至 24 个原图机位。")
    for frame, source in frames.items():
        _key(frame)
        camera = {k: source[k] for k in CAMERA}
        size = camera["size"]
        require(
            len(size) == 2
            and all(type(v) is int and 1 <= v <= 16384 for v in size)
            and math.prod(size) <= 24_000_000,
            "原图尺寸无效或过大。",
        )
        require(camera["group"] in GROUPS, "需要指定拟合组和留出组。")
        digest = camera["image_sha256"]
        _hash(digest)
        require(digest not in seen, "一个图像不能重复使用。")
        seen.add(digest)
        for key in ("world_from_camera", "K", "distortion_k1_k2_p1_p2_k3"):
            camera[key] = _numbers(camera[key])
        camera_model(camera)
        cameras[frame] = camera
    require({f["group"] for f in cameras.values()} == set(GROUPS), "需要互不重叠的拟合组与留出组。")
    return sha256(encode(cameras)).hexdigest()


def make_kit(world, version, frames, photos, rig_digest):
    _hash(version)
    if rig_digest is not None:
        _hash(rig_digest)
    document = dict(
        schema=KIT,
        world=world,
        version=version,
        camera_sha256=frame_digest(frames),
        frames=frames,
        rig_sha256=rig_digest,
        photos_sha256=sha256(photos).hexdigest(),
    )
    raw = BytesIO()
    with ZipFile(raw, "w") as z:
        z.writestr(ZipInfo("index.json"), encode(document))
        z.writestr(ZipInfo("photos.bin"), photos)
    require(raw.tell() <= MAX_KIT, "图像包超过 96 MiB，请减少帧数。")
    return raw.getvalue()


def example(path, worlds):
    """An explicitly installed *synthetic* tutorial. Do not discover private images."""
    require(0 < path.stat().st_size <= MAX_KIT, "示例过大。")
    raw = path.read_bytes()
    with ZipFile(BytesIO(raw)) as z:
        require(
            z.namelist() == ["index.json", "photos.bin"]
            and all(x.compress_type == ZIP_STORED and not x.flag_bits for x in z.infolist())
            and z.getinfo("index.json").file_size <= 65536
            and sum(x.file_size for x in z.infolist()) <= len(raw),
            "示例包结构无效。",
        )
        info = json.loads(z.read("index.json"))
        photos = z.read("photos.bin")
    current = worlds[info["world"]]
    require(
        info["schema"] == KIT
        and current.version == info["version"]
        and current.describe()["synthetic"]
        and frame_digest(info["frames"]) == info["camera_sha256"]
        and sha256(photos).hexdigest() == info["photos_sha256"],
        "示例版本或帧摘要不符。",
    )
    return current.key, raw


def _observe(world, frames, marks):
    fields(
        marks,
        (
            "schema",
            "world",
            "version",
            "frames_sha256",
            "rig_sha256",
            "camera_sha256",
            "fit",
            "check",
            "observation_note",
        ),
    )
    require(
        marks["schema"] == MARKS and marks["world"] == world.key and marks["version"] == world.version,
        "标注和当前世界版本不符。",
    )
    for camera in frames.values():
        fields(camera, CAMERA)
    require(frame_digest(frames) == marks["camera_sha256"], "机位、原图或分组已变化，请重新打开图像包。")
    if "rig_sha256" in marks:
        _hash(marks["rig_sha256"])
    require(
        {f: c["image_sha256"] for f, c in frames.items()} == marks["frames_sha256"], "原图与标注摘要不同。"
    )
    observations = []
    edges = set()
    for group in GROUPS:
        require(
            isinstance(marks[group], dict)
            and set(marks[group]) == {f for f, c in frames.items() if c["group"] == group},
            "帧分组与图像包不符。",
        )
        for frame, annotations in marks[group].items():
            require(isinstance(annotations, dict), "标线记录无效。")
            seen = set()
            for edge, pixels in annotations.items():
                _key(edge)
                edges.add(edge)
                require(len(edges) <= MAX_EDGES and isinstance(pixels, list), "每次最多核验 12 条标线。")
                for uv in pixels:
                    require(
                        isinstance(uv, list)
                        and len(uv) == 2
                        and all(
                            type(v) in (int, float) and 0 <= v < limit
                            for v, limit in zip(uv, frames[frame]["size"])
                        ),
                        "请在原图范围内标注。",
                    )
                    require(tuple(uv) not in seen, "同一帧不能使用重复点。")
                    seen.add(tuple(uv))
                    observations.append(dict(group=group, frame=frame, edge=edge, uv=uv))
    require(0 < len(observations) <= MAX_POINTS, "请标注 1 至 192 个原图像素。")
    with np.load(world.read_asset(world.manifest["contact"]["mesh"]), allow_pickle=False) as z:
        vertices, triangles = z["vertices"], z["triangles"]
    for point in observations:
        point["xyz_m"] = intersect(vertices, triangles, frames[point["frame"]], point["uv"])
    return observations


def _curves(world, alignment):
    """Sample supported parts only. Draw breaks where a height is missing."""
    origin = alignment["origin_m"]
    yaw = alignment["yaw_rad"]
    c, s = math.cos(yaw), math.sin(yaw)
    curves = {}
    for name, fit in alignment["boundaries"].items():
        if "slope" not in fit:
            continue
        result = curves[name] = {}
        lo, hi = fit["u_range_m"]
        base = np.linspace(lo, hi, min(1001, max(2, math.ceil((hi - lo) / 0.25) + 1)))
        for condition, sign in (("original", 0), ("left", 1), ("right", -1)):
            # Move the finite segment including its endpoints along its unit normal.
            shift = sign * alignment["shift_m"] / math.hypot(1, fit["slope"])
            u = base - shift * fit["slope"]
            v = fit["slope"] * base + fit["intercept_m"] + shift
            xy = np.column_stack((origin[0] + c * u - s * v, origin[1] + s * u + c * v))
            z, _ = world.surface.heights(xy)
            result[condition] = [p.tolist() if np.isfinite(p[2]) else None for p in np.column_stack((xy, z))]
    return curves


def preview(world, payload, replay=None):
    fields(payload, ("frames", "marks", "run"))
    if not _LOCK.acquire(blocking=False):
        raise RequestError("另一组标线正在计算，请稍后重试。", 409)
    try:
        frames = payload["frames"]
        marks = payload["marks"]
        json.dumps(payload, allow_nan=False)
        samples = _observe(world, frames, marks)
        doc = assess(samples, world.manifest["spawn"], 1.0)
        doc.update(world=world.key, version=world.version)
        result = dict(
            schema=PREVIEW,
            world=world.key,
            version=world.version,
            source_verified=False,
            camera_sha256=marks["camera_sha256"],
            alignment=doc,
            curves=_curves(world, doc),
        )
        if "run" in payload:
            key = payload["run"]
            require(
                isinstance(key, str) and re.fullmatch(r"[0-9a-f]{32}", key) and replay,
                "请选择一份完整的切入记录。",
            )
            report = replay(world, key)
            result["run"] = dict(id=key, name=report["name"], inputs=report["inputs"])
            result["crossings"] = crossing_report(world, report, doc)
            # The saved preview must remain checkable after the recent-run
            # list turns over. The trial contains numeric traces, never images.
            result["trial"] = report
        json.dumps(result, allow_nan=False)
        return result
    except RequestError:
        raise
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        RecursionError,
        np.linalg.LinAlgError,
    ) as error:
        detail = str(error) if type(error) is ValueError else ""
        raise RequestError(detail or "无法读取原图标定或像素记录。", 422) from error
    finally:
        _LOCK.release()
