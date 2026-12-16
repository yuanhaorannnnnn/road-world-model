"""Comparison frames along a translated optical rail. No simulation step."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZipInfo
import numpy as np
from PIL import Image

from .camera import _rigid_transform
from .protocol import RequestError, fields, number, choice
from .runtime import VIEWS
from .novel_view import complete, map_stats, METHOD, CODE_SHA, FILL, PAINT
from .view import capture_pose, inspect_at, _CAPTURE, RAY_SOURCE


@dataclass
class Lens:
    left_m: float
    yaw: float

    def pose(self, initial):
        self.original = _rigid_transform(initial, "source camera")
        self.moved = capture_pose(self.original, self.yaw, dict(left_m=self.left_m))
        return self.moved.copy()

    def observe(self, frame, K, rgb, ids, z):
        if not np.allclose(frame.world_from_camera, self.moved, rtol=0, atol=1.0e-5):
            raise RequestError("渲染器没有采用这个机位。", 422)
        self.frame = frame
        self.K = np.asarray(K, dtype=np.float64).copy()
        self.rgb = rgb
        self.ids = ids
        self.z = z


def _png(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG", compress_level=2)
    return buffer.getvalue()


def _depth(array):
    z = np.array(array, dtype="<f4", copy=True)
    z[(z <= 0) | ~np.isfinite(z)] = np.nan
    return z


def describe(lens, world, request, branch=None):
    frame = lens.frame
    bg = _depth(frame.depth_z_m)
    raw = lens.rgb
    if (
        raw.shape != (*bg.shape, 3)
        or lens.ids.shape != bg.shape
        or np.any((lens.ids < 0) | (lens.ids > 65535))
    ):
        raise RequestError("相机图像、深度或车辆掩码不匹配。", 422)
    support = getattr(frame, "ray_source", None)
    if support is None:
        support = np.isfinite(bg).astype(np.uint8)
    if not np.array_equal(np.isfinite(bg), ~np.isin(support, (0, 3, 8))):
        raise RequestError("几何来源不完整。", 422)
    depth = bg.copy()
    actor = lens.ids != 0
    if actor.any():
        depth[actor] = _depth(lens.z)[actor]
    status = world.engines.status["camera"]
    neural = status.get("provider") == "streetcrafter"
    blend = getattr(frame, "blend", None)
    fill = getattr(frame, "fill", None)
    result, codes, change = complete(
        raw, support, lens.K, frame.world_from_camera, blend=blend, fill=fill, actors=lens.ids, neural=neural
    )
    stats = map_stats(codes, change, depth)
    stats["changed_pixels"] = int(np.any(raw != result, axis=2).sum())
    h, w = bg.shape
    files = {
        "original.png": _png(raw),
        "display.png": _png(result),
        "depth.f32": depth.tobytes(),
        "background.f32": bg.tobytes(),
        "sources.u8": codes.tobytes(),
        "completion.u8": change.tobytes(),
        "support.u8": support.tobytes(),
        "actors.u16": np.asarray(lens.ids, dtype="<u2").tobytes(),
    }
    for name in ("contributors", "blend", "fill"):
        plane = getattr(frame, name, None)
        if plane is not None:
            if plane.shape != bg.shape or plane.dtype != np.uint8:
                raise RequestError("补色图层不完整。", 422)
            files[name + ".u8"] = plane.tobytes()
    meta = dict(
        schema="roadworld.sweep-view.v1",
        world=world.key,
        version=world.version,
        request=request,
        branch=branch,
        renderer={
            k: status[k]
            for k in ("provider", "checkpoint_sha256", "appearance_sha256", "asset_sha256")
            if k in status
        },
        width=w,
        height=h,
        K=lens.K.tolist(),
        source_pose=lens.original.tolist(),
        fallback_yaw_rad=lens.yaw,
        left_m=lens.left_m,
        world_from_camera=frame.world_from_camera.tolist(),
        sample_time_s=frame.sample_time_s,
        stats=stats,
        reprojection=getattr(frame, "reprojection", None),
        method=METHOD,
        code_sha256=CODE_SHA,
        source_names=PAINT,
        continuation_names=FILL,
        background_support_names=RAY_SOURCE,
        layout="top-down, little endian, half-integer pixel centres; optical Z in metres, NaN absent",
        limitations=[
            "no_independent_reference",
            "display_only",
            "original_includes_renderer_estimates",
            "vehicle_depth_from_template",
            "background_layers_include_occluded_rays",
            "does_not_advance_physics",
        ],
        sha256={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    return files, meta


def take(world, request, branches=None):
    fields(request, ("left_m", "pose", "lab", "node", "time_ms", "view"))
    offset = number(request.get("left_m", 0.0), "left_m", -12, 12)
    engine = world.prepare().engines
    if not engine or not engine.inspect_camera:
        raise RequestError("该世界没有可检查的取景相机。", 422)
    lens = Lens(offset, engine.yaw)
    branch = None
    if "lab" in request:
        if (
            "pose" in request
            or not branches
            or not isinstance(request["lab"], str)
            or not isinstance(request.get("node"), str)
        ):
            raise RequestError("分支机位必须对应一条完整记录。", 409)
        lab = branches.find(request["lab"], world)
        view = choice(request.get("view", "cockpit"), "view", VIEWS)
        _, branch = lab.camera(request["node"], request.get("time_ms"), view, readout=lens)
        branch.update(scene_sha256=lab.context)
    else:
        fields(request, ("left_m", "pose"))
        origin = capture_pose(engine.inspect_camera(), engine.yaw, request.get("pose", {}))
        frame, k, _ = inspect_at(engine, lens.pose(origin))
        lens.observe(frame, k, frame.rgb, np.zeros(frame.rgb.shape[:2], np.uint16), frame.depth_z_m)
    return describe(lens, world, request, branch)


def encode(files, meta):
    result = BytesIO()
    with ZipFile(result, "w") as archive:
        archive.writestr(ZipInfo("frame.json"), json.dumps(meta, ensure_ascii=False, allow_nan=False))
        for name, content in files.items():
            archive.writestr(ZipInfo(name), content)
    return result.getvalue()


def handle(handler, params, world):
    if set(params) != {"world", "version"} or any(len(v) != 1 for v in params.values()):
        raise RequestError("请明确指定世界与版本。", 409)
    request = handler._body()
    if not _CAPTURE.acquire(blocking=False):
        raise RequestError("已有取景任务，稍后重试。", 409)
    try:
        stream = encode(*take(world, request, handler.server.app.futures))
    finally:
        _CAPTURE.release()
    return handler._write(
        200, stream, "application/zip", (("Content-Disposition", 'attachment; filename="sweep-view.zip"'),)
    )
