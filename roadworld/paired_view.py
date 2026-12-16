"""Two policies, one instant, one rendered background and one physical camera.

The camera follows the trailing ego along the mean heading. Its position is
shared by both branches *at this sample*, not frozen along the full sequence.
The static camera and synthetic bodies are deliberately separate. The ZIP
includes every input required to composite the two renders again offline.
"""

from hashlib import sha256
from io import BytesIO
import json
from threading import Lock
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image

from .protocol import CAMERA_AXES, RequestError
from .runtime import chase_camera, pose_matrix
from .view import archive_additional, inspect_at

_PAIR = Lock()
SCHEMA = "roadworld.paired-view.v1"
PROJECTION = "roadworld.gpu.actors.v1"
CPU_PROJECTION = "ordered-xyz-v1"
LABELS = {0: "background", 1: "npc", 2: "ego"}
FILENAME = ("first", "second")


def snapshot(report, index):
    policy = ("delivered", "withheld") if report["kind"] == "scan" else ("approach", "early_brake")
    if set(report["runs"]) != set(policy):
        raise RequestError("回放不含可配对的策略。", 409)
    count, other = (len(report["runs"][key]["frames"]) for key in policy)
    if count != other:
        raise RequestError("两组轨迹长度不一致。", 409)
    if not 0 <= index < count:
        raise RequestError("对照时刻超出记录。", 404)
    a, b = (report["runs"][key]["frames"][index] for key in policy)
    if a["t"] != b["t"]:
        raise RequestError("两组物理采样时刻不一致。", 409)
    return dict(
        world=report["world"],
        version=report["version"],
        kind=report["kind"],
        gap_basis=report.get("gap_basis"),
        frame=index,
        time_s=a["t"],
        actor_half_extents=list(report["actor_half_extents"]),
        samples=[
            dict(case=key, ego=f["ego"], npc=f["npc"], speed=f["speed"], gap=f["gap"])
            for key, f in zip(policy, (a, b))
        ],
    )


def _matrix(pose):
    return pose_matrix(pose[:3], pose[3:])


def observer(samples):
    first, second = (_matrix(sample["ego"]) for sample in samples)
    heading = first[:2, 0] + second[:2, 0]
    # A tie or nearly opposite headings have no unique ordering.
    trailing = int(np.linalg.norm(heading) > 1e-6 and (second[:2, 3] - first[:2, 3]) @ heading < 0)
    return chase_camera((first, second)[trailing]), samples[trailing]["case"]


def compose(background, occlusion, pose, k, sample, half, *, projection=PROJECTION):
    # Use exactly the same z-test, paint, dimensions and wheel approximation
    # as the single-policy replay. These are *not* recorded wheel poses.
    from .composite import driving_vehicles

    vehicles = driving_vehicles(_matrix(sample["ego"]), _matrix(sample["npc"]), tuple(half), include_ego=True)
    if projection == PROJECTION:
        from .gpu.vehicles import overlay
        rgb, _, ids = overlay(background, occlusion, pose, k, vehicles)
    elif projection in (CPU_PROJECTION, None):
        # Offline verification only. Match the archived kernel exactly.
        from .composite import render_vehicles
        rgb, _, ids = render_vehicles(
            background, occlusion, pose, k, vehicles, legacy_projection=projection is None
        )
    else:
        raise ValueError("unknown vehicle projection")
    return rgb, ids.astype(np.uint8)


def _png(rgb):
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def _archive(data, frame, k, anchor, camera):
    pose = frame.world_from_camera
    occlusion = frame.actor_depth() if hasattr(frame, "actor_depth") else frame.depth_z_m
    depth = np.ascontiguousarray(occlusion, dtype="<f4")
    height, width = depth.shape
    if frame.rgb.shape != (height, width, 3) or frame.rgb.dtype != np.uint8:
        raise RequestError("背景与遮挡层尺寸不一致。", 409)
    parts = {"background.png": _png(frame.rgb), "occlusion.f32": depth.tobytes()}
    archive_additional(frame, data, parts)
    labels = []
    for stem, sample in zip(FILENAME, data["samples"]):
        rgb, mask = compose(frame.rgb, depth, pose, k, sample, data["actor_half_extents"])
        parts[stem + ".png"] = _png(rgb)
        parts[stem + ".u8"] = mask.tobytes()
        labels.append(mask)
    meta = dict(
        schema=SCHEMA,
        **data,
        width=width,
        height=height,
        K=k.tolist(),
        world_from_camera=pose.tolist(),
        camera_axes=CAMERA_AXES,
        anchor=anchor,
        viewpoint="chase_at_trailing_ego",
        vehicle_projection=PROJECTION,
        background="one_static_draw",
        occlusion="little-endian float32 z in metres, NaN for unobserved",
        assets={
            key: camera[key]
            for key in ("provider", "asset_sha256", "appearance_sha256", "checkpoint_sha256",
                        "backend", "source_sha256", "binary_sha256", "gpu")
            if key in camera
        },
        actor_ids=LABELS,
        order=FILENAME,
        visible_pixels=[np.bincount(mask.ravel(), minlength=3).tolist() for mask in labels],
        changed_ids=int(np.count_nonzero(labels[0] != labels[1])),
        sha256={name: sha256(buf).hexdigest() for name, buf in parts.items()},
    )
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(ZipInfo("pair.json"), json.dumps(meta, allow_nan=False, indent=2))
        for filename, content in parts.items():
            info = ZipInfo(filename)
            if not filename.endswith(".png"):
                archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=1)
            else:
                archive.writestr(info, content)
    return buffer.getvalue()


def paired_view(world, report, params):
    if report["version"] != world.version or report["world"] != world.key:
        raise RequestError("当前道路与报告版本不匹配。", 409)
    try:
        (raw,) = params["frame"]
        index = int(raw)
    except (KeyError, ValueError, TypeError) as error:
        raise RequestError("请选择一个物理步。") from error
    data = snapshot(report, index)
    extended = params.get("extended", ["0"])
    if extended not in (["0"], ["1"]):
        raise RequestError("extended expects 0 or 1")
    if not _PAIR.acquire(blocking=False):
        raise RequestError("另一组同机位画面仍在生成，请稍后重试。", 409)
    try:
        engines = world.prepare().engines
        if engines is None or engines.inspect_camera is None:
            raise RequestError("当前世界无法在指定机位取景。", 503)
        pose, anchor = observer(data["samples"])
        frame, k, _ = inspect_at(engines, pose, extended=extended == ["1"])
        return _archive(data, frame, k, anchor, engines.status["camera"])
    finally:
        _PAIR.release()
