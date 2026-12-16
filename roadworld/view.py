"""Capture the static reconstruction, calibrated optical depth and pixel support.

The resulting ZIP contains a single observation, never a camera input sequence.
The sensor and the live driver share a render lock. No physics is advanced.
"""

from hashlib import sha256
from io import BytesIO
import json
import math
from threading import Lock
from zipfile import ZipFile, ZipInfo

import numpy as np

from .camera import _rigid_transform
from .depth_checks import RADIUS_CHECK
from .protocol import CAMERA_AXES, RequestError, fields, number

_CAPTURE = Lock()
RAY_SOURCE = {
    0: "no_finite_depth",
    1: "renderer_depth",
    2: "surfel_with_projected_rgb",
    3: "angular_sky_only",
    4: "contact_triangle",
    5: "contact_triangle_with_projected_rgb",
    6: "visual_context_estimate",
    7: "visual_context_estimate_with_projected_rgb",
    8: "multiview_colour_only",
}


def capture_pose(origin, base_yaw, payload):
    """Translate in horizontal metres, yaw about world Z, pitch around camera right."""
    fields(payload, ("world_from_camera", "forward_m", "left_m", "up_m", "yaw_deg", "pitch_deg"))
    try:
        start = _rigid_transform(payload.get("world_from_camera", origin), "world_from_camera")
    except (ValueError, TypeError, OverflowError) as error:
        raise RequestError("取景需要有限的右手刚体位姿。") from error
    if np.max(np.abs(start[:3, 3] - origin[:3, 3])) > 6000:
        raise RequestError("取景位置离开本地场景。")
    pose = start.copy()
    flat = pose[:2, 2]
    orientation = math.atan2(flat[1], flat[0]) if np.linalg.norm(flat) > 1e-6 else base_yaw
    c, s = math.cos(orientation), math.sin(orientation)
    forward = number(payload.get("forward_m", 0), "forward_m", -5000, 5000)
    left = number(payload.get("left_m", 0), "left_m", -500, 500)
    up = number(payload.get("up_m", 0), "up_m", -500, 500)
    pose[:3, 3] += [c * forward - s * left, s * forward + c * left, up]
    yaw = math.radians(number(payload.get("yaw_deg", 0), "yaw_deg", -180, 180))
    pitch = math.radians(number(payload.get("pitch_deg", 0), "pitch_deg", -90, 90))
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = math.cos(pitch), math.sin(pitch)
    pose[:3, :3] = (
        np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        @ pose[:3, :3]
        @ np.array([[1, 0, 0], [0, a, -b], [0, b, a]])
    )
    return pose


def inspect_at(engines, pose, *, diagnostics=False, extended=False):
    """Reject providers that ignore the requested viewpoint or calibration."""
    status = engines.status["camera"]
    if extended and status.get("provider") != "projective":
        raise RequestError("这个世界没有标定图像，无法扩展取色。", 422)
    options = {"extended": True} if extended else {}
    frame, k, sensitivity = engines.inspect_camera(pose, diagnostics=diagnostics, **options)
    width, height = status["width"], status["height"]
    if (
        frame.depth_z_m.shape != (height, width)
        or frame.rgb.shape != (height, width, 3)
        or frame.rgb.dtype != np.uint8
        or frame.world_from_camera.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(frame.world_from_camera, pose, rtol=0, atol=1e-5)
        or k.shape != (3, 3)
        or not np.isfinite(k).all()
        or abs(np.linalg.det(k)) < 1e-9
    ):
        raise RequestError("该渲染器无法按此位姿或标定取景。", 422)
    return frame, k, sensitivity


def archive_additional(frame, metadata, files):
    if getattr(frame, "extra_ids", None) is not None:
        files["additional.u16"] = frame.extra_ids.astype("<u2", copy=False).tobytes()
        metadata.update(
            additional_views=frame.extra_names,
            additional_index="uint16 little endian, 0 if unused, otherwise one plus index into additional_views",
            reprojection=frame.reprojection,
        )


def validate_additional(meta, plane):
    """A supplemental pixel has a single source outside the primary list."""
    stats = meta["reprojection"]
    names = meta["additional_views"]
    if (
        not isinstance(names, list)
        or not 0 < len(names) <= 65535
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
        or plane.dtype != np.dtype("<u2")
        or plane.shape != (meta["height"], meta["width"])
        or plane.max() > len(names)
        or stats["additional_policy"] != "nearest_visible_static_v1"
        or float((plane != 0).mean()) != stats["additional_rgb_fraction"]
    ):
        raise ValueError("invalid additional view table or coverage")
    used = {names[int(i) - 1] for i in np.unique(plane) if i}
    if used.intersection(stats["views"]) or len(used) > stats["additional_candidates"]:
        raise ValueError("invalid additional view assignments")


def _render(world, payload, *, preview):
    if not _CAPTURE.acquire(blocking=False):
        raise RequestError("另一次取景正在渲染，请稍后重试。", 409)
    try:
        engines = world.prepare().engines
        if engines is None or engines.inspect_camera is None:
            raise RequestError("这个世界没有可用的取景相机。", 503)
        status = engines.status["camera"]
        extended = False
        if isinstance(payload, dict) and "extended" in payload:
            payload = payload.copy()
            extended = payload.pop("extended")
            if type(extended) is not bool:
                raise RequestError("extended must be a boolean")
        pose = capture_pose(engines.inspect_camera(), engines.yaw, payload)
        frame, k, sensitivity = inspect_at(engines, pose, diagnostics=not preview, extended=extended)
        width, height = status["width"], status["height"]
        z = np.array(frame.depth_z_m, dtype="<f4", copy=True)
        valid = np.isfinite(z) & (z > 0)
        z[~valid] = np.nan
        support = getattr(frame, "ray_source", None)
        if support is None:
            support = valid.astype(np.uint8)
        elif (
            support.shape != z.shape
            or support.dtype != np.uint8
            or support.max() > max(RAY_SOURCE)
            or not np.array_equal(valid, (support != 0) & (support != 3) & (support != 8))
        ):
            raise RequestError("画面支持数据与渲染深度不一致。", 422)
        jpeg = frame.jpeg(94)
        metadata = dict(
            schema="roadworld.view-preview.v1" if preview else "roadworld.view.v1",
            world=world.key,
            version=world.version,
            renderer={
                key: status[key]
                for key in (
                    "provider",
                    "asset_sha256",
                    "checkpoint_sha256",
                    "appearance_sha256",
                    "scenery_sha256",
                )
                if key in status
            },
            width=width,
            height=height,
            K=k.tolist(),
            world_from_camera=frame.world_from_camera.tolist(),
            sample_time_s=frame.sample_time_s,
            camera_axes=CAMERA_AXES,
            counts=np.bincount(support.ravel(), minlength=len(RAY_SOURCE)).tolist(),
            reprojection=getattr(frame, "reprojection", None),
        )
        if status.get("scenery"):
            metadata["scenery"] = {"color_only": True, "depth": "original_surfels", **status["scenery"]}
        # The interactive preview and the archived observation use the same
        # pose, projection and JPEG encoding. A preview is never a depth file.
        if preview:
            return jpeg, {**metadata, "jpeg_sha256": sha256(jpeg).hexdigest()}
        files = {"color.jpg": jpeg, "depth.f32": z.tobytes(), "support.u8": support.tobytes()}
        if getattr(frame, "blend", None) is not None:
            files["blend.u8"] = frame.blend.tobytes()
            files["fill.u8"] = frame.fill.tobytes()
            metadata["fill"] = (
                "Interpolated RGB weight in [0,255]. Never added to depth, LiDAR or actor occlusion."
            )
            metadata["blend"] = "Gaussian RGB weight in [0,255]. Support and depth describe the guide only."
        if sensitivity is not None:
            if not np.array_equal(sensitivity > 0, (support == 6) | (support == 7)):
                raise RequestError("扩展层与半径检查不一致。", 422)
            files["sensitivity.u8"] = sensitivity.tobytes()
        if getattr(frame, "contributors", None) is not None:
            files["contributors.u8"] = frame.contributors.tobytes()
        archive_additional(frame, metadata, files)
        metadata.update(
            depth="optical Z, metres; little-endian float32; NaN missing; rows from top; pixel centres at (u+.5,v+.5)",
            support=RAY_SOURCE,
            perturbation=RADIUS_CHECK if sensitivity is not None else None,
            contributors=(
                "bit i set for each contributing reprojection.views[i], before JPEG compression"
                if "contributors.u8" in files
                else None
            ),
            sha256={name: sha256(raw).hexdigest() for name, raw in files.items()},
        )
        output = BytesIO()
        with ZipFile(output, "w") as archive:
            archive.writestr(ZipInfo("view.json"), json.dumps(metadata, allow_nan=False, indent=2))
            for name, raw in files.items():
                archive.writestr(ZipInfo(name), raw)
        return output.getvalue()
    finally:
        _CAPTURE.release()


def preview_frame(world, payload):
    """Render a single static frame without the optional depth perturbation."""
    return _render(world, payload, preview=True)


def capture(world, payload):
    return _render(world, payload, preview=False)
