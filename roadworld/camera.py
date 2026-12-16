"""Render a trained Street Gaussians checkpoint from a simulator camera pose."""

import math
from pathlib import Path
from threading import Lock

import numpy as np

from .protocol import CameraFrame
from .scene import file_sha256


def mounted_pose(world_from_body, body_from_camera):
    """Rigid sensor mount. Preserve Vehicle2 pitch/roll and the rotating lever arm."""
    return world_from_body @ body_from_camera


def inspection_mount():
    """Rigid rear boom aimed down at the ego, shared by exports and silhouette audits."""
    angle = math.atan2(2.5, 10.0)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[0, -s, c, -8], [-1, 0, 0, 0], [0, -c, -s, 2.5], [0, 0, 0, 1.0]])


def pinhole_calibration(rig, camera, width, *, height=None, body_offset_z=0.0):
    if height is None:
        height = round(camera["height"] * (width / camera["width"]))
    scale = np.diag([width / camera["width"], height / camera["height"], 1.0])
    extrinsic = np.array(camera["ego_from_camera"], dtype=float)
    extrinsic[2, 3] -= body_offset_z
    return {
        "width": width, "height": height, "K": scale @ camera["K"],
        "ego_from_camera": extrinsic, "model_from_world": np.linalg.inv(rig["world_from_gaussian"]),
    }


def _rigid_transform(value, name):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError(f"{name} must be a right-handed rigid transform")
    return matrix


class GaussianCamera:
    """Global-shutter pinhole with RGB and alpha-weighted optical depth in meters.

    Calibration uses right-handed frames. The optical axes are right, down, forward.
    Captured traffic is opt-in for isolated diagnostics. The simulator owns live actors.
    """

    def __init__(self, checkpoint, calibration, *, include_capture_actors=False):
        self.ego_from_camera = _rigid_transform(calibration["ego_from_camera"], "ego_from_camera")
        self.model_from_world = _rigid_transform(calibration["model_from_world"], "model_from_world")
        self.width = int(calibration["width"])
        self.height = int(calibration["height"])
        self.K = np.asarray(calibration["K"], dtype=np.float32)
        self.capture_time_origin_s = float(calibration.get("capture_time_origin_s", 0))
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera dimensions must be positive")
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                or min(self.K[0, 0], self.K[1, 1]) <= 0
                or not np.allclose(self.K[2], [0, 0, 1])
                or self.K[0, 1] != 0 or self.K[1, 0] != 0):
            raise ValueError("K must be a finite zero-skew pinhole calibration")
        if not math.isfinite(self.capture_time_origin_s):
            raise ValueError("capture time origin must be finite")

        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        import torch
        from .sc_scene import load_scene

        if not torch.cuda.is_available():
            raise RuntimeError("StreetCrafter requires CUDA")
        self.checkpoint_format = calibration.get("checkpoint_format", "street_gaussians")
        if self.checkpoint_format not in ("street_gaussians", "street_crafter"):
            raise ValueError(f"Unsupported checkpoint format: {self.checkpoint_format}")
        self.torch = torch
        capture_source = Path(calibration["capture_source"]) if include_capture_actors else None
        self.model, self.renderer, camera_type, self.timeline = load_scene(
            checkpoint.resolve(), self.checkpoint_format, capture_source
        )
        self.renderer_name = f"{type(self.renderer).__module__}.{type(self.renderer).__name__}"
        self.rasterize_mode = "classic"
        self.background_count = len(self.model.background.get_xyz)
        self.lock = Lock()
        with torch.inference_mode():
            self.view = camera_type(
                id=0, R=np.eye(3), T=np.zeros(3),
                FoVx=2 * math.atan(self.width / (2 * self.K[0, 0])),
                FoVy=2 * math.atan(self.height / (2 * self.K[1, 1])),
                K=self.K.copy(), image=torch.zeros((1, self.height, self.width)),
                image_name="simulation", guidance={},
                metadata={"cam": 0, "frame": 0., "frame_idx": 0,
                          "is_val": False, "is_novel_view": True},
            )
            self.view.znear = 0.1
            self.view.set_intrinsic(self.view.K)
            if self.model.include_cube_map:
                # The upstream SkyCubeMap allocates a fixed 1920x1080 canvas.
                # Size its scratch buffer to the actual sensor.
                self.model.sky_cubemap.sky_color = self.view.K.new_empty((self.height, self.width, 3))

    def draw(self, world_from_ego, sample_time_s, *, world_from_camera=None):
        if not math.isfinite(sample_time_s):
            raise ValueError("sample_time_s must be finite")
        if world_from_camera is None:
            camera_pose = _rigid_transform(world_from_ego, "world_from_ego") @ self.ego_from_camera
        else:
            camera_pose = _rigid_transform(world_from_camera, "world_from_camera").copy()
        torch = self.torch
        with self.lock, torch.inference_mode():
            model_pose = self.model_from_world @ camera_pose
            self.view.set_extrinsic(torch.as_tensor(model_pose, dtype=torch.float32, device="cuda"))
            self.view.meta["timestamp"] = self.capture_time_origin_s + sample_time_s
            active_ids, excluded = (), []
            if self.timeline is not None:
                active_ids, excluded = self.timeline.sample(self.view.meta, self.model.actor_pose)
            result = self.renderer.render_novel_view(self.view, self.model, exclude_list=excluded)
            rgb = (result["rgb"].permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).to(torch.uint8)
            alpha = result["acc"][0]
            depth = result["depth"][0]
            depth = depth.masked_fill((alpha < 0.1) | (depth <= 0), torch.nan)
            return CameraFrame(rgb.cpu().numpy(), depth.cpu().numpy(), alpha.cpu().numpy(),
                               camera_pose, sample_time_s, active_ids)


def open_streetcrafter(package, manifest, calibration, *, checkpoint=None, task=False):
    """Resolve and verify StreetCrafter's own scene format."""
    declared = package / manifest["rgb"]["checkpoint"]
    checkpoint = declared if checkpoint is None else package / checkpoint
    digest = file_sha256(checkpoint)
    expected = manifest["rgb"]["checkpoint_sha256"]
    if checkpoint.resolve() == declared.resolve() and digest != expected:
        raise ValueError("road package checkpoint SHA-256 mismatch")
    calibration = {
        "checkpoint_format": manifest["rgb"].get("checkpoint_format", "street_gaussians"),
        **calibration,
    }
    factory = GaussianCamera
    if task:
        from .gpu.checkpoint import CheckpointCamera
        factory = CheckpointCamera
    camera = factory(checkpoint, calibration)
    return camera, {
        "backend": camera.renderer_name, "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest, "checkpoint_matches_road_manifest": digest == expected,
        "checkpoint_format": camera.checkpoint_format, "rasterize_mode": camera.rasterize_mode,
        "world_from_gaussian": np.linalg.inv(calibration["model_from_world"]).tolist(),
    }
