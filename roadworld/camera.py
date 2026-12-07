"""Render a trained Street Gaussians checkpoint from a simulator camera pose."""

from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path

import numpy as np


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


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    depth_z_m: np.ndarray
    alpha: np.ndarray
    world_from_camera: np.ndarray
    sample_time_s: float
    captured_actor_ids: tuple[int, ...] = ()

    def jpeg(self, quality=88):
        from PIL import Image

        with BytesIO() as output:
            Image.fromarray(self.rgb).save(output, format="JPEG", quality=quality)
            return output.getvalue()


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
        from gsplat import rasterization

        if not torch.cuda.is_available():
            raise RuntimeError("trained Gaussian rendering requires CUDA")
        self.torch = torch
        self.rasterize = rasterization
        self.intrinsics = torch.as_tensor(self.K, device="cuda")[None]
        with torch.inference_mode():
            data = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.background = self._load_model(data["background"])
            self.background = (*self.background[:4], torch.cat(self.background[4:], dim=1))
            sh_count = self.background[-1].shape[1]
            self.sh_degree = math.isqrt(sh_count) - 1
            if (self.sh_degree + 1) ** 2 != sh_count or not 0 <= self.sh_degree <= 3:
                raise ValueError(f"unsupported number of spherical-harmonic coefficients: {sh_count}")
            self.sky = data.get("sky_cubemap", {}).get("params", {}).get("sky_cube_map")
            if self.sky is not None:
                self.sky = self.sky.to("cuda", dtype=torch.float32).clamp(0, 1)
            self.capture_actors = None
            if include_capture_actors:
                from .camera_tracks import CapturedActors

                models = {
                    int(key[4:]): self._load_model(model)
                    for key, model in data.items() if key.startswith("obj_")
                }
                self.capture_actors = CapturedActors(
                    Path(calibration["capture_source"]), models, data["actor_pose"]["params"]
                )
            y, x = torch.meshgrid(
                torch.arange(self.height, device="cuda", dtype=torch.float32) + 0.5,
                torch.arange(self.width, device="cuda", dtype=torch.float32) + 0.5,
                indexing="ij",
            )
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]
            self.optical_rays = torch.stack(((x - cx) / fx, (y - cy) / fy, torch.ones_like(x)), dim=-1)

    def _load_model(self, data):
        torch = self.torch
        xyz, quats, log_scales, logit, dc, rest = (
            data[key].to("cuda", dtype=torch.float32)
            for key in ("xyz", "rotation", "scaling", "opacity", "feature_dc", "feature_rest")
        )
        return xyz, torch.nn.functional.normalize(quats), log_scales.exp(), logit.sigmoid().flatten(), dc, rest

    def _sky_rgb(self, model_from_camera):
        torch = self.torch
        directions = self.optical_rays @ model_from_camera[:3, :3].T
        x, y, z = directions.unbind(-1)
        # Cubemap face order is +X, -X, +Y, -Y, +Z, -Z with standard OpenGL UV axes.
        axis = directions.abs().argmax(dim=-1, keepdim=True)
        dominant = directions.gather(-1, axis).squeeze(-1)
        face = 2 * axis.squeeze(-1) + (dominant < 0).long()
        u_options = torch.stack((-z, z, x, x, x, -x), dim=-1)
        v_options = torch.stack((-y, -y, z, -z, -y, -y), dim=-1)
        u = u_options.gather(-1, face[..., None]).squeeze(-1) / dominant.abs()
        v = v_options.gather(-1, face[..., None]).squeeze(-1) / dominant.abs()
        height, width = self.sky.shape[1:3]
        px = ((u + 1) * width / 2 - 0.5).clamp(0, width - 1)
        py = ((v + 1) * height / 2 - 0.5).clamp(0, height - 1)
        ix, iy = px.long(), py.long()
        jx, jy = (ix + 1).clamp(max=width - 1), (iy + 1).clamp(max=height - 1)
        mix_x, mix_y = (px - ix)[..., None], (py - iy)[..., None]
        low = torch.lerp(self.sky[face, iy, ix], self.sky[face, iy, jx], mix_x)
        high = torch.lerp(self.sky[face, jy, ix], self.sky[face, jy, jx], mix_x)
        return torch.lerp(low, high, mix_y)

    def draw(self, world_from_ego, sample_time_s, *, world_from_camera=None):
        if not math.isfinite(sample_time_s):
            raise ValueError("sample_time_s must be finite")
        if world_from_camera is None:
            camera_pose = _rigid_transform(world_from_ego, "world_from_ego") @ self.ego_from_camera
        else:
            camera_pose = _rigid_transform(world_from_camera, "world_from_camera").copy()
        model_pose = self.model_from_world @ camera_pose
        torch = self.torch
        with torch.inference_mode():
            models = self.background
            actor_ids = ()
            if self.capture_actors is not None:
                actors = self.capture_actors.at(self.capture_time_origin_s + sample_time_s)
                if actors:
                    actor_ids = tuple(actors)
                    models = tuple(torch.cat(values) for values in zip(models, *actors.values()))
            image, alpha, _ = self.rasterize(
                *models,
                viewmats=torch.as_tensor(np.linalg.inv(model_pose), device="cuda", dtype=torch.float32)[None],
                Ks=self.intrinsics,
                width=self.width,
                height=self.height,
                near_plane=0.1,
                far_plane=1000.0,
                sh_degree=self.sh_degree,
                render_mode="RGB+ED",
                rasterize_mode="classic",
                packed=False,
            )
            alpha = alpha[0, ..., 0]
            color, depth = image[0, ..., :3], image[0, ..., 3]
            if self.sky is not None:
                pose = torch.as_tensor(model_pose, device="cuda", dtype=torch.float32)
                color = color + self._sky_rgb(pose) * (1 - alpha[..., None])
            rgb = (color.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()
            depth = depth.masked_fill((alpha < 0.1) | (depth <= 0), torch.nan)
            return CameraFrame(rgb, depth.cpu().numpy(), alpha.cpu().numpy(), camera_pose, sample_time_s, actor_ids)
