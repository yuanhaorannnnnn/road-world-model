"""Static GPU inference over the same full-precision data used by the CPU camera.

This path never imports a training configuration, model class, or pickle.
The sky uses the existing six exported faces. The optical depth here is a
diagnostic. The layered camera always takes occlusion from its metric guide.
"""

from math import isqrt
from threading import RLock

import numpy as np

from .cpu_gaussian import PortableCamera, load_model, metadata
from .protocol import CameraFrame

BACKEND = "roadworld.gsplat.v1"


def cube_faces(faces):
    """Six RGB faces to a single image, keeping gradients for local fitting."""
    side = faces.shape[1]
    return faces.reshape(6 * side, side, 3).permute(2, 0, 1).unsqueeze(0).contiguous()


def sample_sky(cube, rays):
    """Sample the six stacked, face-clamped images with one bilinear lookup."""
    import torch
    from torch.nn.functional import grid_sample

    axis = torch.argmax(rays.abs(), dim=-1)
    scale = rays.abs().amax(dim=-1).clamp_min(1.0e-12)
    X, Y, Z = (rays / scale[..., None]).unbind(dim=-1)
    face = 2 * axis + (rays.gather(-1, axis[..., None]).squeeze(-1) < 0)
    s = torch.where(axis == 0, torch.where(X > 0, -Z, Z), torch.where((axis == 2) & (Z < 0), -X, X))
    t = torch.where(axis == 1, torch.where(Y > 0, Z, -Z), -Y)
    bound = 1.0 - 1.0 / cube.shape[-1]
    uv = torch.stack((s.clamp(-bound, bound), (t.clamp(-bound, bound) + 2 * face - 5) / 6), dim=-1)
    return grid_sample(cube, uv[None], mode="bilinear", padding_mode="border", align_corners=False)[
        0
    ].permute(1, 2, 0)


def render_field(field, view, mode):
    """Common calibrated gsplat projection for PLY and checkpoint fields."""
    image, coverage, _ = field.render(
        field.xyz,
        field.rot,
        field.scales,
        field.opacity,
        field.sh,
        view[None],
        field.intrinsics,
        field.width,
        field.height,
        near_plane=0.1,
        far_plane=1000.0,
        eps2d=0.3,
        sh_degree=field.degree,
        packed=False,
        render_mode=mode,
        rasterize_mode="classic",
    )
    return view, image, coverage


class DirectCamera(PortableCamera):
    """GPU assets are immutable per loaded world and share the service's render lock."""

    def __init__(self, cloud, calibration):
        super().__init__(cloud, calibration, max_pixels=4096 * 4096)
        import torch
        from gsplat.rendering import rasterization

        if not torch.cuda.is_available():
            raise RuntimeError(
                "direct gsplat inference needs an available CUDA device"
            )
        self.render = rasterization
        self.lock = RLock()
        self.torch = torch
        self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode(), self.lock:
            tensor = torch.as_tensor(cloud.data, device=self.device, dtype=torch.float32)
            n = len(cloud.data)
            coeff = (tensor.shape[1] - 17) // 3
            self.degree = isqrt(coeff + 1) - 1
            self.xyz = tensor[:, :3].contiguous()
            self.scales = tensor[:, -7:-4].exp()
            self.rot = tensor[:, -4:].contiguous()
            self.opacity = tensor[:, -8].sigmoid()
            self.sh = torch.cat(
                (tensor[:, None, 6:9], tensor[:, 9:-8].reshape(n, 3, coeff).transpose(1, 2)), dim=1
            )
            self.intrinsics = torch.tensor(self.K, device=self.device, dtype=torch.float32)[None]
            self.cube = None
            if cloud.sky.shape[1] > 1 or cloud.sky.any():
                self.cube = cube_faces(
                    torch.tensor(cloud.sky, device=self.device, dtype=torch.float32) / 255.0
                )
        self.rays = None
        self.cloud = None

    def _raster(self, pose, mode):
        torch = self.torch
        view = torch.tensor(np.linalg.inv(pose), dtype=torch.float32, device=self.device)
        return render_field(self, view, mode)

    def raster_device(self, pose, sample_time_s, *, guided):
        """Keep the image and coverage resident until the common GPU resolve."""
        torch = self.torch
        with self.lock, torch.inference_mode():
            _, image, coverage = self._raster(pose, "RGB" if guided else "RGB+ED")
            return image[0].contiguous(), coverage[0, :, :, 0].contiguous(), None, self.cube

    def draw(self, world_from_ego, sample_time_s, *, world_from_camera=None):
        pose = self.camera_pose(world_from_ego, sample_time_s, world_from_camera)
        torch = self.torch
        with self.lock, torch.inference_mode():
            view, image, coverage = self._raster(pose, "RGB+ED")
            rgb = image[0, :, :, :3]
            alpha = coverage[0, :, :, 0]
            if self.cube is not None:
                if self.rays is None:
                    ys, xs = torch.meshgrid(
                        torch.arange(self.height, device=self.device, dtype=torch.float32) + 0.5,
                        torch.arange(self.width, device=self.device, dtype=torch.float32) + 0.5,
                        indexing="ij",
                    )
                    inverse = torch.tensor(self.inverse, dtype=torch.float32, device=self.device)
                    self.rays = torch.stack((xs, ys, torch.ones_like(ys)), dim=-1) @ inverse.T
                direction = self.rays @ view[:3, :3]
                sky = sample_sky(self.cube, direction)
                rgb = rgb + (1.0 - alpha[:, :, None]) * sky
            data = (rgb.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)
            depth = image[0, :, :, 3]
            depth = depth.masked_fill((alpha < 0.1) | (depth <= 0), torch.nan)
            return CameraFrame(
                data.cpu().numpy(), depth.contiguous().cpu().numpy(), alpha.cpu().numpy(), pose, sample_time_s
            )


def open_camera(package, manifest, config):
    model = load_model(package, manifest)
    return DirectCamera(model, config), metadata(manifest, BACKEND, "gsplat_classic")
