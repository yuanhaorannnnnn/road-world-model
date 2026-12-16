"""Static SG/SC checkpoint inference for task cameras.

The capture timeline never owns simulated traffic. Only the background and
optional float sky are uploaded. Do not import training code or its config.
"""

from math import isqrt

import numpy as np

from ..camera import _rigid_transform
from ..gaussian import background_state
from ..gsplat_camera import cube_faces, render_field


class CheckpointCamera:
    renderer_name = "gsplat.rendering.rasterization"
    rasterize_mode = "classic"

    def __init__(self, checkpoint, calibration):
        self.width, self.height = calibration["width"], calibration["height"]
        self.K = np.asarray(calibration["K"], dtype=np.float32)
        if (
            self.K.shape != (3, 3)
            or not np.isfinite(self.K).all()
            or min(self.K[0, 0], self.K[1, 1]) <= 0
            or not np.allclose(self.K[2], [0, 0, 1])
            or self.K[0, 1] != 0
            or self.K[1, 0] != 0
        ):
            raise ValueError("expected a finite zero-skew pinhole calibration")
        self.ego_from_camera = _rigid_transform(calibration["ego_from_camera"], "ego_from_camera")
        self.model_from_world = _rigid_transform(calibration["model_from_world"], "model_from_world")
        self.checkpoint_format = calibration["checkpoint_format"]

        import torch
        from gsplat.rendering import rasterization

        if not torch.cuda.is_available():
            raise RuntimeError("Gaussian task cameras require CUDA")
        self.torch = torch
        self.render = rasterization
        self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode():
            state = background_state(checkpoint, self.checkpoint_format)
            background = state["background"]

            def upload(name):
                return background[name].to(self.device, non_blocking=True).contiguous()

            self.xyz = upload("xyz")
            self.background_count = len(self.xyz)
            self.rot = torch.nn.functional.normalize(upload("rotation"))
            self.scales = upload("scaling").exp()
            self.opacity = upload("opacity")[:, 0].sigmoid()
            self.sh = torch.cat((upload("feature_dc"), upload("feature_rest")), dim=1)
            self.degree = isqrt(self.sh.shape[1]) - 1
            self.intrinsics = torch.tensor(self.K, device=self.device)[None]
            self.cube = None
            if "sky_cubemap" in state:
                cube = state["sky_cubemap"]["params"]["sky_cube_map"]
                if self.checkpoint_format == "street_gaussians":
                    cube = torch.logit(cube, eps=torch.finfo(cube.dtype).eps)
                self.cube = cube_faces(cube.to(self.device).sigmoid())

    def raster_device(self, pose, sample_time_s, *, guided):
        torch = self.torch
        with torch.inference_mode():
            # Preserve the checkpoint camera's fp32 inversion, including its
            # rounding at visibility/occlusion boundaries.
            c2w = torch.tensor(self.model_from_world @ pose, dtype=torch.float32, device=self.device)
            view = torch.linalg.inv(c2w)
            _, image, alpha = render_field(self, view, "RGB" if guided else "RGB+ED")
            return image[0].contiguous(), alpha[0, :, :, 0].contiguous(), None, self.cube
