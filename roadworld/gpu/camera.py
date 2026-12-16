"""The task camera owns one exposure, including visibility, synthesis and JPEG.

The normal controller path transfers a compressed frame and compact counters.
Raw pixels, depth, provenance and labels are read only for an explicit inspection.
"""

from dataclasses import dataclass
import math

import numpy as np

from ..camera import _rigid_transform, mounted_pose
from ..protocol import CameraFrame
from . import driver, vehicles


from .projective import cloud, Projection


@dataclass(frozen=True)
class Picture:
    jpeg: bytes
    pose: np.ndarray
    counts: dict
    boxes: dict
    coverage: dict
    weights: dict


class Camera:
    @driver.on_device
    def __init__(self, provider, source, config, status):
        self.provider = provider
        self.source = source
        self.width = source.width
        self.height = source.height
        self.K = np.asarray(source.K, float)
        self.ego_from_camera = _rigid_transform(
            getattr(source, "ego_from_camera", config["ego_from_camera"]), "ego_from_camera"
        )
        self.projection = None
        self.gaussian = None
        self.scene = None
        with driver.transaction() as (device, info):
            if provider == "points":
                self.base = cloud(source)
                backend = "oriented-discs"
            elif provider == "scenery":
                from .landscape import Landscape

                self.scene = Landscape(device, source)
                backend = "landscape"
            elif provider == "district":
                from .district import District

                self.scene = District(device, source)
                backend = "district"
            elif provider in ("projective", "layered"):
                self.projection = Projection(device, source.photo if provider == "layered" else source)
                if provider == "layered":
                    self.gaussian = source.gaussian
                backend = "guided-gsplat" if self.gaussian else "projective"
            elif provider == "streetcrafter" and hasattr(source, "raster_device"):
                self.gaussian = source
                backend = "gsplat"
            elif ":" in provider:
                # The factory API is explicit startup configuration. Its own
                # background is external. Occlusion, actors and JPEG stay on GPU.
                backend = "external"
            else:
                raise RuntimeError(f"Unregistered GPU camera {provider}")
        self.external = backend == "external"
        if self.scene is None:
            info.pop("mesh_color_samples", None)
        if self.gaussian:
            from importlib.metadata import version

            info.update(
                field_input="checkpoint" if hasattr(self.gaussian, "model_from_world") else "ply",
                gsplat=version("gsplat"),
                torch=version("torch"),
            )
        self.status = dict(
            status,
            backend=f"roadworld.gpu.{backend}.v1",
            background=provider if not self.external else "external",
            **info,
        )

    @driver.on_device
    def prepare(self, ego, override=None):
        pose = (
            mounted_pose(_rigid_transform(ego, "ego"), self.ego_from_camera)
            if override is None
            else _rigid_transform(override, "camera")
        )
        with driver.transaction() as (device, _):
            self.scene.prepare(device, pose)

    def _begin(self, device, ego, time, override):
        if not math.isfinite(time):
            raise ValueError("expected a finite exposure timestamp")
        pose = (
            mounted_pose(_rigid_transform(ego, "ego"), self.ego_from_camera)
            if override is None
            else _rigid_transform(override, "camera")
        )
        if self.external:
            frame = self.source.draw(ego, time, world_from_camera=override)
            pose = _rigid_transform(frame.world_from_camera, "camera")
            if frame.rgb.dtype != np.uint8:
                raise ValueError("expected RGB8 from external renderer")
        device.begin(self.width, self.height, self.K, pose, np.linalg.inv(pose))
        if self.external:
            device.provided(frame.rgb, frame.depth_z_m, frame.alpha)
        elif self.scene:
            self.scene.draw(device, pose)
        elif self.projection:
            self.views = self.projection.draw(device, pose)
        elif not self.gaussian:
            device.points(self.base, False)
        if self.gaussian:
            guided = bool(self.projection)
            layers = self.gaussian.raster_device(pose, time, guided=guided)
            stream = self.gaussian.torch.cuda.current_stream()
            transform = getattr(self.gaussian, "model_from_world", None)
            sky_pose = transform @ pose if transform is not None else None
            device.gaussian(*layers, guided, stream.cuda_stream, sky_pose)
        return pose

    def _read(self, device, pose, time):
        rgb, depth, alpha, tags = device.diagnostic(False)
        if self.projection:
            from ..appearance import ProjectedFrame

            stats = self.projection.metrics(
                self.views, self.projection.totals(depth, tags), learned=bool(self.gaussian)
            )
            if self.gaussian:
                from ..layered_camera import LayeredFrame

                return LayeredFrame(
                    rgb,
                    depth,
                    alpha,
                    pose,
                    time,
                    reprojection=stats,
                    ray_source=tags[:, :, 0],
                    contributors=tags[:, :, 1],
                    blend=tags[:, :, 2],
                    fill=tags[:, :, 3],
                )
            return ProjectedFrame(
                rgb,
                depth,
                alpha,
                pose,
                time,
                reprojection=stats,
                ray_source=tags[:, :, 0],
                contributors=tags[:, :, 1],
            )
        return CameraFrame(rgb, depth, alpha, pose, time)

    @driver.on_device
    def draw(self, ego_pose, sample_time_s, *, world_from_camera=None):
        with driver.transaction() as (device, _):
            pose = self._begin(device, ego_pose, sample_time_s, world_from_camera)
            return self._read(device, pose, sample_time_s)

    @driver.on_device
    def expose(self, ego, time, override, instances, readout, appearances):
        with driver.transaction() as (device, _):
            pose = self._begin(device, ego, time, override)
            vehicles.draw(device, instances, pose, self.K)
            weights = {}
            if appearances:
                from .objects import paint

                weights = paint(device, instances, pose, appearances)
            if readout is not None:
                raw = self._read(device, pose, time)
                rgb, z, ids = device.diagnostic(True)
                readout.observe(raw, self.K, rgb, ids, z)
            jpeg, stats, rects = device.finish()
            counts = {}
            bounds = {}
            for obj, (n, x0, y0, x1, y1) in zip(instances, rects, strict=True):
                key = str(obj.actor_id)
                counts[key] = n
                if n:
                    bounds[key] = [x0, y0, x1, y1]
            coverage = dict(background_depth_fraction=stats[0] / (self.width * self.height))
            if self.projection:
                coverage.update(self.projection.metrics(self.views, stats, learned=bool(self.gaussian)))
            return Picture(jpeg, pose, counts, bounds, coverage, weights)
