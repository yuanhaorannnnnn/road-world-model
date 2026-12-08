"""A headless Pyrender camera for the road contact mesh."""

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np

from .camera import _rigid_transform
from .protocol import CameraFrame
from .scene import file_sha256


def open_camera(package, manifest, calibration, *, checkpoint=None):
    if checkpoint is not None:
        raise ValueError("the mesh renderer uses the road package contact mesh; omit --checkpoint")
    if os.environ.get("PYOPENGL_PLATFORM") not in ("egl", "osmesa"):
        raise ValueError("set PYOPENGL_PLATFORM=egl or osmesa before starting the mesh renderer")
    mesh_path = package / manifest["contact"]["mesh"]
    return MeshCamera(mesh_path, calibration), {
        "backend": "pyrender", "asset_format": "road-contact-mesh",
        "asset_sha256": file_sha256(mesh_path), "coverage": "contact mesh only",
    }


class MeshCamera:
    def __init__(self, mesh_path, calibration):
        import pyrender
        import trimesh

        self.renderer_api = pyrender
        self.width, self.height = calibration["width"], calibration["height"]
        self.K = np.asarray(calibration["K"], dtype=np.float32)
        self.ego_from_camera = _rigid_transform(calibration["ego_from_camera"], "ego_from_camera")
        with np.load(mesh_path, allow_pickle=False) as mesh:
            vertices, faces = mesh["vertices"], mesh["triangles"]
            material = mesh.get("material_ids", np.zeros(len(faces), dtype=np.uint8))
        colors = np.array([[88, 97, 105, 255], [191, 145, 83, 255]], dtype=np.uint8)
        geometry = trimesh.Trimesh(vertices=vertices, faces=faces, process=False,
                                   face_colors=colors[(material != 0).astype(int)])
        self.scene = pyrender.Scene(bg_color=[0.23, 0.30, 0.38, 1.0])
        self.scene.add(pyrender.Mesh.from_trimesh(geometry, smooth=False))
        self.sensor = self.scene.add(pyrender.IntrinsicsCamera(
            self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2], znear=0.1, zfar=220
        ))
        self.renderer = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mesh-camera")

    def draw(self, ego_pose, sample_time_s, *, world_from_camera=None):
        return self.worker.submit(self._draw, ego_pose, sample_time_s, world_from_camera).result()

    def _draw(self, ego_pose, sample_time_s, world_from_camera):
        pose = ego_pose @ self.ego_from_camera if world_from_camera is None else world_from_camera
        # OpenGL looks down -Z with Y up; the platform optical frame is +Z forward, Y down.
        self.scene.set_pose(self.sensor, pose @ np.diag([1., -1., -1., 1.]))
        if self.renderer is None:
            self.renderer = self.renderer_api.OffscreenRenderer(self.width, self.height)
        flags = self.renderer_api.RenderFlags
        rgb, depth = self.renderer.render(self.scene, flags=flags.FLAT | flags.SKIP_CULL_FACES)
        valid = depth > 0
        depth[~valid] = np.nan
        return CameraFrame(rgb, depth, valid.astype(np.float32), pose, sample_time_s)
