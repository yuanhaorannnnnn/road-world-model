"""Draw parametric scenery over the original point-based optical support."""

import numpy as np

from .projective import cloud
from .surfaces import EMPTY, IDENTITY, Lighting, retain, texture


class Landscape:
    def __init__(self, device, source):
        self.points = cloud(source)
        scene = source.scene
        mesh = scene.mesh
        # Materials and normals are per triangle in the authored mesh.
        tri = np.empty((len(mesh.faces), 3, 14), np.float32)
        tri[:, :, :5] = mesh.vertices[mesh.faces]
        tri[:, :, 5:8] = mesh.material[:, None, :3] / np.float32(255)
        tri[:, :, 8:11] = scene.normals[:, None]
        tri[:, :, 11:13] = mesh.material[:, None, 3:5] / np.float32(255)
        tri[:, :, 13] = mesh.material[:, None, 5]
        handle = retain(self, device.upload(tri.reshape(-1, 14), EMPTY))
        self.meshes = (np.array([[handle, 0, 0, 0, 0]], np.int32), IDENTITY[None])
        self.centre = scene.chart[:2]
        self.span = scene.chart[2]
        self.lighting = Lighting(
            scene.sun,
            texture(device, self, scene.sky),
            texture(device, self, scene.noise, True),
            scene.sea_level,
            city=False,
            road=scene.half_width,
        )

    def draw(self, device, pose):
        device.points(self.points, False)
        self.lighting.draw(device, pose, self.centre, self.span, lambda: self.meshes, lambda: self.meshes)
