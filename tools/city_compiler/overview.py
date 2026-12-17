"""Streaming top-down relief preview in the corridor's principal frame."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .geometry import jpeg


class Overview:
    size = (1280, 720)

    def __init__(self, ctx):
        self.ctx = ctx
        axis = np.linalg.eigh(np.cov(ctx.xyz[:, :2].T))[1][:, -1]
        if axis @ (ctx.xyz[-1, :2] - ctx.xyz[0, :2]) < 0:
            axis *= -1
        self.transform = np.array([axis, [axis[1], -axis[0]]]).T
        xy = ctx.xyz[:, :2] @ self.transform
        self.centre = (xy.min(0) + xy.max(0)) / 2
        margin = np.clip(ctx.length * 0.22, 30, 220)
        self.scale = min((np.array(self.size) - 64) / (np.ptp(xy, axis=0) + margin * 2))
        self.height = np.full(self.size[::-1], -np.inf, np.float32)

    def pixels(self, xy):
        return np.rint((xy @ self.transform - self.centre) * self.scale + np.array(self.size) * 0.5).astype(int)

    def add(self, mesh):
        if "poster_jpg" in self.ctx.inputs:
            return
        xy = self.pixels(mesh.xyz[:, :2])
        keep = ((xy >= 0) & (xy < self.size)).all(1)
        np.maximum.at(self.height, tuple(xy[keep].T[::-1]), mesh.xyz[keep, 2])
        # Sparse footprint and GML roofs need interiors, dense aerial meshes
        # already supply samples throughout each roof.
        if mesh.label == "Facade":
            roof = Image.new("F", self.size, -np.inf)
            paint = ImageDraw.Draw(roof)
            for face in mesh.faces[np.argsort(mesh.xyz[mesh.faces, 2].mean(1))]:
                paint.polygon(list(map(tuple, xy[face])), fill=float(mesh.xyz[face, 2].mean()))
            np.maximum(self.height, np.asarray(roof), out=self.height)

    def render(self):
        if "poster_jpg" in self.ctx.inputs:
            with Image.open(self.ctx.file(self.ctx.inputs["poster_jpg"])) as image:
                image.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
                return jpeg(image), list(image.size)
        distance, nearest = distance_transform_edt(~np.isfinite(self.height), return_indices=True)
        z = self.height[tuple(nearest)] - np.median(self.ctx.xyz[:, 2])
        dy, dx = np.gradient(gaussian_filter(z, 1.25))
        shade = np.clip(0.55 + 0.003 * z + 0.24 * np.tanh((dx + dy) / 3), 0.12, 1)
        shade *= np.clip(1 - distance / 10, 0, 1)
        yy, xx = np.indices(self.height.shape)
        grid = ((xx % 80 == 0) | (yy % 80 == 0)) * 6.0
        rgb = [16, 32, 47] + shade[:, :, None] * [146, 177, 182] + grid[:, :, None]
        image = Image.fromarray(rgb.astype("u1"))
        draw = ImageDraw.Draw(image)
        route = list(map(tuple, self.pixels(self.ctx.xyz[:, :2])))
        draw.line(route, fill=(15, 59, 75), width=9, joint="curve")
        draw.line(route, fill=(115, 239, 221), width=4, joint="curve")
        for x, y in (route[0], route[-1]):
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=(233, 254, 255))
        metres = 10 ** int(np.floor(np.log10(200 / self.scale)))
        x = 48 + round(self.scale * metres)
        draw.line([(48, 660), (48, 666), (x, 666), (x, 660)], fill="white", width=2)
        draw.text((48, 637), f"{metres:g} m", fill="white", font_size=14)
        return jpeg(image), list(self.size)
