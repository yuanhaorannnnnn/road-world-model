"""Metric ortho-rectification of a textured triangle neighbourhood.

Used for measuring the projected source, cross-checking elevations and
transferring photographed textures to the separate measured surface.
"""
from functools import lru_cache
from io import BytesIO

import numpy as np
from numba import njit
import shapely


@njit(cache=True)
def _draw(positions, uv, triangles, image, pixels, depth, lo, hi):
    h, w = depth.shape
    for v0, v1, v2 in triangles:
        a, b, c = positions[v0], positions[v1], positions[v2]
        if max(a[2], b[2], c[2]) < lo or min(a[2], b[2], c[2]) > hi:
            continue
        u = b-a
        v = c-a
        det = u[0]*v[1] - u[1]*v[0]
        if abs(det) < 1.e-8:
            continue
        xmin = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        xmax = min(w-1, int(np.floor(max(a[0], b[0], c[0]))))
        ymin = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        ymax = min(h-1, int(np.floor(max(a[1], b[1], c[1]))))
        if xmax < xmin or ymax < ymin:
            continue
        for y in range(ymin, ymax+1):
            for x in range(xmin, xmax+1):
                s = ((x-a[0])*v[1]-(y-a[1])*v[0])/det
                t = ((y-a[1])*u[0]-(x-a[0])*u[1])/det
                if s < -1.e-7 or t < -1.e-7 or s+t > 1.0000001:
                    continue
                z = a[2]+s*u[2]+t*v[2]
                if not lo <= z <= hi or z <= depth[y,x]:
                    continue
                depth[y,x] = z
                if image.size == 0:
                    continue
                tex_u = (uv[v0,0]*(1-s-t) + uv[v1,0]*s + uv[v2,0]*t)*image.shape[1] - .5
                tex_v = (uv[v0,1]*(1-s-t) + uv[v1,1]*s + uv[v2,1]*t)*image.shape[0] - .5
                px = min(image.shape[1]-1., max(0., tex_u))
                py = min(image.shape[0]-1., max(0., tex_v))
                ix, iy = int(px), int(py)
                jx, jy = min(ix+1, image.shape[1]-1), min(iy+1, image.shape[0]-1)
                f, g = px-ix, py-iy
                for k in range(3):
                    v1a = (1-f)*image[iy,ix,k]+f*image[iy,jx,k]
                    v2a = (1-f)*image[jy,ix,k]+f*image[jy,jx,k]
                    pixels[y,x,k] = min(255., max(0., v1a*(1-g)+v2a*g+.5))


class OrthoProjector:
    def __init__(self, tiles):
        self.tiles = tiles

    @lru_cache(maxsize=96)
    def photos(self, key):
        import cv2

        decoded = []
        for patch in self.tiles.read(key):
            src = cv2.imdecode(np.frombuffer(patch.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if src is None:
                raise ValueError("Cannot decode source image")
            decoded.append(np.ascontiguousarray(src[:,:,::-1]))
        return decoded

    def project(self, origin, right, up, size, resolution, *, depth=(-3., 3.), level=14, rgb=True):
        """Origin at the lower left *edge*, pixel centres at half-texel offsets."""
        width, height = size
        if not (0 < width <= 8192 and 0 < height <= 8192 and resolution > 0):
            raise ValueError("Invalid projection extent")
        basis = np.stack([right, up, np.cross(right, up)]).astype(np.float64)
        if not np.allclose(basis @ basis.T, np.eye(3), atol=1.e-6):
            raise ValueError("Expected orthonormal projection axes")
        corners = (origin + np.array([[u,v,d]for u in (0,width*resolution)
                                      for v in (0,height*resolution)for d in depth]) @ basis)
        footprint = shapely.box(*corners[:,:2].min(0), *corners[:,:2].max(0))
        z = np.full((height,width), -np.inf, np.float32)
        pixels = np.zeros((height,width,3), np.uint8) if rgb else np.zeros((0,0,3), np.uint8)
        matrix = basis * np.array([1./resolution, -1./resolution, 1.])[:,None]
        for key in self.tiles.near(footprint, level):
            for i, patch in enumerate(self.tiles.read(key)):
                pos = (patch.enu.astype(np.float64)-origin) @ matrix.T + [-.5, height-.5, 0.]
                _draw(pos, patch.uv, patch.faces, self.photos(key)[i] if rgb else pixels,
                      pixels, z, depth[0], depth[1])
        z[~np.isfinite(z)] = np.nan
        return pixels, z
