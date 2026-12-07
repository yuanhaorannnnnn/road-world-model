"""Read the recorded road package without generating geometry outside its support."""

from hashlib import sha256
from pathlib import Path

import numpy as np


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RoadSurface:
    """Piecewise planar road query using the same diagonal as the contact mesh."""

    def __init__(self, coverage_path: Path):
        with np.load(coverage_path) as data:
            self.x = data['x_m']
            self.y = data['y_m']
            self.z = data['vertex_z_m']
            self.valid = data['valid_cells']

    def heights(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return surface height and upward normal. Missing geometry is NaN."""
        points = np.asarray(xy, dtype=float)
        px, py = points[..., 0], points[..., 1]
        in_bounds = (self.x[0] <= px) & (px <= self.x[-1]) & (self.y[0] <= py) & (py <= self.y[-1])
        # Clipping keeps exact top/right edges in the final cell.
        ix = np.clip(np.searchsorted(self.x, px, side='right') - 1, 0, len(self.x) - 2)
        iy = np.clip(np.searchsorted(self.y, py, side='right') - 1, 0, len(self.y) - 2)
        inside = in_bounds & self.valid[ix, iy]
        # A boundary shared by a missing cell and a real triangle still belongs
        # to the contact mesh. Check incident cells only on exact grid lines.
        left = (ix > 0) & (px == self.x[ix])
        below = (iy > 0) & (py == self.y[iy])
        for on_boundary, x_step, y_step in ((left, 1, 0), (below, 0, 1), (left & below, 1, 1)):
            x_candidate = np.maximum(0, ix - x_step)
            y_candidate = np.maximum(0, iy - y_step)
            use = ~inside & in_bounds & on_boundary & self.valid[x_candidate, y_candidate]
            ix = np.where(use, x_candidate, ix)
            iy = np.where(use, y_candidate, iy)
            inside |= use
        dx = self.x[ix + 1] - self.x[ix]
        dy = self.y[iy + 1] - self.y[iy]
        u = (px - self.x[ix]) / dx
        v = (py - self.y[iy]) / dy
        z00 = self.z[ix, iy]
        z10 = self.z[ix + 1, iy]
        z01 = self.z[ix, iy + 1]
        z11 = self.z[ix + 1, iy + 1]
        along_x = np.where(u >= v, z10 - z00, z11 - z01)
        along_y = np.where(u >= v, z11 - z10, z01 - z00)
        z = z00 + along_x * u + along_y * v
        normal = np.stack((-along_x / dx, -along_y / dy, np.ones_like(z)), axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        return np.where(inside, z, np.nan), np.where(inside[..., None], normal, np.nan)
