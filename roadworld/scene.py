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


class _SparseHeights:
    """Look up only vertices incident to surveyed cells, in C index order."""

    def __init__(self, ids, z, stride):
        self.ids = ids
        self.values = z
        self.stride = stride

    def __getitem__(self, indices):
        x, y = indices
        key = x * self.stride + y
        i = self.ids.searchsorted(key)
        if np.ndim(key) == 0:
            return self.values[i] if i < len(self.ids) and self.ids[i] == key else np.nan
        i = np.minimum(i, len(self.ids) - 1)
        return np.where(self.ids[i] == key, self.values[i], np.nan)


def _read_sparse(data, x, y):
    # The same validity matrix is consumed by the scenario editor and bitpack
    # export. A sparse height array avoids expanding a lake into float pixels.
    if (str(data["grid_encoding"]) != "roadworld.sparse-grid.v1"
            or any(a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all()
                   or not np.all(a[1:] > a[:-1]) for a in (x, y))
            or len(x) * len(y) > 100_000_000):
        raise ValueError("Invalid sparse coverage axes or version")
    cells = data["valid_cells_flat"]
    nx, ny = len(x)-1, len(y)-1
    if (cells.ndim != 1 or not 0 < cells.size <= 4_000_000
            or cells.dtype.kind not in "iu" or cells[0] < 0 or cells[-1] >= nx * ny
            or np.any(cells[1:] <= cells[:-1])):
        raise ValueError("Invalid sparse cell indices")
    valid = np.zeros((nx, ny), dtype=bool)
    valid.ravel()[cells] = True
    cells = cells.astype(np.int64)
    base = cells + cells // ny
    ids = np.unique(np.concatenate([base, base+1, base+ny+1, base+ny+2]))
    heights = data["vertex_z_m"]
    if heights.shape != ids.shape or heights.dtype.kind != "f" or not np.isfinite(heights).all():
        raise ValueError("Invalid sparse vertex heights")
    return valid, _SparseHeights(ids, heights, ny+1)


class RoadSurface:
    """Piecewise planar road query using the same diagonal as the contact mesh."""

    def __init__(self, coverage_path: Path):
        with np.load(coverage_path) as data:
            self.x = data['x_m']
            self.y = data['y_m']
            if "grid_encoding" in data:
                self.valid, self.z = _read_sparse(data, self.x, self.y)
            else:
                self.z = data['vertex_z_m']
                self.valid = data['valid_cells']

    def height_at(self, x: float, y: float) -> float | None:
        """Scalar dynamics query. Avoid building normal arrays on every physics step."""
        x, y = np.float64(x), np.float64(y)
        if not (self.x[0] <= x <= self.x[-1] and self.y[0] <= y <= self.y[-1]):
            return None
        i = min(self.x.searchsorted(x, side="right") - 1, len(self.x) - 2)
        j = min(self.y.searchsorted(y, side="right") - 1, len(self.y) - 2)
        if not self.valid[i, j]:
            # An adjacent triangle can own an exact edge of a missing cell.
            # Keep the incident-cell search and its priority in one place.
            if x != self.x[i] and y != self.y[j]:
                return None
            z, _ = self.heights((x, y))
        else:
            u = (x - self.x[i]) / (self.x[i + 1] - self.x[i])
            v = (y - self.y[j]) / (self.y[j + 1] - self.y[j])
            a, b = self.z[i, j], self.z[i + 1, j + 1]
            if u >= v:
                c = self.z[i + 1, j]
                z = a + (c - a) * u + (b - c) * v
            else:
                c = self.z[i, j + 1]
                z = a + (b - c) * u + (c - a) * v
        return float(z) if np.isfinite(z) else None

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
