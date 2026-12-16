"""Road-surface fitting for surveyed corridors with mixed bridge and ground levels.

The fit has three explicit supports: planimetric road area, a selected
vertical layer, and nearby measured points. No rectangular height field
is extrapolated across other structures, water or uncovered grid cells.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import shapely

from .cloud import flight_split


def road_samples(files, origin, domain, deck):
    selected = []
    # Small apron for the transition from a classified deck to an abutment.
    bridge = deck.buffer(1.5)
    under = deck.buffer(-1.0)
    for g in (domain, bridge, under):
        shapely.prepare(g)
    for path in files:
        cloud = np.load(path, mmap_mode="r")
        for i in range(0, len(cloud), 1_000_000):
            b = cloud[i:i+1_000_000]
            b = b[((b["class"] == 2) | (b["class"] == 17)) & (b["echo"] > 0)]
            x = b["x"].astype(np.float64) + origin[0]
            y = b["y"].astype(np.float64) + origin[1]
            mask = shapely.intersects_xy(domain, x, y)
            x, y, b = x[mask], y[mask], b[mask]
            high = (b["class"] == 17) & shapely.intersects_xy(bridge, x, y)
            low = (b["class"] == 2) & ~shapely.intersects_xy(under, x, y)
            if (high | low).any():
                selected.append(b[high | low])
    if not selected:
        raise ValueError("No measured road points")
    samples = np.concatenate(selected)
    group = flight_split(samples, origin)
    return samples, group


def _fit(x, y, z, weight):
    """Weighted plane with local intercept, stable in narrow sampling strips."""
    w = weight / np.maximum(weight.sum(axis=1, keepdims=True), 1.e-12)
    mean = lambda a: np.einsum("ij,ij->i", w, a)
    mx, my, mz = mean(x), mean(y), mean(z)
    dx, dy, dz = x-mx[:,None], y-my[:,None], z-mz[:,None]
    xx = mean(dx*dx) + .002
    yy = mean(dy*dy) + .002
    xy, xz, yz = mean(dx*dy), mean(dx*dz), mean(dy*dz)
    det = xx*yy - xy*xy
    ax = (yy*xz - xy*yz)/det
    ay = (xx*yz - xy*xz)/det
    intercept = mz - ax*mx - ay*my
    residual = dz - ax[:,None]*dx - ay[:,None]*dy
    return intercept, residual


def grade_conflicts(points, heights):
    """Detect isolated competing grades using training data only.

    A neighbouring roof, underpass or pit may also carry a 'ground' label.
    Keep an auditable void in ambiguous places instead of connecting levels.
    """
    if len(points) < 45:
        return np.zeros(len(points), dtype=bool)
    xy = np.floor(points).astype(np.int64)
    low = xy.min(0)
    size = int(np.ptp(xy[:,1])) + 1
    keys = (xy[:,0]-low[0])*size + xy[:,1]-low[1]
    order = np.lexsort((heights, keys))
    cells, first, n = np.unique(keys[order], return_index=True, return_counts=True)
    if len(cells) < 45:
        return np.zeros(len(points), dtype=bool)
    median = (heights[order[first + (n-1)//2]] + heights[order[first + n//2]]) * .5
    xy = np.column_stack([cells//size, cells%size])
    tree = cKDTree(xy)
    centre = np.empty(len(cells))
    for start in range(0, len(xy), 16000):
        look = slice(start, start + 16000)
        dist, ids = tree.query(xy[look], k=45, workers=2)
        # No remote extrapolation on disconnected regional islands.
        centre[look] = np.nanmedian(np.where(dist < 7.5, median[ids], np.nan), axis=1)
    return abs(heights-centre[np.searchsorted(cells, keys)]) > 1.2


class Interpolator:
    def __init__(self, reference):
        self.points = np.column_stack([reference[k] for k in ("x", "y")]).astype(np.float64)
        self.z = reference["z"].astype(np.float64)
        if len(reference) < 9 or not (np.isfinite(self.points).all() and np.isfinite(self.z).all()):
            raise ValueError("Too few finite reference points")
        self.conflict = grade_conflicts(self.points, self.z)
        self.omit = cKDTree(self.points[self.conflict]) if self.conflict.any() else None
        self.points = self.points[~self.conflict]
        self.z = self.z[~self.conflict]
        if len(self.z) < 9:
            raise ValueError("Insufficient points after competing grade check")
        self.tree = cKDTree(self.points)

    def query(self, xy, *, distance=4.0, neighbours=38, batch=24_000):
        """Local plane at each vertex, with a separate support count and radius."""
        levels = np.empty(len(xy), np.float64)
        radius = np.empty(len(xy), np.float32)
        count = np.zeros(len(xy), np.uint16)
        for start in range(0, len(xy), batch):
            row = slice(start, start + batch)
            b = xy[row]
            dist, ids = self.tree.query(b, k=min(len(self.z), neighbours), workers=2)
            radius[row] = dist[:, 0]
            x, y = (self.points[ids] - b[:,None,:]).transpose(2,0,1)
            z = self.z[ids]
            # Distant returns can span walls and multiple grades. Trim gross
            # vertical outliers, then downweight isolated returns in two passes.
            valid = (dist <= distance) & (np.abs(z - np.median(z, axis=1, keepdims=True)) < .6)
            weights = valid / (.65 + dist**2)
            w = weights
            for _ in range(2):
                _, r = _fit(x, y, z, w)
                w = weights / (1 + (r/.072)**2)
            estimate, _ = _fit(x, y, z, w)
            count[row] = np.count_nonzero(valid, axis=1)
            levels[row] = estimate
        levels[count < 8] = np.nan
        if self.omit:
            levels[self.omit.query(xy, distance_upper_bound=.8)[0] < .8] = np.nan
        return levels, count, radius


def _grid_mask(polygon, origin, spacing):
    from rasterio.features import rasterize
    from affine import Affine

    # A circle containing a square cell must fit inside the district. This
    # errs on the conservative side along diagonal kerbs and small islands.
    bounds = np.asarray(polygon.bounds).reshape(2,2) - origin[:2]
    lo = np.floor(bounds[0] / spacing).astype(int) - 1
    hi = np.ceil(bounds[1] / spacing).astype(int) + 1
    if (hi-lo).prod() > 100_000_000:
        raise ValueError("Too many candidate cells")
    x, y = [np.arange(a, b+1) * spacing for a, b in zip(lo, hi)]
    mask = rasterize(
        [(polygon.buffer(-spacing/np.sqrt(2)), 1)],
        out_shape=(len(y)-1, len(x)-1),
        transform=Affine(spacing, 0., x[0]+origin[0], 0., spacing, y[0]+origin[1]),
        dtype="uint8",
    )
    j, i = np.nonzero(mask)
    cells = np.sort(i * (len(y)-1) + j)
    if not len(cells):
        raise ValueError("No road cells inside the survey area")
    return x, y, cells


def corners(cells, ny):
    i00 = cells + cells // (ny - 1)
    return np.stack([i00, i00+1, i00+ny, i00+ny+1], axis=-1)


def smooth(heights, faces, rounds):
    """Smooth over grid edges of supported cells, never across an island."""
    z = heights.copy()
    edge = faces[:, [0, 1, 3, 2]]
    source, target = edge.ravel(), np.roll(edge, 1, axis=1).ravel()
    degree = np.bincount(source, minlength=len(z)) + np.bincount(target, minlength=len(z))
    for i in range(rounds):
        neighbours = (np.bincount(source, weights=z[target], minlength=len(z))
                      + np.bincount(target, weights=z[source], minlength=len(z)))
        z = (z*2 + neighbours)/(degree+2)
    return z


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    cells: np.ndarray
    vertices: np.ndarray
    corners: np.ndarray
    support: np.ndarray
    radius: np.ndarray
    requested: int

    @classmethod
    def build(cls, model, domain, origin, *, spacing=.3125, smoothing=6):
        x, y, cells = _grid_mask(domain, origin, spacing)
        flat, index = np.unique(corners(cells, len(y)), return_inverse=True)
        indices = index.reshape(-1,4)
        xy = np.column_stack([x[flat//len(y)], y[flat%len(y)]])
        raw, support, radius = model.query(xy)
        keep = np.isfinite(raw[indices]).all(axis=1)
        around = raw[indices[:,[0,1,3,2,0]]]
        keep &= (np.abs(np.diff(around,axis=1)) <= .4*spacing).all(axis=1)
        if not keep.any():
            raise ValueError("No supported contact cells")
        used, inverse = np.unique(indices[keep], return_inverse=True)
        faces = inverse.reshape(-1,4).astype(np.int32)
        z = smooth(raw[used], faces, smoothing)
        xyz = np.column_stack((xy[used], z)).astype(np.float32)
        return cls(x, y, cells[keep], xyz, faces, support[used], radius[used], len(cells))

    def write(self, directory):
        root = Path(directory)
        root.mkdir(exist_ok=True, parents=True)
        i00, i01, i10, i11 = self.corners.T
        triangles = np.concatenate([
            np.stack([i00, i10, i11], axis=1),
            np.stack([i00, i11, i01], axis=1),
        ])
        np.savez_compressed(root/"contact_mesh.npz", vertices=self.vertices, triangles=triangles,
                            material_ids=np.zeros(len(triangles), np.uint8))
        np.savez_compressed(
            root/"coverage.npz", grid_encoding="roadworld.sparse-grid.v1", x_m=self.x, y_m=self.y,
            valid_cells_flat=self.cells.astype("<i4"), vertex_z_m=self.vertices[:,2],
            vertex_support_count=self.support, nearest_point_m=self.radius,
        )
        step = float(self.x[1] - self.x[0])
        total = (len(self.x)-1)*(len(self.y)-1)
        return dict(
            mesh="contact_mesh.npz", coverage="coverage.npz", spacing_m=step,
            bounds_xy_m=[[float(self.x[0]), float(self.y[0])], [float(self.x[-1]), float(self.y[-1])]],
            vertices=len(self.vertices), triangles=len(triangles),
            observed_area_fraction=len(self.cells)/total,
            supported_area_m2=len(self.cells)*step**2, unsupported_cells=total-len(self.cells),
            requested_road_cells=self.requested, supported_road_fraction=len(self.cells)/self.requested,
            material_ids={"0": "asphalt"},
        )
