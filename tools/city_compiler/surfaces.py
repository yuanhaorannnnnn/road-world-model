"""Sparse contact support, class-aware airborne returns and ortho sampling."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from .geometry import Mesh, normals

# Ordered precedence, display tint (linear), estimated kerb rise over terrain.
SURFACES = {
    "roadbed": ("Roadbed", (0.16, 0.17, 0.19), 0),
    "plaza": ("Paving", (0.48, 0.44, 0.41), 0.1),
    "sidewalk": ("Sidewalk", (0.41, 0.43, 0.46), 0.125),
    "median": ("Median", (0.24, 0.32, 0.22), 0.15),
    "curb": ("Curb", (0.55, 0.55, 0.53), 0.15),
    "crosswalk": ("Crosswalk", (0.78, 0.79, 0.76), 0),
}


class Ortho:
    """North-up raster, sampled lazily by window for production mosaics."""

    def __init__(self, ctx):
        self.info = ctx.inputs.get("ortho")
        if not self.info:
            return
        path = ctx.file(self.info["path"])
        self.ds = None
        if "bounds_xy_m" in self.info:
            self.image = Image.open(path)
            self.bounds = ctx.local(self.info["bounds_xy_m"], self.info.get("frame", "projected"))
        else:
            try:
                import rasterio
            except ImportError as exc:
                raise ValueError("GeoTIFF requires rasterio or supply a prepared image + bounds_xy_m") from exc
            self.ds = rasterio.open(path)
            self.image = self.ds
            t = self.ds.transform
            if t.b or t.d or t.a <= 0 or t.e >= 0:
                raise ValueError("warp ortho north-up before compiling")
            self.bounds = ctx.local(np.array(self.ds.bounds).reshape(2, 2), self.info.get("frame", "projected"))
        self.scale = [self.image.width, self.image.height] / (self.bounds[1] - self.bounds[0])

    def sample(self, xy):
        pixel = (xy - self.bounds[0]) * self.scale
        pixel[:, 1] = self.image.height - pixel[:, 1]
        ix = np.floor(pixel).astype(int)
        if (ix < 0).any() or (ix >= [self.image.width, self.image.height]).any():
            raise ValueError("orthophoto does not cover source geometry")
        colors = np.empty((len(ix), 3), np.uint8)
        key = (ix[:, 0] // 1024) * 1000000 + ix[:, 1] // 1024
        order = key.argsort()
        for ids in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
            lo, hi = ix[ids].min(0), ix[ids].max(0) + 1
            if self.ds:
                data = self.ds.read([1, 2, 3], window=((lo[1], hi[1]), (lo[0], hi[0]))).transpose(1, 2, 0)
            else:
                data = np.asarray(self.image.crop((*lo, *hi)).convert("RGB"))
            x, y = (ix[ids] - lo).T
            colors[ids] = data[y, x]
        return colors

    def close(self):
        if self.info:
            self.image.close()


def _returns(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as a:
            points = a["points"] if "points" in a else a["xyz"]
            yield points, a.get("classification", a.get("survey_class")), a.get("rgb")
    else:
        try:
            import laspy
        except ImportError as exc:
            raise ValueError("LAS/LAZ requires laspy (lazrs for LAZ) or preconvert to classified NPZ") from exc
        with laspy.open(path) as src:
            for a in src.chunk_iterator(500000):
                color = np.column_stack((a.red, a.green, a.blue)) if hasattr(a, "red") else None
                use = ~(np.asarray(a.withheld, bool) | np.asarray(a.synthetic, bool))
                yield a.xyz[use], np.asarray(a.classification)[use], color[use] if color is not None else None


def _pca(points, step):
    tree = cKDTree(points)
    result = np.zeros_like(points)
    result[:, 2] = 1
    if len(points) >= 3:
        for i in range(0, len(points), 32768):
            q = points[i : i + 32768]
            d, idx = tree.query(q, k=min(len(points), 12))
            offsets = points[idx] - q[:, None]
            offsets[d > max(1.5, step * 4)] = 0
            w, v = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
            good = w[:, 1] > 1.0e-9
            result[i : i + len(q)][good] = v[good, :, 0]
    result[result[:, 2] < 0] *= -1
    return result


class Survey:
    def __init__(self, ctx, ortho):
        self.ctx = ctx
        self.ground = self.roof = None
        source = ctx.inputs.get("lidar_npz_or_las")
        self.voxel = float(ctx.plan.get("voxel_m", 0.25))
        if not source:
            self.source = "mesh-sampled"
            return
        self.source = "classified-airborne"
        batches = []
        for path in ctx.paths(source):
            for xyz, cls, rgb in _returns(path):
                if not len(xyz):
                    continue
                if xyz.ndim != 2 or xyz.shape[1] != 3:
                    raise ValueError("expected airborne XYZ")
                if cls is None or cls.shape != (len(xyz),) or cls.dtype.kind not in "ui":
                    raise ValueError("classified airborne input requires integer classification[N]")
                xyz = ctx.local(xyz, ctx.inputs.get("lidar_frame", "auto"))
                keep = np.isin(cls, ctx.plan.get("lidar_classes", [2, 3, 4, 5, 6, 9, 11, 17])) & (
                    ctx.tree.query(xyz[:, :2])[0] <= ctx.plan.get("lidar_radius_m", 100)
                )
                if not keep.any():
                    continue
                if rgb is None:
                    rgb = np.full(xyz.shape, 160, np.uint8)
                if rgb.shape != xyz.shape or not np.isfinite(rgb).all():
                    raise ValueError("invalid RGB returns")
                batches.append(
                    (
                        xyz[keep].astype("f4"),
                        cls[keep].astype("u1"),
                        (rgb[keep] / (257 if rgb.max() > 255 else 1)).astype("u1"),
                    )
                )
        if not batches:
            raise ValueError("no classified returns inside corridor")
        xyz, cls, rgb = (np.concatenate(a) for a in zip(*batches))
        del batches
        # Class is part of the key. A roof return never dilutes a ground sample.
        voxel = np.floor(xyz / self.voxel).astype(np.int32)
        order = np.lexsort((cls, *voxel.T[::-1]))
        cuts = np.r_[
            0, 1 + np.flatnonzero(np.any(np.diff(voxel[order], axis=0), axis=1) | (np.diff(cls[order]) != 0))
        ]
        del voxel
        count = np.diff(np.r_[cuts, len(xyz)])
        points = np.add.reduceat(xyz[order], cuts, axis=0, dtype=float) / count[:, None]
        colors = np.add.reduceat(rgb[order], cuts, axis=0, dtype=float) / count[:, None]
        classes = cls[order[cuts]]
        del order, xyz, cls, rgb
        self.points, self.classes, self.counts = points, classes, count
        self.colors = ortho.sample(points[:, :2]) if ortho.info else colors.astype("u1")
        ground = np.isin(classes, [2, 11])
        if ground.any():
            self.ground = cKDTree(points[ground, :2]), points[ground, 2]
        if (classes == 6).any():
            self.roof = cKDTree(points[classes == 6, :2]), points[classes == 6, 2]
        if ctx.full:
            if not self.ground or not self.roof:
                raise ValueError("missing ground or building returns")
            distance = self.ground[0].query(ctx.xyz[:, :2])[0]
            if distance.max() > ctx.plan.get("max_ground_gap_m", 10):
                raise ValueError("airborne ground coverage gap along route")

    def terrain(self, xy):
        d, idx = self.ctx.tree.query(xy)
        z = self.ctx.xyz[idx, 2].copy()
        support = np.zeros(len(xy), np.uint16)
        if self.ground:
            tree, h = self.ground
            for i in range(0, len(xy), 50000):
                q = xy[i : i + 50000]
                dist, ids = tree.query(q, k=list(range(1, min(8, len(h)) + 1)))
                w = np.where(dist < self.ctx.plan.get("terrain_radius_m", 3), 1 / (dist**2 + 0.03), 0)
                out = z[i : i + len(q)]
                np.divide((h[ids] * w).sum(1), w.sum(1), where=w.sum(1) > 0, out=out)
                support[i : i + len(q)] = (w > 0).sum(1)
                d[i : i + len(q)] = dist[:, 0]
        return z, support, d

    def save(self, root, mesh):
        if self.source == "mesh-sampled":
            points = mesh.xyz
            normal = normals(points, mesh.faces)
            classes = np.zeros(len(points), np.uint8)
            rgb = np.full(points.shape, 145, np.uint8)
            counts = np.zeros(len(points), np.int32)
            spacing = self.ctx.step
        else:
            points, classes, counts, rgb = self.points, self.classes, self.counts, self.colors
            spacing = self.voxel
            normal = np.empty_like(points)
            for c in np.unique(classes):
                mask = classes == c
                normal[mask] = _pca(points[mask], spacing)
        radius = np.full(len(points), spacing * 0.74, "<f4")
        bounds = np.array([points.min(0) - spacing, points.max(0) + spacing])
        # Spatial blocks keep ordered-disc BVH leaves local on long routes.
        cells = np.floor(points / 4).astype(np.int32)
        order = np.lexsort((*points.T, *cells.T))
        np.savez_compressed(
            root / "visible_surface.npz",
            points=points[order].astype("<f4"),
            normals=normal[order].astype("<f4"),
            radius_m=radius,
            rgb=rgb[order],
            survey_class=classes[order],
            input_support_count=counts[order].astype("<i4"),
            spatial_order="roadworld.ordered-discs.v1",
            coverage_complete=False,
            lidar_valid_bounds=bounds,
        )
        return dict(
            surface="visible_surface.npz",
            surfels=len(points),
            geometric_source=self.source,
            voxel_spacing_m=spacing,
            crop_bounds_xyz_m=bounds.tolist(),
            classes={str(k): int(v) for k, v in zip(*np.unique(classes, return_counts=True))},
            unsupported_directions="unknown",
        )


def _shapes(ctx):
    for name, default in [("planimetrics_geojson", None), ("curbs_geojson", "curb")]:
        for kind, coords, p in ctx.features(ctx.inputs.get(name, [])):
            key = str(p.get("kind", p.get("class", p.get("type", default)))).lower().rstrip("s")
            key = {"asphalt": "roadbed", "road": "roadbed", "kerb": "curb"}.get(key, key)
            if key not in SURFACES or kind not in ("Polygon", "LineString"):
                raise ValueError(f"unknown contact geometry {kind}/{key}")
            rings = [ctx.local(a)[:, :2] for a in (coords if kind == "Polygon" else [coords])]
            yield key, rings, None if kind == "Polygon" else float(p.get("width_m", 0.3))


def contact(ctx, survey, root):
    shapes = list(_shapes(ctx))
    if not any(k == "roadbed" for k, _, _ in shapes):
        if ctx.full:
            raise ValueError("full build requires surveyed roadbeds")
        shapes.append(("roadbed", [ctx.xyz[:, :2]], ctx.road_width))
    step = ctx.step
    xy = np.vstack([r for _, rings, _ in shapes for r in rings])
    margin = max([width or 0 for _, _, width in shapes] + [2]) * 0.5 + 2 * step
    lo = np.floor((xy.min(0) - margin) / step) * step
    size = np.ceil((xy.max(0) + margin - lo) / step).astype(int)
    nx, ny = map(int, size)
    if (nx + 1) * (ny + 1) > 100_000_000:
        raise ValueError("RoadSurface grid limit exceeded, crop planimetrics or increase spacing_m")
    grid = Image.new("L", (nx, ny))
    paint = ImageDraw.Draw(grid)
    for index, key in enumerate(SURFACES, 1):
        for name, rings, width in shapes:
            if name != key:
                continue
            pixels = [(r - lo) / step - 0.5 for r in rings]
            if width is not None:
                paint.line(
                    list(map(tuple, pixels[0])), fill=index, width=max(1, round(width / step)), joint="curve"
                )
            else:
                start = np.floor(pixels[0].min(0)).astype(int)
                mask = Image.new("1", tuple(np.ceil(pixels[0].max(0)).astype(int) - start + 1))
                for j, ring in enumerate(pixels):
                    ImageDraw.Draw(mask).polygon(list(map(tuple, ring - start)), fill=int(j == 0))
                grid.paste(index, tuple(start), mask)
    flat = np.asarray(grid).T.ravel()
    cells = np.flatnonzero(flat).astype("<i4")
    if not 0 < len(cells) <= 4000000:
        raise ValueError("RoadSurface requires 1..4000000 supported cells, check spacing and crop")
    codes = flat[cells] - 1
    if ctx.full and len(np.unique(codes)) != len(SURFACES):
        raise ValueError("missing required planimetric classes in corridor")
    if ctx.full:
        route = ctx.at(np.linspace(0, ctx.length, int(np.ceil(ctx.length / step * 2)) + 1))
        ix, iy = np.floor((route[:, :2] - lo) / step).astype(int).T
        if ((ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny)).any() or not np.isin(
            flat[ix * ny + iy], [1, list(SURFACES).index("crosswalk") + 1]
        ).all():
            raise ValueError("alignment leaves drivable roadbeds and crosswalks")
    x, y = lo[0] + step * np.arange(nx + 1), lo[1] + step * np.arange(ny + 1)
    base = cells + cells // ny
    ids, inv = np.unique(base[:, None] + np.array([0, ny + 1, ny + 2, 1], np.int32), return_inverse=True)
    corners = inv.reshape(-1, 4).astype("<i4")
    xy = np.column_stack((x[ids // (ny + 1)], y[ids % (ny + 1)]))
    z, support, nearest = survey.terrain(xy)
    rise = np.array([s[2] for s in SURFACES.values()])[codes]
    lift = np.zeros_like(z)
    np.maximum.at(lift, corners, rise[:, None])
    lift[corners[codes == list(SURFACES).index("crosswalk")]] = 0
    z = (z + lift).astype("<f4")
    faces = corners[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    vertices = np.column_stack((xy, z)).astype("<f4")
    materials = codes.repeat(2)
    np.savez_compressed(
        root / "coverage.npz",
        grid_encoding="roadworld.sparse-grid.v1",
        x_m=x,
        y_m=y,
        valid_cells_flat=cells,
        vertex_z_m=z,
        cell_material_ids=codes,
        vertex_support_count=support,
        nearest_point_m=nearest.astype("<f4"),
    )
    np.savez_compressed(root / "contact_mesh.npz", vertices=vertices, triangles=faces, material_ids=materials)
    meta = dict(
        mesh="contact_mesh.npz",
        coverage="coverage.npz",
        spacing_m=step,
        bounds_xy_m=[[float(x[0]), float(y[0])], [float(x[-1]), float(y[-1])]],
        vertices=len(z),
        triangles=len(faces),
        observed_area_fraction=len(cells) / (nx * ny),
        supported_area_m2=len(cells) * step**2,
        unsupported_cells=nx * ny - len(cells),
        material_ids={str(i): name for i, name in enumerate(SURFACES)},
        cells_by_class={k: int(n) for k, n in zip(SURFACES, np.bincount(codes, minlength=len(SURFACES)))},
        terrain_interpolated_vertices=int(np.count_nonzero(support)),
    )
    return Mesh(vertices, faces, "Ground"), materials, meta
