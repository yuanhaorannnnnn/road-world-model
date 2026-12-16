"""Build a local v1 road package from metric static returns and a ground-level route.

Inputs are either an unpickled NPZ (points Nx3, route Mx3, optional uint8 rgb Nx3
and check_points Kx3), or body-local PLY frames with calibrated world poses.
The route provides a rough ground height prior, not a lane or a road boundary.
"""

import argparse
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.camera import _rigid_transform
from roadworld.scene import RoadSurface, file_sha256
from tools.build_scene import visible_surface, write_contact_grid, write_json


def xyz(value, name):
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all() or len(arr) < 2:
        raise ValueError(f"{name} must be finite Nx3, at least two rows")
    return arr


def read_sequence(source, count, stride, *, fit_frames=None, recorded_transform=None):
    """StreetCrafter-style static colored scans. Never read recorded actor tracks."""
    from plyfile import PlyData

    if count < 6 or stride < 1:
        raise ValueError("at least six scans and a positive stride are required")
    route, frames, colors, checks = [], [], [], []
    transform = None
    names = {}
    for k in range(count):
        stem = f"{k * stride:06d}"
        pose_file = source / "ego_pose" / (stem + ".txt")
        scan = source / "lidar" / "background" / (stem + ".ply")
        pose = _rigid_transform(np.loadtxt(pose_file), stem)
        if transform is None:
            # Retain gravity. Remove just initial yaw and the large global offset.
            alpha = math.atan2(pose[1, 0], pose[0, 0])
            c, s = math.cos(alpha), math.sin(alpha)
            transform = np.eye(4)
            transform[:3, :3] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
            transform[:3, 3] = -transform[:3, :3] @ pose[:3, 3]
            if recorded_transform is not None:
                recorded = _rigid_transform(recorded_transform, "world_from_source")
                # Reuse the established coordinate frame when indexing an existing
                # fit. Allow only round-off when checking the recomputed origin.
                scale = np.ones((4, 4))
                scale[:3, 3] = max(1, np.max(abs(pose[:3, 3])))
                if np.any(abs(recorded - transform) > 16 * np.finfo(float).eps * scale):
                    raise ValueError("recorded transform disagrees with the first pose")
                transform = recorded
        if recorded_transform is None:
            local = transform @ pose
        else:
            # Fixed accumulation order for the reproducible raw point index.
            # BLAS kernels can differ in the last bits for large world origins.
            local = np.einsum("ij,jk->ik", transform, pose, optimize=False)
        route.append(local[:3, 3])
        for file in (pose_file, scan):
            names[str(file.relative_to(source))] = file_sha256(file)
        vertex = PlyData.read(scan)["vertex"].data
        if "mask" in vertex.dtype.names:
            vertex = vertex[vertex["mask"] != 0]
        point = np.column_stack([vertex[axis] for axis in "xyz"])
        rotated = (
            point @ local[:3, :3].T
            if recorded_transform is None
            else np.einsum("ij,kj->ik", point, local[:3, :3], optimize=False)
        )
        point = (rotated + local[:3, 3]).astype(np.float32)
        if k % 5 == 4:
            checks.append(point)
        else:
            if fit_frames is not None:
                fit_frames.append({"capture": k * stride, "count": len(point)})
            frames.append(point)
            colors.append(np.column_stack([vertex[key] for key in ("red", "green", "blue")]))
    desc = dict(
        dataset="Body-frame PLY sequence",
        source_id=source.name,
        frames=count,
        stride=stride,
        check_indices=list(range(4 * stride, count * stride, stride * 5)),
        world_from_source=transform.tolist(),
        inputs_sha256=names,
    )
    return np.vstack(frames), np.array(route), np.vstack(colors), np.vstack(checks), desc


def route_samples(route):
    length = np.r_[0.0, np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1).cumsum()]
    if length[-1] < 12:
        raise ValueError("route must span at least 12 m of travel")
    if length[-1] > 5000:
        raise ValueError("split long captures into local road packages of at most 5 km")
    s = np.linspace(0, length[-1], math.ceil(length[-1] / 0.2) + 1)
    return np.column_stack([np.interp(s, length, col) for col in route.T]), s


def fit(points, route, radius, output):
    # Local single-valued pavement only. A surface beyond the neighbourhood of
    # a real ground return is left unsupported, including holes in the data.
    route_tree = cKDTree(route[:, :2])
    distance, index = route_tree.query(points[:, :2])
    ground = points[(distance <= radius) & (np.abs(points[:, 2] - route[index, 2]) < 0.55)]
    if len(ground) < 12:
        raise ValueError("no ground observations near the supplied route")
    step = 0.35
    low = np.floor((route[:, :2].min(0) - radius) / step)
    high = np.ceil((route[:, :2].max(0) + radius) / step)
    if np.prod(high - low + 1) > 2_000_000:
        raise ValueError("contact grid too large, split the route into smaller segments")
    x, y = (np.arange(a, b + 1) * step for a, b in zip(low, high))
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    mask = route_tree.query(xy)[0] <= radius
    dist, near = cKDTree(ground[:, :2]).query(xy[mask], k=12, distance_upper_bound=0.5)
    heights = np.r_[ground[:, 2], np.nan][near]
    counts = np.zeros(mask.shape, dtype=np.int32)
    counts[mask] = np.isfinite(dist).sum(1)
    supported = counts[mask] >= 3
    z = np.full(mask.shape, np.nan, np.float32)
    z[counts >= 3] = np.nanmedian(heights[supported], axis=1)
    result = write_contact_grid(x, y, z, counts, output)
    result.update(
        mesh="contact_mesh.npz",
        coverage="coverage.npz",
        material_ids={"0": "measured surface"},
        fit=dict(spacing_m=step, neighbours=12, min_support=3, max_radius_m=0.5, route_radius_m=radius),
    )
    return result


def check_surface(heldout, route, radius, surface):
    if heldout is None:
        return {"reference": "none"}
    distance, index = cKDTree(route[:, :2]).query(heldout[:, :2])
    candidates = heldout[(distance <= radius) & (np.abs(heldout[:, 2] - route[index, 2]) < 0.55)]
    z = surface.heights(candidates[:, :2])[0]
    valid = np.isfinite(z)
    residual = z[valid] - candidates[valid, 2]
    return {
        "reference": "held-out returns near route, not a survey",
        "candidate_points": len(z),
        "covered_points": len(residual),
        "median_m": float(np.median(residual)) if len(residual) else None,
        "absolute_p95_m": float(np.percentile(abs(residual), 95)) if len(residual) else None,
    }


def build(
    output,
    ident,
    title,
    points,
    route,
    colors,
    heldout,
    source,
    *,
    radius=7.0,
    spawn_m=10.0,
    follow_route=False,
):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", ident):
        raise ValueError("choose a lowercase road ID (letters, digits, - or _)")
    if not 2 <= radius <= 30:
        raise ValueError("route radius must be 2–30 m")
    if output.exists():
        raise FileExistsError(f"existing road package: {output}")
    points = xyz(points, "points")
    path, s = route_samples(xyz(route, "route"))
    if not 0 <= spawn_m < s[-1]:
        raise ValueError("spawn must lie on the route")
    if colors is not None and (colors.shape != points.shape or colors.dtype != np.uint8):
        raise ValueError("rgb must be uint8 with one triplet per point")
    margin = np.array([max(radius, 20.0), max(radius, 20.0), 20.0])
    bounds = np.array([path.min(0) - margin, path.max(0) + margin])
    keep = ((points >= bounds[0]) & (points < bounds[1])).all(axis=1)
    points = points[keep].astype(np.float32)
    if colors is not None:
        colors = colors[keep]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".building-") as temp:
        work = Path(temp) / "package"
        work.mkdir()
        contact = fit(points, path, radius, work)
        surface = RoadSurface(work / contact["coverage"])
        ref = check_surface(None if heldout is None else xyz(heldout, "check_points"), path, radius, surface)
        i = min(len(s) - 2, int(np.searchsorted(s, spawn_m)))
        x, y, z = path[i]
        dx, dy = path[min(i + 10, len(s) - 1), :2] - [x, y]
        yaw = math.atan2(dy, dx)
        height, _ = surface.heights([x, y])
        if not np.isfinite(height):
            raise ValueError("no measured contact surface at the requested spawn")
        synthetic = isinstance(source, dict) and source.get("synthetic") is True
        lidar = visible_surface(points, work, bounds=bounds, colors=colors, canonical_normals=synthetic)
        if synthetic:
            lidar["normal_decimals"] = 7
        lidar.update(
            surface="visible_surface.npz", unsupported_directions="no return outside observed geometry"
        )
        # Virtual pinhole, never presented as a physical sensor measurement.
        camera = {
            "id": "front",
            "width": 960,
            "height": 600,
            "K": [[820.0, 0.0, 480.0], [0.0, 820.0, 300.0], [0.0, 0.0, 1.0]],
            "ego_from_camera": [
                [0.0, 0.0, 1.0, 1.25],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 1.95],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
        write_json(
            work / "calibration.json",
            {
                "cameras": [camera],
                "world_from_gaussian": np.eye(4).tolist(),
                "frame_timestamp_s": [0.0],
                "route_xyz_m": path.tolist(),
            },
        )
        doc = {
            "schema_version": 1,
            "id": ident,
            "title": title or ident,
            "unit": "m",
            "handedness": "right",
            "source": source,
            **({"default_path": "route"} if follow_route else {}),
            "spawn": {
                "source_frame": 0,
                "x_m": x,
                "y_m": y,
                "yaw_rad": yaw,
                "road_z_m": float(height),
                "recorded_ego_origin_z_m": z,
            },
            "calibration": "calibration.json",
            "contact": contact,
            "lidar": lidar,
            "rgb": {
                "renderer": "points",
                "source_camera_id": "front",
                "colors": colors is not None,
                "validity": "virtual point projection, unmeasured pixels have unknown depth",
            },
            "evidence": ref,
            "route_length_m": float(s[-1]),
            "derived_sha256": {p.name: file_sha256(p) for p in sorted(work.iterdir())},
        }
        if follow_route:
            from roadworld.route import ReferenceRoute

            ReferenceRoute(path, (x, y))
        write_json(work / "manifest.json", doc)
        work.rename(output)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title")
    parser.add_argument("--synthetic", action="store_true", help="label simulated input as synthetic")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--radius", type=float, default=7.0)
    parser.add_argument("--spawn-m", type=float, default=10.0)
    parser.add_argument(
        "--follow-route",
        action="store_true",
        help="use the ordered ground reference for default cut-in trials",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--npz", type=Path)
    group.add_argument(
        "--sequence", type=Path, help="directory with ego_pose/*.txt and lidar/background/*.ply"
    )
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    if args.npz:
        with np.load(args.npz, allow_pickle=False) as a:
            data = (
                a["points"],
                a["route"],
                a.get("rgb"),
                a.get("check_points"),
                dict(dataset="Metric NPZ", source_id=args.npz.stem, sha256=file_sha256(args.npz)),
            )
    else:
        data = read_sequence(args.sequence, args.count, args.stride)
    if args.synthetic:
        data = (*data[:-1], {**data[-1], "synthetic": True})
    result = build(
        args.out or Path("assets/generated/worlds") / args.id,
        args.id,
        args.title,
        *data,
        radius=args.radius,
        spawn_m=args.spawn_m,
        follow_route=args.follow_route,
    )
    print(json.dumps({k: result[k] for k in ("id", "contact", "route_length_m", "evidence")}, indent=2))


if __name__ == "__main__":
    main()
