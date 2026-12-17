"""Coordinate conventions and provenance for prepared, co-registered city sources."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree

from roadworld.scene import file_sha256


def validate_plan(plan):
    if not isinstance(plan, dict) or plan.get("schema") != "roadworld.city-plan.v1":
        raise ValueError("expected roadworld.city-plan.v1")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", plan.get("id", "")):
        raise ValueError("invalid city id")
    if plan.get("traffic_convention") not in ("LHT", "RHT") or plan.get("handedness") != "right":
        raise ValueError("expected RHT/LHT and right-handed coordinates")
    if (
        not isinstance(plan.get("chapters"), list)
        or not plan["chapters"]
        or not all(
            isinstance(x, str) and x.strip()
            for x in [plan.get(k) for k in ("title", "license", "credit", "crs")] + plan["chapters"]
        )
    ):
        raise ValueError("missing title, license, credit, crs or chapters")
    origin = np.asarray(plan.get("origin_xy_m"), float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("invalid metric origin")
    sources = plan.get("inputs")
    if not isinstance(sources, dict) or not sources.get("centerline_json"):
        raise ValueError("missing inputs.centerline_json")
    if not isinstance(sources.get("obj_tiles", []), list):
        raise ValueError("obj_tiles must be a list")
    for key in ("spacing_m", "voxel_m", "chunk_m", "lidar_radius_m", "terrain_radius_m", "max_ground_gap_m"):
        if key in plan and (not np.isfinite(plan[key]) or plan[key] <= 0):
            raise ValueError(f"expected positive {key}")
    for name, spec in plan.get("asset_catalog", {}).items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or len(spec.get("lods", [])) != 3:
            raise ValueError("each template family needs three LODs")
    for rule in plan.get("placements", []):
        if rule["asset"] not in plan.get("asset_catalog", {}) or not (
            rule.get("points_geojson") or rule.get("spacing_m", 0) > 0
        ):
            raise ValueError("unbound placement or invalid spacing")
    if plan.get("profile") not in (None, "fixture", "full"):
        raise ValueError("unknown build profile")
    if plan.get("profile") == "full":
        for key in ("lidar_npz_or_las", "ortho", "planimetrics_geojson"):
            if not sources.get(key):
                raise ValueError(f"full profile requires {key}")
        if not any(sources.get(k) for k in ("obj_tiles", "citygml", "footprints_geojson")):
            raise ValueError("missing full corridor building sources")
        bbox = np.asarray(plan.get("corridor", {}).get("bbox"), float)
        if bbox.shape != (4,) or not np.all(bbox[:2] < bbox[2:]):
            raise ValueError("invalid corridor bbox")
    return plan


class Context:
    def __init__(self, plan, base):
        self.plan = validate_plan(plan)
        self.full = plan.get("profile") == "full"
        self.base = Path(base).resolve()
        self.inputs = plan["inputs"]
        self.files = {}
        self.origin = np.array([*plan["origin_xy_m"], plan.get("origin_z_m", 0.0)], float)
        self.step = float(plan.get("spacing_m", 0.3125))
        self.width = float(plan.get("chunk_m", 160))
        if not (0.05 <= self.step <= 5 and 10 <= self.width <= 1000):
            raise ValueError("invalid grid/chunk spacing")
        self.route()
        if "sources_meta" in self.inputs:
            receipts = self.json(self.inputs["sources_meta"])
            if self.full and (
                receipts.get("city") != plan["id"]
                or receipts.get("mode") != "full"
                or receipts.get("dry_run")
                or receipts.get("errors")
            ):
                raise ValueError("missing successful, matching full fetch inventory")
            for row in receipts["sources"]:
                if row.get("sha256"):
                    key = "raw/" + row["file"]
                    self.file(key)
                    if self.files[key]["sha256"] != row["sha256"]:
                        raise ValueError(f"source receipt mismatch: {key}")
            if self.full and not all(k in self.files for k in self.inputs.get("obj_tiles", [])):
                raise ValueError("incomplete OBJ source receipts")

    def file(self, name):
        path = (self.base / name).resolve(strict=True)
        key = str(path.relative_to(self.base)) if path.is_relative_to(self.base) else str(path)
        if key not in self.files:
            self.files[key] = dict(sha256=file_sha256(path), bytes=path.stat().st_size)
        return path

    def paths(self, names):
        for pattern in names if isinstance(names, list) else [names]:
            if "*" in pattern:
                matches = sorted(self.base.glob(pattern))
                if not matches:
                    raise ValueError(f"empty source pattern: {pattern}")
                for match in matches:
                    yield self.file(match)
            else:
                yield self.file(pattern)

    def json(self, name):
        return json.loads(self.file(name).read_bytes())

    def local(self, values, frame="auto"):
        a = np.asarray(values, np.float64)
        if a.ndim != 2 or a.shape[1] not in (2, 3) or not np.isfinite(a).all() or not len(a):
            raise ValueError("expected finite Nx2 or Nx3 coordinates")
        if frame == "auto":
            frame = self.inputs.get("frame", "auto")
        if frame == "auto":
            frame = (
                "projected"
                if np.linalg.norm(a[0, :2] - self.origin[:2]) < np.linalg.norm(a[0, :2])
                else "local"
            )
        if frame == "projected":
            a = a - self.origin[: a.shape[1]]
        elif frame == "us-ft":
            a = a * (1200 / 3937) - self.origin[: a.shape[1]]
        elif frame != "local":
            raise ValueError(f"unsupported frame {frame}")
        if np.abs(a[:, :2]).max() > 50000:
            raise ValueError("outside local district, check CRS, units and origin")
        return a

    def features(self, names):
        for path in self.paths(names):
            data = self.json(path)
            for f in data.get("features", [data]):
                g, p = f["geometry"], f.get("properties") or {}
                kind, coords = g["type"], g["coordinates"]
                for part in coords if kind.startswith("Multi") else [coords]:
                    yield kind.removeprefix("Multi"), part, p

    def route(self):
        data = self.json(self.inputs["centerline_json"])
        if isinstance(data, list):
            data = dict(points=data)
        points = next(
            (
                data[k]
                for k in (
                    "route_xyz_m",
                    "points",
                    "xyz",
                    "polyline",
                    "centerline",
                    "xyz_m",
                    "coordinates",
                    "points_xyz_m",
                )
                if k in data
            ),
            None,
        )
        if points is None and data.get("type") == "Feature":
            points = data["geometry"]["coordinates"]
            data = data["properties"]
        self.road_width = float(
            data.get(
                "width_m",
                data.get("road_width_m", self.inputs.get("road_width_m", self.plan.get("road_width_m", 12))),
            )
        )
        a = self.local(points, data.get("frame", data.get("coordinates_frame", "auto")))
        delta = np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1)
        if len(a) < 2 or a.shape[1] != 3 or min(delta) <= 0 or not 1 <= self.road_width <= 150:
            raise ValueError("expected non-degenerate XYZ alignment and width_m")
        stations = np.r_[0.0, delta.cumsum()]
        self.length = float(stations[-1])
        if self.full and not 5000 <= self.length <= 7000:
            raise ValueError(f"full corridor requires 5000..7000 m, got {self.length:.2f}")
        self.s = np.linspace(0, self.length, int(np.ceil(self.length)) + 1)
        self.xyz = np.column_stack([np.interp(self.s, stations, c) for c in a.T])
        self.tree = cKDTree(self.xyz[:, :2])
        self.yaw = np.unwrap(np.arctan2(*np.gradient(self.xyz[:, :2], axis=0).T[::-1]))

    def at(self, s):
        return np.column_stack([np.interp(s, self.s, c) for c in self.xyz.T])
