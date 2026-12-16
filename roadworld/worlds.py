"""Read-only inventory of operator-provisioned road packages, isolated from HTTP input."""

from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from hashlib import sha256
from io import BytesIO
import json
import logging
import re
from pathlib import Path
from threading import Lock
from typing import Callable

import numpy as np

from .engines import (
    _check_road_files,
    _check_world_metadata,
    _camera_calibration,
    REFERENCE_CHASSIS_CLEARANCE_M,
)
from .protocol import RequestError
from .scene import RoadSurface, file_sha256


LOG = logging.getLogger(__name__)


def geometry_ply(path, *, mesh, discs=False):
    """Expose just geometry, without private source paths or model checkpoints."""
    from plyfile import PlyData, PlyElement

    elements = []
    with np.load(path, allow_pickle=False) as data:
        xyz = data["vertices" if mesh else "points"]
        fields = [(key, "<f4") for key in "xyz"]
        colored = not mesh and "rgb" in data
        if colored:
            fields.extend((key, "u1") for key in ("red", "green", "blue"))
        if discs:
            fields.extend(("n" + key, "<f4") for key in "xyz")
            fields.extend([("radius_m", "<f4"), ("input_support_count", "<i4")])
        vertices = np.empty(len(xyz), dtype=fields)
        for i, axis in enumerate("xyz"):
            vertices[axis] = xyz[:, i]
        if colored:
            for i, color in enumerate(("red", "green", "blue")):
                vertices[color] = data["rgb"][:, i]
        if discs:
            if "normals" not in data or "radius_m" not in data:
                raise RequestError("此点云缺少面元的法向或半径。", 422)
            normals = data["normals"]
            radii = data["radius_m"]
            counts = data.get("input_support_count")
            if (
                normals.shape != xyz.shape
                or not np.isfinite(normals).all()
                or np.any(np.linalg.norm(normals, axis=1) < 1e-8)
                or radii.shape not in ((), (len(xyz),))
                or not np.isfinite(radii).all()
                or np.any(radii <= 0)
            ):
                raise RequestError("面元的法向或半径无效。", 422)
            if counts is not None and (
                counts.shape != (len(xyz),)
                or counts.dtype.kind not in "iu"
                or np.any(counts < 0)
                or np.any(counts > np.iinfo(np.int32).max)
            ):
                raise RequestError("面元支撑点数量无效。", 422)
            for i, axis in enumerate("xyz"):
                vertices["n" + axis] = normals[:, i]
            vertices["radius_m"] = radii
            vertices["input_support_count"] = counts if counts is not None else -1
        elements.append(PlyElement.describe(vertices, "vertex"))
        if mesh:
            faces = np.empty(len(data["triangles"]), dtype=[("vertex_indices", "<i4", (3,))])
            faces["vertex_indices"] = data["triangles"]
            elements.append(PlyElement.describe(faces, "face"))
    with BytesIO() as stream:
        PlyData(elements, byte_order="<").write(stream)
        return stream.getvalue()


@dataclass
class World:
    """Publication is explicit: a validated package and an optional trusted engine factory."""

    key: str
    status: dict
    engines: object = None
    load: Callable | None = None
    lock: Lock = field(default_factory=Lock)
    appearance: Path | None = None
    appearance_digest: str | None = None
    photo_info: dict | None = None
    appearance_bound: bool = False
    configured_renderer: str | None = None
    objects: object | None = None
    visual_parent: str | None = None

    def bind_appearance(self, directory):
        """Pin the optional index before serving any cards or activating its renderer."""
        directory = Path(directory).resolve()
        prefix = directory / self.version
        index = prefix / "index.json"
        active = self.status.get("camera", {}).get("appearance_sha256")
        self.appearance_bound = True
        if not index.is_file():
            if active or self.configured_renderer == "projective":
                raise ValueError("missing appearance index at startup")
            return
        if not index.resolve().is_relative_to(directory):
            raise ValueError("appearance index outside the configured directory")
        raw = index.read_bytes()
        pack = json.loads(raw)
        json.dumps(pack, allow_nan=False)
        if (
            pack["schema"] != "roadworld.appearance.v1"
            or pack["world"] != self.key
            or pack["version"] != self.version
            or not pack["views"]
        ):
            raise ValueError("appearance and road package differ")
        digest = sha256(raw).hexdigest()
        if (active or self.status.get("ready")) and digest != active:
            raise ValueError("appearance changed during startup")
        self.appearance = prefix
        self.appearance_digest = digest
        self.photo_info = dict(
            sensors=len({str(v.get("camera_id", "0")) for v in pack["views"]}),
            images=len(pack["views"]),
            cover=pack["sha256"].get("cover.jpg"),
            context=pack.get("visual_context", {}).get("surfels"),
        )

    @property
    def version(self):
        return self.status.get("road", {}).get("manifest_sha256")

    @property
    def package(self):
        road = self.status.get("road", {})
        if not road.get("ready"):
            raise RequestError("road asset is not ready", 503)
        return Path(road["path"])

    @cached_property
    def surface(self):
        return RoadSurface(self.read_asset(self.manifest["contact"]["coverage"]))

    def read_asset(self, name):
        path = (self.package / name).resolve()
        if not path.is_relative_to(self.package):
            raise RequestError("derived asset outside road package", 409)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != self.status["road"]["asset_sha256"].get(name):
            raise RequestError("road asset changed; restart the service", 409)
        return BytesIO(raw)

    @cached_property
    def manifest(self):
        raw = (self.package / "manifest.json").read_bytes()
        if sha256(raw).hexdigest() != self.version:
            raise RequestError("road package changed; restart the service", 409)
        return json.loads(raw)

    @cached_property
    def district(self):
        from .district.package import Catalogue

        return Catalogue(self.package, self.manifest)

    @cached_property
    def thumbnail(self):
        """An inactive world needs no simulator, controller, or GPU to appear in the library."""
        from .point_camera import PointCamera
        from .runtime import chase_camera, pose_matrix

        doc = self.manifest
        if (doc.get("splat_preview") or doc.get("scenery") or doc.get("district")) and "poster.jpg" in doc["derived_sha256"]:
            return self.read_asset("poster.jpg").getvalue()
        if self.appearance and self.photo_info["cover"]:
            path = self.appearance / "cover.jpg"
            if not path.resolve().is_relative_to(self.appearance.resolve()) or not path.is_file():
                raise RequestError("appearance cover unavailable", 409)
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != self.photo_info["cover"]:
                raise RequestError("appearance cover changed", 409)
            return raw
        spawn = doc["spawn"]
        if not {"source_frame", "road_z_m", "recorded_ego_origin_z_m"} <= spawn.keys():
            raise RequestError("no camera for this geometry-only registration", 503)
        offset = spawn["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M - spawn["recorded_ego_origin_z_m"]
        config, _ = _camera_calibration(doc, self.package, None, 1024, offset)
        camera = PointCamera(self.read_asset(doc["lidar"]["surface"]), config)
        half = spawn["yaw_rad"] * 0.5
        pose = pose_matrix(
            [spawn["x_m"], spawn["y_m"], spawn["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M],
            [0.0, 0.0, np.sin(half), np.cos(half)],
        )
        return camera.draw(pose, 0.0, world_from_camera=chase_camera(pose)).jpeg()

    def cover(self):
        with self.lock:
            if self.version and any(self.manifest.get(key) for key in ("splat_preview", "scenery", "district")):
                return self.thumbnail
            if self.photo_info and self.photo_info["cover"]:
                return self.thumbnail
            if self.engines and self.engines.poster:
                return self.engines.poster
            if self.load is not None:
                return self.thumbnail
            raise RequestError("world preview is unavailable", 503)

    def prepare(self):
        with self.lock:
            if self.load is not None:
                loader, self.load = self.load, None
                try:
                    expected = self.version
                    engines, status = loader()
                    if status.get("road", {}).get("manifest_sha256") != expected:
                        raise ValueError("road package changed during activation")
                    if (
                        status.get("ready")
                        and self.appearance_bound
                        and status.get("camera", {}).get("appearance_sha256") != self.appearance_digest
                    ):
                        raise ValueError("appearance changed during activation")
                    self.engines, self.status = engines, status
                except Exception as error:
                    LOG.exception("World activation failed: %s", self.key)
                    self.status = {**self.status, "ready": False, "error": str(error)}
        return self

    def for_dynamics(self, loader):
        """Give a state trial a private engine without activating an unopened world."""
        if loader is None:
            return self
        with self.lock:
            if self.load is None:
                # Reuse an active engine, or preserve a previous activation error.
                return self
            package, version = self.package, self.version
        try:
            engines = loader(package, expected_version=version)
            road = engines.status["road"]
            if road["id"] != self.key or road["manifest_sha256"] != version:
                raise ValueError("dynamics loader returned a different world")
            return World(self.key, engines.status, engines)
        except Exception as error:
            LOG.exception("Dynamics initialization failed: %s", self.key)
            raise RequestError("道路版本、数据或动力学组件不可用。请检查本地服务日志。", 503) from error

    def describe(self):
        with self.lock:
            road = self.status.get("road", {})
            if not road.get("ready"):
                return dict(id=self.key, title=self.key, available=False, error=self.status.get("error"))
            manifest = self.manifest
            source = manifest["source"]
            rgb = manifest["rgb"]
            contact = manifest["contact"]
            return dict(
                id=self.key,
                title=manifest.get("title") or self.key,
                version=self.version,
                available=self.load is not None or bool(self.status.get("ready")),
                loaded=self.engines is not None,
                error=self.status.get("error"),
                renderer=self.status.get("camera", {}).get("provider")
                or self.configured_renderer
                or ("projective" if self.appearance else rgb.get("renderer", "streetcrafter")),
                appearance_sha256=self.appearance_digest
                or self.status.get("camera", {}).get("appearance_sha256"),
                photography=self.photo_info,
                synthetic=isinstance(source, dict) and bool(source.get("synthetic")),
                source=source.get("dataset") if isinstance(source, dict) else str(source),
                source_id=source.get("source_id") if isinstance(source, dict) else None,
                gaussian_binding=manifest.get("gaussian_binding"),
                visual_parent=self.visual_parent,
                **({"district": manifest["district"]} if manifest.get("district") else {}),
                scenery=(
                    {
                        **manifest["scenery"],
                        "design": source["design"],
                        "radius_m": contact["fit"]["route_radius_m"],
                        "follow_route": manifest.get("default_path") == "route",
                    }
                    if manifest.get("scenery")
                    else None
                ),
                # Keep the catalog available even when a GPU is absent.
                # Activation, not discovery, is proof of a live device.
                portable=False,
                visual_runtime="gsplat" if rgb.get("renderer") == "layered" else None,
                camera_backend=self.status.get("camera", {}).get("backend"),
                camera_device=self.status.get("camera", {}).get("gpu"),
                fit_checks=manifest.get("fit_review", {}).get("views", 0),
                mesh_sha256=road.get("asset_sha256", {}).get(contact.get("mesh")),
                spawn=manifest["spawn"],
                bounds=contact.get("bounds_xy_m"),
                area_m2=contact.get("supported_area_m2"),
                route_length_m=manifest.get("route_length_m"),
                triangles=contact.get("triangles"),
                surfels=manifest["lidar"].get("surfels"),
                surfel_sha256=road.get("asset_sha256", {}).get(manifest["lidar"]["surface"]),
                coverage=contact.get("observed_area_fraction"),
                evidence=manifest.get("evidence", {}),
            )

    def geometry(self, mesh, *, discs=False):
        name = self.manifest["contact"]["mesh"] if mesh else self.manifest["lidar"]["surface"]
        return geometry_ply(self.read_asset(name), mesh=mesh, discs=discs)

    def landscape(self):
        if not self.manifest.get("scenery"):
            raise RequestError("当前世界没有合成环境。", 404)
        return self.read_asset("scenery.glb").getvalue()

    def visual_context(self):
        from .appearance import CONTEXT

        if not self.photo_info or not self.photo_info["context"]:
            raise RequestError("no auxiliary point layer", 404)
        path = (self.appearance / CONTEXT).resolve()
        if not path.is_relative_to(self.appearance.resolve()):
            raise RequestError("context outside package", 409)
        index = (self.appearance / "index.json").read_bytes()
        if sha256(index).hexdigest() != self.appearance_digest:
            raise RequestError("appearance pack changed", 409)
        blob = path.read_bytes()
        if sha256(blob).hexdigest() != json.loads(index)["sha256"][CONTEXT]:
            raise RequestError("visual context changed", 409)
        return geometry_ply(BytesIO(blob), mesh=False)

    def proposed(self, mode=None):
        from .maneuver import propose
        from .protocol import choice

        mode = choice(
            mode if mode is not None else self.manifest.get("default_path", "heading"),
            "path",
            ("heading", "route"),
        )
        route = None
        if mode == "route":
            engine = self.prepare().engines
            if engine is None or engine.route is None:
                raise RequestError("此世界没有可用的参考轨迹。")
            route = engine.route
        return propose(self.surface, self.manifest["spawn"], route)

    def preview(self, web):
        """Offer only a matching preview, including when a legacy index exists."""
        road = self.status["road"]
        checkpoint = self.status.get("camera", {}).get("checkpoint_sha256")
        if not checkpoint or not self.version:
            return None
        if self.manifest.get("splat_preview"):
            from urllib.parse import urlencode

            pack = self.manifest["splat_preview"]
            rgb = self.manifest["rgb"]
            if checkpoint != rgb["checkpoint_sha256"] or not np.allclose(
                self.status["camera"]["world_from_gaussian"], np.eye(4)
            ):
                raise RequestError("本地高斯版本或坐标系与道路不匹配。", 409)
            query = urlencode(dict(world=self.key, version=self.version))
            assets = {}
            for label, name in pack["assets"].items():
                if not self.valid_splat(label, name):
                    raise RequestError("高斯预览资产不匹配。", 409)
                assets[label] = f"/api/road/{name}?{query}"
            return dict(
                id=self.key,
                manifest_sha256=self.version,
                assets=assets,
                checkpoint_sha256=checkpoint,
                checkpoint_format=rgb["checkpoint_format"],
                mesh_sha256=road["asset_sha256"][road["contact"]["mesh"]],
                splats=pack["splats"],
                triangles=self.manifest["contact"]["triangles"],
                bounds=pack["bounds"],
                world_from_gaussian=np.eye(4).tolist(),
                curb=None,
            )
        root = web / "preview/data"
        for directory in (root / self.version, root):
            index = directory / "index.json"
            if not index.is_file() or not index.resolve().is_relative_to(root):
                continue
            data = json.loads(index.read_text(encoding="utf-8"))
            if data.get("manifest_sha256") != self.version:
                continue
            mesh_hash = road["asset_sha256"][road["contact"]["mesh"]]
            calibration = json.loads(self.read_asset(self.manifest["calibration"]).read())
            live_transform = self.status["camera"].get("world_from_gaussian")
            if (
                data.get("id") != self.key
                or live_transform is None
                or not np.allclose(live_transform, calibration["world_from_gaussian"], atol=1e-8, rtol=0)
                or data.get("mesh_sha256") != mesh_hash
                or data.get("checkpoint_sha256") != checkpoint
                or data.get("checkpoint_format", "street_gaussians")
                != self.status["camera"].get("checkpoint_format", "street_gaussians")
                or data.get("world_from_gaussian") != calibration.get("world_from_gaussian")
            ):
                raise RequestError("预览权重或接触网格与当前世界不匹配", 409)
            assets = {}
            for label, name in data["assets"].items():
                match = re.fullmatch(r"[a-z0-9]+-([a-f0-9]{16})\.(ply|png|glb|spz)", name)
                path = (directory / name).resolve()
                if (
                    not match
                    or not path.is_relative_to(root)
                    or not path.is_file()
                    or file_sha256(path)[:16] != match[1]
                ):
                    raise RequestError("预览资产已变更，请重新导出", 409)
                assets[label] = "/" + (directory / name).relative_to(web).as_posix()
            return {**data, "assets": assets}
        return None

    def valid_splat(self, label, name):
        return bool(
            re.fullmatch(r"(?:background|centres)\.ply|sky[0-5]\.png", label)
            and name == "splat-" + label
            and name in self.manifest["derived_sha256"]
            and self.manifest.get("splat_preview", {}).get("assets", {}).get(label) == name
        )


def read_package(package, loader):
    """Recheck a single operator package or server-produced local draft."""
    # Use the same absolute root here and in read_asset's containment check.
    package = Path(package).resolve(strict=True)
    path = package / "manifest.json"
    raw = path.read_bytes()
    doc = json.loads(raw)
    if doc["schema_version"] != 1:
        raise ValueError("expected a v1 road package")
    _check_world_metadata(doc)
    key = doc["id"]
    expected = _check_road_files(package, doc)
    road = dict(
        id=key,
        path=str(package),
        manifest_sha256=sha256(raw).hexdigest(),
        contact=doc["contact"],
        asset_sha256=expected,
        ready=True,
    )
    activate = None if loader is None else lambda p=package: loader(p)
    world = World(key, {"ready": False, "road": road}, load=activate)
    if doc.get("district"):
        world.district.verify_presence()
    world.describe()
    return world


def discover(root, primary, loader, *, galleries=()):
    """Read the writable library first, then explicitly configured read-only roots."""
    worlds = {primary.key: primary}
    problems = []
    for folder in (root, *galleries):
        if folder is not None:
            _collect(folder.resolve(strict=True), primary, loader, worlds, problems)
    return worlds, problems


def _collect(root, primary, loader, worlds, problems):
    for path in sorted(root.glob("*/manifest.json")):
        if path.parent.name.startswith("."):
            continue
        try:
            if not path.resolve().is_relative_to(root):
                raise ValueError("package outside library")
            package = path.resolve().parent
            if primary.version and primary.package == package:
                continue
            world = read_package(package, loader)
            if world.key in worlds:
                raise ValueError(f"duplicate world ID {world.key!r}")
            worlds[world.key] = world
        except (KeyError, OSError, ValueError, TypeError, AttributeError, OverflowError) as error:
            problems.append({"directory": path.parent.name, "error": str(error)})


@lru_cache(maxsize=4)
def vehicle_asset(role, front_size=None):
    """A metric mesh for inspection, authored from the same surfaces as the driving camera."""
    from .composite import VehicleInstance, vehicle_triangles
    from .scenarios import FRONT_HALF_EXTENTS
    from .runtime import EGO_VISUAL_HALF_EXTENTS
    from plyfile import PlyData, PlyElement

    pose = np.eye(4)
    if role == "ego":
        pose[2, 3] = 0.24
        vehicle = VehicleInstance(
            pose,
            EGO_VISUAL_HALF_EXTENTS,
            2,
            (180, 194, 212),
            wheelbase=2.86,
            track_width=1.59,
            wheel_radius=0.343,
            wheel_half_width=0.158,
            axle_midpoint_x=-0.16,
            wheel_center_z=-0.48,
        )
    else:
        vehicle = VehicleInstance(pose, front_size or FRONT_HALF_EXTENTS, 1, (70, 107, 127))
    triangles, colors = vehicle_triangles(vehicle)
    xyz = triangles.reshape(-1, 3)
    rgb = np.repeat(colors, 3, axis=0)
    vertices = np.empty(
        len(xyz), dtype=[(k, "<f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    )
    for i, axis in enumerate("xyz"):
        vertices[axis] = xyz[:, i]
    for i, key in enumerate(("red", "green", "blue")):
        vertices[key] = rgb[:, i]
    # Unindexed triangle list. Each face retains its own material.
    with BytesIO() as stream:
        PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(stream)
        return stream.getvalue()
