"""Load one versioned road package into the native and observation adapters."""

from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from hashlib import sha256
import json
import logging
from pathlib import Path
from threading import Lock

import numpy as np

from .components import resolve_component
from .protocol import NEUTRAL, PROTOCOL_VERSION
from .runtime import Engines, ScanPacket, Scanner, Session
from .scenarios import FRONT_HALF_EXTENTS, FRONT_VEHICLE_ID
from .scene import RoadSurface, file_sha256
from .static_contact import attach, contact_files
from .route import reference_route


LOG = logging.getLogger(__name__)
REFERENCE_CHASSIS_CLEARANCE_M = 0.59


def _check_world_metadata(manifest):
    """Fields used by the catalog, camera and export must be safe before activation."""
    json.dumps(manifest, allow_nan=False)
    key = manifest["id"]
    if (
        not isinstance(key, str)
        or not key.strip()
        or not key.isprintable()
        or "/" in key
        or "\\" in key
        or key in (".", "..")
    ):
        raise ValueError("expected a nonempty world ID without control characters or path separators")
    if not isinstance(manifest.get("title", key), str):
        raise ValueError("expected a text title")
    binding = manifest.get("gaussian_binding")
    if binding is not None and (
        not isinstance(binding, dict)
        or not all(isinstance(binding.get(k), str) for k in ("basis", "parent", "binding_sha256"))
        or type(binding.get("background_count")) is not int
        or binding["background_count"] < 1
    ):
        raise ValueError("expected the origin and count of the registered Gaussian background")
    if (
        manifest.get("unit", "m") != "m"
        or manifest.get("handedness", "right") != "right"
        or manifest.get("default_path", "heading") not in ("heading", "route")
    ):
        raise ValueError("expected metric right-handed coordinates and heading or route reference")
    if "district" in manifest or manifest.get("rgb", {}).get("renderer") == "district":
        from .district.package import validate as validate_district

        validate_district(manifest)
    if "scenery" in manifest or manifest.get("rgb", {}).get("renderer") == "scenery":
        from .scenery.package import validate

        validate(manifest)
    spawn = manifest["spawn"]
    # Geometry-only registrations can lack a capture camera. Check its
    # fields when present and require them when that renderer is activated.
    camera_fields = ("road_z_m", "recorded_ego_origin_z_m")
    for name in ("x_m", "y_m", "yaw_rad", *(k for k in camera_fields if k in spawn)):
        if type(spawn[name]) not in (int, float) or not np.isfinite(float(spawn[name])):
            raise ValueError(f"invalid spawn {name}")
    if "source_frame" in spawn and (type(spawn["source_frame"]) is not int or spawn["source_frame"] < 0):
        raise ValueError("expected a non-negative spawn frame")


def _check_road_files(package, manifest):
    # Resolve both sides of the containment check, including a CLI-relative
    # output path or a relative temporary directory on Python 3.10.
    package = Path(package).resolve(strict=True)
    expected = manifest["derived_sha256"]
    required = {
        manifest["calibration"],
        manifest["contact"]["mesh"],
        manifest["contact"]["coverage"],
        manifest["lidar"]["surface"],
    }
    required.update(contact_files(manifest))
    if not required.issubset(expected):
        raise ValueError(
            f"derived_sha256 lacks required assets: {', '.join(sorted(required - expected.keys()))}"
        )
    actual = {}
    for name, digest in expected.items():
        path = (package / name).resolve()
        if not path.is_relative_to(package):
            raise ValueError(f"derived asset path is outside the road package: {name}")
        actual[name] = file_sha256(path)
        if actual[name] != digest:
            raise ValueError(f"derived asset SHA-256 mismatch: {name}")
    return actual


def _camera_calibration(manifest, package, config_file, width, body_offset_z):
    rig = json.loads((package / manifest["calibration"]).read_text(encoding="utf-8"))
    capture_time = rig["frame_timestamp_s"][manifest["spawn"]["source_frame"]]
    if config_file is not None:
        custom = json.loads(config_file.read_text(encoding="utf-8"))
        return custom, capture_time
    camera_id = manifest["rgb"]["source_camera_id"]
    camera = next(camera for camera in rig["cameras"] if camera["id"] == camera_id)
    from .camera import pinhole_calibration

    return pinhole_calibration(
        rig, camera, camera["width"] if width is None else width, body_offset_z=body_offset_z
    ), capture_time


def _prepare_physics(package, manifest, factory=None, options=None):
    if factory is None:
        from .physx_adapter import PhysXSimulator as factory

    with np.load(package / manifest["contact"]["mesh"], allow_pickle=False) as mesh:
        vertices, triangles = mesh["vertices"], mesh["triangles"]
    if "static" in manifest["contact"]:
        vertices, triangles, fixed = attach(package, manifest["contact"]["static"], vertices, triangles)
        options = {**(options or {}), "fixtures": fixed, "compound": False}
    surface = RoadSurface(package / manifest["contact"]["coverage"])
    entry = manifest["spawn"]
    x, y, yaw = entry["x_m"], entry["y_m"], entry["yaw_rad"]

    height_at = surface.height_at

    road_z = height_at(x, y)
    if road_z is None:
        raise ValueError("configured ego spawn is outside the reconstructed contact surface")
    distance = 9.0
    front_x, front_y = x + distance * np.cos(yaw), y + distance * np.sin(yaw)
    front_height = height_at(front_x, front_y)
    spawn = (x, y, road_z + REFERENCE_CHASSIS_CLEARANCE_M)
    front_spawn = (
        None
        if front_height is None
        else (float(front_x), float(front_y), front_height + FRONT_HALF_EXTENTS[2])
    )

    def physics_factory(actors, *, ego_pose=None):
        initial, heading = (spawn, yaw) if ego_pose is None else ego_pose
        return factory(vertices, triangles, initial, heading, actors=actors, **(options or {}))

    return physics_factory, height_at, spawn, front_spawn, yaw


def _prepare_camera(
    package, manifest, checkpoint, config_file, width, provider="streetcrafter", factory=None, options=None
):
    if width is not None and not 96 <= width <= 3840:
        raise ValueError("camera width must be in [96, 3840]")
    spawn = manifest["spawn"]
    body_offset_z = spawn["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M - spawn["recorded_ego_origin_z_m"]

    from .camera import mounted_pose, open_streetcrafter
    from .composite import driving_vehicles
    from .gpu.camera import Camera
    from .gpu.driver import require_visible

    require_visible()
    config, capture_time = _camera_calibration(manifest, package, config_file, width, body_offset_z)
    if (type(config["width"]) is not int or type(config["height"]) is not int
            or min(config["width"],config["height"]) < 1
            or max(config["width"],config["height"]) > 4096):
        raise ValueError("unsupported task camera resolution")
    source, asset_status = (factory or open_streetcrafter)(
        package, manifest, config, checkpoint=checkpoint, **(options or {})
    )
    camera = Camera(provider, source, config, asset_status)
    asset_status = camera.status
    camera_lock = Lock()
    device_id = "front-pinhole-virtual"

    def render(
        sample_time_s,
        ego_pose,
        actor_pose,
        camera_override,
        wheel_poses,
        *,
        front_size=FRONT_HALF_EXTENTS,
        participants=None,
        appearances=None,
        readout=None,
    ):
        instances = driving_vehicles(
            ego_pose,
            actor_pose if participants is None else None,
            front_size,
            include_ego=camera_override is not None,
            wheel_poses=wheel_poses,
        )
        if participants is not None:
            from .composite import VehicleInstance
            from .traffic import paint

            instances = [
                VehicleInstance(
                    p,
                    tuple(v * 0.5 for v in actor["size_m"]),
                    actor["id"],
                    color=paint(actor),
                    model=actor.get("model", "saloon"),
                )
                for actor, p in participants
            ] + instances
        with camera_lock:
            if readout is not None:
                original = mounted_pose(ego_pose, camera.ego_from_camera) if camera_override is None else camera_override
                camera_override = readout.pose(original)
            image = camera.expose(ego_pose, sample_time_s, camera_override, instances, readout, appearances)
        bounds = {
            key: [left/camera.width, top/camera.height, right/camera.width, bottom/camera.height]
            for key,(left,top,right,bottom) in image.boxes.items()
        }
        return image.jpeg, {
            "device_id": device_id,
            "world_from_camera": image.pose.tolist(),
            "world_from_ego": ego_pose.tolist(),
            "world_from_front_actor": actor_pose.tolist() if actor_pose is not None else None,
            **(
                {"world_from_actors": {a["id"]: p.tolist() for a, p in participants}}
                if participants is not None
                else {}
            ),
            "K": camera.K.tolist(),
            "width": camera.width,
            "height": camera.height,
            "capture_relative_time_s": sample_time_s,
            "actor_visible_pixels": image.counts,
            **({"appearance": image.weights} if image.weights else {}),
            "actor_visible_bounds": bounds,
            "coverage": {
                **image.coverage,
                "pose_support": asset_status.get("coverage")
                or (
                    "chase_outside_capture_trajectory"
                    if camera_override is not None
                    else "capture_neighborhood_unrated"
                ),
            },
        }

    def inspect(pose=None, *, diagnostics=True, extended=False):
        # The inspector and live driver use the same calibration and lock.
        # Do not spawn a session, add synthetic vehicles or advance time.
        from .runtime import pose_matrix

        half = spawn["yaw_rad"] * 0.5
        initial = pose_matrix(
            [spawn["x_m"], spawn["y_m"], spawn["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M],
            [0.0, 0.0, np.sin(half), np.cos(half)],
        )
        with camera_lock:
            if pose is None:
                return initial @ np.asarray(config["ego_from_camera"])
            frame = camera.draw(initial, capture_time, world_from_camera=pose)
            if extended:
                from .extended_color import extended_frame

                frame = extended_frame(source, frame)
            sensitivity = None
            if diagnostics and provider == "projective" and getattr(source, "context", None) is not None:
                from .depth_checks import context_sensitivity

                sensitivity = context_sensitivity(source.context, frame)
            return frame, np.asarray(camera.K).copy(), sensitivity

    status = {
        "backend": provider,
        "coverage": manifest["rgb"]["validity"],
        **asset_status,
        "ready": True,
        "provider": provider,
        "recorded_actors": "disabled",
        "device_id": device_id,
        "width": camera.width,
        "height": camera.height,
        "exposure_model": "midpoint_global",
    }
    prepare = camera.prepare if provider == "district" else None
    return render, capture_time, status, inspect, prepare


def _prepare_lidar(package, manifest, azimuth_steps, lidar_mode="geometric"):
    if not 8 <= azimuth_steps <= 720:
        raise ValueError("LiDAR azimuth steps must be in [8, 720]")

    from functools import lru_cache, partial
    from .composite import VehicleInstance, _surfaces
    from .lidar import LidarActor, LidarConfig, LidarRenderer, VisibleGeometry, return_models

    scene = VisibleGeometry.from_npz(package / manifest["lidar"]["surface"])
    config = LidarConfig.preview(azimuth_steps=azimuth_steps, return_mode=lidar_mode)
    has_intensity = bool(np.isfinite(scene._surface.intensity).any())

    @lru_cache(maxsize=48)
    def vehicle(key, size, model):
        triangles, _, kinds = _surfaces(
            VehicleInstance(np.eye(4), tuple(v * 0.5 for v in size), key, model=model)
        )
        indices = np.arange(triangles.size // 3).reshape(-1, 3)
        return LidarActor(str(key), triangles.reshape(-1, 3), indices, lambda _: np.eye(4),
                          material_kinds=kinds)

    actor_template = vehicle(FRONT_VEHICLE_ID, tuple(2 * v for v in FRONT_HALF_EXTENTS), "saloon")

    def render(renderer, start, end, body_pose_at, actor_pose_at, *, participants=None):
        actors = ()
        if participants is not None:
            actors = []
            for spec, fn in participants:
                actor = copy(vehicle(spec["id"], tuple(spec["size_m"]), spec.get("model", "saloon")))
                actor.pose_at = fn
                actors.append(actor)
        elif actor_pose_at is not None:
            actor = copy(actor_template)
            actor.pose_at = actor_pose_at
            actors = (actor,)
        return ScanPacket(renderer.render(start, end, body_pose_at, actors=actors), config.max_range_m)

    def for_mode(mode):
        # Share immutable geometry; each scan retains its acquisition-time config.
        renderer = LidarRenderer(scene, replace(config, return_mode=mode))
        return Scanner(partial(render, renderer), for_mode), dict(
            mode=mode, **return_models(mode, has_intensity))

    scanner, metadata = for_mode(lidar_mode)
    return scanner, {
        **metadata,
        "ready": True,
        "backend": "recorded surfels + metric actor meshes",
        "device_id": config.device_id,
        "device_profile": config.device_profile,
        "beams": len(config.beam_phase),
        "hardware_calibrated": False,
        "coverage": manifest["lidar"]["unsupported_directions"],
    }


@contextmanager
def _initialization(part, status, errors):
    try:
        yield
    except Exception as error:
        LOG.exception("Initialization failed for %s", part)
        status[part]["error"] = str(error)
        errors.append(f"{part}: {error}")


def _new_status():
    status = {
        part: {"ready": False, "state": "unavailable"}
        for part in ("road", "physics", "camera", "lidar", "control_source")
    }
    status.update(ready=False, error=None, protocol_version=PROTOCOL_VERSION)
    return status


def _road(package, status):
    manifest_bytes = (package / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    verified = _check_road_files(package, manifest)
    _check_world_metadata(manifest)
    status["road"] = {
        "ready": True,
        "id": manifest["id"],
        "path": str(package),
        "source": manifest["source"],
        "contact": manifest["contact"],
        "spawn": manifest["spawn"],
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "asset_sha256": verified,
    }
    return manifest


def _dynamics(package, manifest, status, components):
    provider, factory, options = resolve_component(components, "simulator")
    static = "static" in manifest["contact"]
    if static and factory is not None:
        raise ValueError("static contact assets require the built-in physx provider")
    physics = _prepare_physics(package, manifest, factory, options)
    route_error = None
    try:
        route = reference_route(
            json.loads((package / manifest["calibration"]).read_text(encoding="utf-8")), manifest["spawn"]
        )
    except (ValueError, TypeError) as error:
        # A path is optional. Preserve other workflows on roads with, for
        # example, a self-intersecting reference or a repeated GPS sample.
        route, route_error = None, str(error)
    if manifest.get("default_path") == "route" and route is None:
        raise ValueError(route_error or "default reference path is unavailable")
    _, _, spawn, front_spawn, yaw = physics
    status["physics"] = {
        "ready": True,
        "backend": "PhysX 5 Vehicle2" if factory is None else provider,
        "provider": provider,
        "spawn": spawn,
        "reference_path": {"available": route is not None, "error": route_error},
        "front_vehicle": {
            "spawn": front_spawn,
            "half_extents": FRONT_HALF_EXTENTS,
            "initial_yaw_rad": yaw,
        }
        if front_spawn
        else None,
    }
    if factory is None:
        from .physics import has_compound_collider
        from .vehicle_collider import ego_parts

        compound = not static and options.get("compound", True) and has_compound_collider()
        status["physics"]["static_contacts"] = static
        status["physics"].update(collider_model="compound" if compound else "single_box",
                                 collider_shapes_ego=len(ego_parts()) if compound else 1)
    return physics, route


def _sensor_unavailable(*_args, **_kwargs):
    raise RuntimeError("observation requested from a dynamics-only trial")


def open_dynamics(package, *, components=None, expected_version=None, scan_steps=None, lidar_mode="geometric"):
    """An isolated state-feedback trial. Never install these engines in the live catalog.

    Recheck the complete road package before importing the configured simulator.
    The overall status intentionally remains unready for driving. No controller,
    rendering weights or texture pack is opened. Only explicit range-only
    evaluations need the scan acceleration structure.
    """
    package = Path(package).resolve()
    status = _new_status()
    manifest = _road(package, status)
    if expected_version is not None and status["road"]["manifest_sha256"] != expected_version:
        raise ValueError("road package changed before the dynamics trial")
    physics, route = _dynamics(package, manifest, status, components or {})
    physics_factory, height_at, spawn, front_spawn, yaw = physics
    scanner = _sensor_unavailable
    if scan_steps is not None:
        scanner, status["lidar"] = _prepare_lidar(package, manifest, scan_steps, lidar_mode)
        status["lidar_mode"] = lidar_mode
    return Engines(
        physics_factory,
        height_at,
        _sensor_unavailable,
        scanner,
        status,
        spawn,
        front_spawn,
        yaw,
        controller="external",
        route=route,
    )


def open_engines(
    package,
    checkpoint,
    camera_config,
    camera_width,
    lidar_azimuth_steps,
    *,
    components=None,
    appearance_dir=None,
    lidar_mode="geometric",
):
    components = components or {}
    package = Path(package).resolve()
    status = _new_status()
    errors = []
    with _initialization("road", status, errors):
        manifest = _road(package, status)
    if errors:
        status["error"] = errors[0]
        return None, status
    with _initialization("physics", status, errors):
        physics, route = _dynamics(package, manifest, status, components)
    with _initialization("camera", status, errors):
        # A package can declare a built-in representation, never a Python import.
        # A configured renderer always wins. Never mask a missing Gaussian checkpoint.
        appearance = None
        if "renderer" not in components and manifest["rgb"].get("renderer") == "points":
            if appearance_dir is not None:
                candidate = Path(appearance_dir) / status["road"]["manifest_sha256"]
                if (candidate / "index.json").is_file():
                    appearance = candidate
            components = {**components, "renderer": {"provider": "projective" if appearance else "points"}}
        if "renderer" not in components and manifest["rgb"].get("renderer") in ("layered", "scenery", "district"):
            components = {**components, "renderer": {"provider": manifest["rgb"]["renderer"]}}
        provider, factory, options = resolve_component(
            components, "renderer", "points", "projective", "layered", "scenery", "district"
        )
        if provider in ("district", "scenery", "streetcrafter"):
            options = {"task": True}
        if provider == "district":
            from .district.camera import open_camera as factory
        if provider == "scenery":
            from .scenery.package import open_camera as factory
        if provider == "layered":
            from .layered_camera import open_camera as factory

            if appearance_dir is None:
                raise ValueError("layered camera requires --appearance-dir")
            options = {"root": appearance_dir, "task": True}
        if provider == "points":
            from .point_camera import open_camera as factory
        if provider == "projective":
            from .appearance import open_camera as factory

            if appearance_dir is None:
                raise ValueError("projective camera requires --appearance-dir")
            root = Path(appearance_dir).resolve()
            directory = root / status["road"]["manifest_sha256"]
            if not (directory / "index.json").resolve().is_relative_to(root):
                raise ValueError("appearance index outside the configured directory")
            options = {"directory": directory}
        render_camera, capture_time, status["camera"], inspect_camera, prepare = _prepare_camera(
            package, manifest, checkpoint, camera_config, camera_width, provider, factory, options
        )
    with _initialization("lidar", status, errors):
        render_lidar, status["lidar"] = _prepare_lidar(package, manifest, lidar_azimuth_steps, lidar_mode)
        status["lidar_mode"] = lidar_mode
    with _initialization("control_source", status, errors):
        controller, factory, options = resolve_component(components, "control_source", "external")
        controller_factory = None if factory is None else lambda: factory(**options)
        status["control_source"] = {"ready": True, "provider": controller}
    if errors:
        status["error"] = "; ".join(errors)
        return None, status
    physics_factory, height_at, spawn, front_spawn, yaw = physics
    engines = Engines(
        physics_factory,
        height_at,
        render_camera,
        render_lidar,
        status,
        spawn,
        front_spawn,
        yaw,
        capture_time,
        controller,
        controller_factory,
        inspect_camera=inspect_camera,
        route=route,
        prepare_camera=prepare,
    )
    # Smoke-test physics and sensors before creating a customer controller.
    with _initialization("physics", status, errors):
        probe = Session(
            replace(engines, controller="external", controller_factory=None),
            "collision" if front_spawn is not None else "solo",
            "chase",
        )
    if errors:
        status["physics"]["ready"] = False
        status["error"] = errors[0]
        return None, status
    try:
        snapshot = probe.advance({"steps": 3, "control": NEUTRAL.as_dict()})
        if not snapshot["status"]["ready"]:
            failed_device = snapshot["events"][-1].get("device", "physics")
            status[failed_device]["ready"] = False
            status[failed_device]["error"] = snapshot["status"]["error"]
            status["error"] = snapshot["status"]["error"] or snapshot["status"]["terminal"]
            return None, status
        for kind in ("camera", "lidar"):
            observation = snapshot["observations"][kind]
            if observation is None:
                status[kind]["ready"] = False
                status[kind]["error"] = f"{kind} produced no startup observation"
                status["error"] = status[kind]["error"]
                return None, status
            status[kind]["startup_sample_end_s"] = observation["sample_end_s"]
        engines.poster = probe.observation("camera")
    finally:
        probe.close()
    status["ready"] = True
    return engines, status


# Also expose the singular spelling for clients opening one world.
open_engine = open_engines
