"""Load one versioned road package into the native and observation adapters."""

from copy import copy
from dataclasses import replace
from hashlib import sha256
import json
import logging
from pathlib import Path
from threading import Lock

import numpy as np

from .runtime import EGO_HALF_EXTENTS, EGO_VEHICLE_ID, Engines, FRONT_HALF_EXTENTS, FRONT_VEHICLE_ID, NEUTRAL, Session


LOG = logging.getLogger(__name__)
REFERENCE_CHASSIS_CLEARANCE_M = 0.59


def _file_digest(path):
    digest = sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_road_files(package, manifest):
    expected = manifest["derived_sha256"]
    required = {
        manifest["calibration"], manifest["contact"]["mesh"], manifest["contact"]["coverage"],
        manifest["lidar"]["surface"],
    }
    if not required.issubset(expected):
        raise ValueError(f"derived_sha256 lacks required assets: {', '.join(sorted(required - expected.keys()))}")
    actual = {}
    for name, digest in expected.items():
        path = (package / name).resolve()
        if not path.is_relative_to(package):
            raise ValueError(f"derived asset path is outside the road package: {name}")
        actual[name] = _file_digest(path)
        if actual[name] != digest:
            raise ValueError(f"derived asset SHA-256 mismatch: {name}")
    return actual


def _camera_calibration(manifest, package, config_file, width, body_offset_z):
    rig = json.loads((package / manifest["calibration"]).read_text())
    capture_time = rig["frame_timestamp_s"][manifest["spawn"]["source_frame"]]
    if config_file is not None:
        custom = json.loads(config_file.read_text())
        return custom, capture_time
    camera_id = manifest["rgb"]["source_camera_id"]
    camera = next(camera for camera in rig["cameras"] if camera["id"] == camera_id)
    scale = width / camera["width"]
    height = round(camera["height"] * scale)
    intrinsics = np.asarray(camera["K"], dtype=float)
    intrinsics[0, :] *= scale
    intrinsics[1, :] *= height / camera["height"]
    ego_from_camera = np.asarray(camera["ego_from_camera"], dtype=float)
    ego_from_camera[2, 3] -= body_offset_z
    return {
        "K": intrinsics, "width": width, "height": height, "ego_from_camera": ego_from_camera,
        "model_from_world": np.linalg.inv(rig["world_from_gaussian"]),
    }, capture_time


def _prepare_physics(package, manifest):
    from .physics import PhysXVehicle
    from .scene import RoadSurface

    with np.load(package / manifest["contact"]["mesh"], allow_pickle=False) as mesh:
        vertices, triangles = mesh["vertices"], mesh["triangles"]
    surface = RoadSurface(package / manifest["contact"]["coverage"])
    entry = manifest["spawn"]
    x, y, yaw = entry["x_m"], entry["y_m"], entry["yaw_rad"]

    def height_at(x, y):
        z, _ = surface.heights(np.array([x, y]))
        return float(z) if np.isfinite(z) else None

    road_z = height_at(x, y)
    if road_z is None:
        raise ValueError("configured ego spawn is outside the reconstructed contact surface")
    distance = 9.0
    front_x, front_y = x + distance * np.cos(yaw), y + distance * np.sin(yaw)
    front_height = height_at(front_x, front_y)
    if front_height is None:
        raise ValueError("front vehicle spawn is outside the reconstructed contact surface")
    spawn = (x, y, road_z + REFERENCE_CHASSIS_CLEARANCE_M)
    front_spawn = (float(front_x), float(front_y), front_height + FRONT_HALF_EXTENTS[2])

    def physics_factory():
        return PhysXVehicle(vertices, triangles, spawn, yaw, obstacles=((front_spawn, FRONT_HALF_EXTENTS, yaw),))

    with physics_factory() as probe:
        state = probe.state()
        if len(state["obstacles"]) != 1 or len(state["wheels"]) != 4:
            raise RuntimeError("PhysX did not create one front body and a four-wheel reference vehicle")
    return physics_factory, height_at, spawn, front_spawn, yaw


def _prepare_camera(package, manifest, checkpoint, config_file, width, body_offset_z):
    from .camera import GaussianCamera
    from .composite import VehicleInstance, render_vehicles

    config, capture_time = _camera_calibration(manifest, package, config_file, width, body_offset_z)
    digest = _file_digest(checkpoint)
    expected = manifest["rgb"]["checkpoint_sha256"]
    declared = Path(manifest["rgb"]["checkpoint"])
    declared = declared if declared.is_absolute() else package / declared
    if checkpoint.resolve() == declared.resolve() and digest != expected:
        raise ValueError("road package checkpoint SHA-256 mismatch")
    camera = GaussianCamera(checkpoint, config)
    camera_lock = Lock()
    device_id = "front-pinhole-virtual"

    def render(sample_time_s, ego_pose, actor_pose, camera_override, wheel_poses):
        actor = VehicleInstance(actor_pose, FRONT_HALF_EXTENTS, FRONT_VEHICLE_ID, color=(188, 91, 49))
        instances = [actor]
        if camera_override is not None:
            body_pose = ego_pose.copy()
            body_pose[:3, 3] += body_pose[:3, 2] * 0.24
            instances.append(VehicleInstance(
                body_pose, EGO_HALF_EXTENTS, EGO_VEHICLE_ID, color=(44, 126, 162), wheelbase=2.86,
                track_width=1.59, wheel_radius=0.343, wheel_half_width=0.158, axle_midpoint_x=-0.16,
                wheel_center_z=-0.48, wheel_poses=wheel_poses,
            ))
        with camera_lock:
            frame = camera.draw(ego_pose, sample_time_s, world_from_camera=camera_override)
            rgb, _, ids = render_vehicles(frame.rgb, frame.depth_z_m, frame.world_from_camera, camera.K, instances)
            encoded = replace(frame, rgb=rgb).jpeg()
        return encoded, {
            "device_id": device_id,
            "frame_id": "road_world",
            "camera_axes": "+X right, +Y down, +Z forward",
            "world_from_camera": frame.world_from_camera.tolist(),
            "world_from_ego": ego_pose.tolist(),
            "world_from_front_actor": actor_pose.tolist(),
            "K": camera.K.tolist(), "width": camera.width, "height": camera.height,
            "capture_relative_time_s": sample_time_s,
            "actor_visible_pixels": {
                str(instance.actor_id): int(np.count_nonzero(ids == instance.actor_id)) for instance in instances
            },
            "coverage": {
                "background_depth_fraction": float(np.isfinite(frame.depth_z_m).mean()),
                "pose_support": "chase_outside_capture_trajectory" if camera_override is not None else "capture_neighborhood_unrated",
            },
        }

    status = {
        "ready": True, "backend": camera.renderer_name, "checkpoint": str(checkpoint),
        "checkpoint_format": camera.checkpoint_format, "rasterize_mode": camera.rasterize_mode,
        "checkpoint_sha256": digest,
        "checkpoint_matches_road_manifest": digest == expected,
        "recorded_actors": "disabled", "device_id": device_id, "width": camera.width, "height": camera.height,
        "exposure_model": "midpoint_global", "coverage": manifest["rgb"]["validity"],
    }
    return render, capture_time, status


def _prepare_lidar(package, manifest, azimuth_steps):
    from .composite import VehicleInstance, vehicle_triangles
    from .lidar import LidarActor, LidarConfig, LidarRenderer, VisibleGeometry

    scene = VisibleGeometry.from_npz(package / manifest["lidar"]["surface"])
    config = LidarConfig.preview(azimuth_steps=azimuth_steps)
    renderer = LidarRenderer(scene, config)
    actor_triangles, _ = vehicle_triangles(VehicleInstance(np.eye(4), FRONT_HALF_EXTENTS, FRONT_VEHICLE_ID))
    indices = np.arange(actor_triangles.size // 3).reshape(-1, 3)
    actor_template = LidarActor(str(FRONT_VEHICLE_ID), actor_triangles.reshape(-1, 3), indices, lambda _: np.eye(4))

    def render(start, end, body_pose_at, actor_pose_at):
        actor = copy(actor_template)
        actor.pose_at = actor_pose_at
        scan = renderer.render(start, end, body_pose_at, actors=(actor,)).as_dict()
        scan["max_range_m"] = config.max_range_m
        return scan

    return render, {
        "ready": True, "backend": "recorded surfels + metric actor meshes", "device_id": config.device_id,
        "device_profile": config.device_profile, "beams": len(config.beam_phase),
        "hardware_calibrated": False, "coverage": manifest["lidar"]["unsupported_directions"],
    }


def open_engines(package, checkpoint, camera_config, camera_width, lidar_azimuth_steps):
    package = Path(package).resolve()
    status = {part: {"ready": False, "state": "unavailable"} for part in ("road", "physics", "camera", "lidar")}
    status.update(ready=False, error=None)
    errors = []
    active = "road"
    try:
        manifest_bytes = (package / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest["schema_version"] != 1:
            raise ValueError(f"unsupported road package version {manifest['schema_version']}")
        verified = _check_road_files(package, manifest)
        status["road"] = {
            "ready": True, "id": manifest["id"], "path": str(package), "source": manifest["source"],
            "contact": manifest["contact"], "spawn": manifest["spawn"],
            "manifest_sha256": sha256(manifest_bytes).hexdigest(), "asset_sha256": verified,
        }
        active = "physics"
        physics = _prepare_physics(package, manifest)
        _, _, spawn, front_spawn, yaw = physics
        status["physics"] = {
            "ready": True, "backend": "PhysX 5 Vehicle2", "spawn": spawn,
            "front_vehicle": {"spawn": front_spawn, "half_extents": FRONT_HALF_EXTENTS, "initial_yaw_rad": yaw},
        }
    except Exception as error:
        LOG.exception("Initialization failed for %s", active)
        status[active]["error"] = str(error)
        errors.append(f"{active}: {error}")
        if active == "road":
            status["error"] = "; ".join(errors)
            return None, status
    active = "camera"
    try:
        checkpoint = Path(checkpoint or manifest["rgb"]["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = package / checkpoint
        if camera_width < 96 or camera_width > 1920:
            raise ValueError("camera width must be in [96, 1920]")
        spawn_info = manifest["spawn"]
        body_offset_z = spawn_info["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M - spawn_info["recorded_ego_origin_z_m"]
        render_camera, capture_time, status[active] = _prepare_camera(
            package, manifest, checkpoint, camera_config, camera_width, body_offset_z
        )
    except Exception as error:
        LOG.exception("Initialization failed for %s", active)
        status[active]["error"] = str(error)
        errors.append(f"{active}: {error}")
    active = "lidar"
    try:
        if not 8 <= lidar_azimuth_steps <= 720:
            raise ValueError("LiDAR azimuth steps must be in [8, 720]")
        render_lidar, status[active] = _prepare_lidar(package, manifest, lidar_azimuth_steps)
    except Exception as error:
        LOG.exception("Initialization failed for %s", active)
        status[active]["error"] = str(error)
        errors.append(f"{active}: {error}")
    if errors:
        status["error"] = "; ".join(errors)
        return None, status
    physics_factory, height_at, spawn, front_spawn, yaw = physics
    engines = Engines(physics_factory, height_at, render_camera, render_lidar, status, spawn, front_spawn, yaw, capture_time)
    probe = Session(engines, "collision", "chase")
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
    finally:
        probe.close()
    status["ready"] = True
    return engines, status
