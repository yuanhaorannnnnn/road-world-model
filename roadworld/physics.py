"""PhysX 5 Vehicle2 reference car and rigid obstacles.

World and actor frames are right-handed metres (+X forward, +Y left, +Z up).
Poses use xyzw body-to-world quaternions and yaw radians, positive to the left.
`spawn` is the chassis/COM origin, about 0.54 m above level supported road.
The legacy chassis box is centered at (0, 0, 0.24) in that frame.
The reference calibration and friction are sample assumptions for software-in-the-loop.
"""

from __future__ import annotations

import ctypes as C
from functools import lru_cache
import math
import os
from pathlib import Path
from threading import RLock

import numpy as np

FIXED_DT = 0.01
NOMINAL_SPAWN_CLEARANCE = 0.54
MAX_STEER_RAD = math.pi / 6
CHASSIS_CENTER = (0.0, 0.0, 0.24)
CHASSIS_HALF_EXTENTS = (2.25, 0.86, 0.46)
WHEEL_RADIUS = 0.343
WHEEL_HALF_WIDTH = 0.158
WHEEL_IDS = ("FL", "FR", "RL", "RR")

_Vec3 = C.c_float * 3
_Quat = C.c_float * 4
_U32 = C.c_uint32
_Ptr = C.c_void_p


class _Pose(C.Structure):
    _fields_ = [("p", _Vec3), ("q", _Quat)]


class _Wheel(C.Structure):
    _fields_ = [
        ("pose", _Pose), ("point", _Vec3), ("normal", _Vec3),
        ("jounce", C.c_float), ("separation", C.c_float),
        ("rotation_speed", C.c_float), ("rotation_angle", C.c_float),
        ("steer", C.c_float), ("friction", C.c_float), ("load", C.c_float), ("plane_offset", C.c_float),
        ("suspension_force", _Vec3), ("tire_force", _Vec3),
        ("hit", C.c_int32), ("contact", C.c_int32), ("hit_position_valid", C.c_int32),
    ]


class _Snapshot(C.Structure):
    _fields_ = [
        ("chassis", _Pose), ("velocity", _Vec3), ("angular_velocity", _Vec3),
        ("throttle", C.c_float), ("brake", C.c_float), ("steer", C.c_float),
        ("wheels", _Wheel * 4), ("tick", _U32),
    ]


class _Contact(C.Structure):
    _fields_ = [
        ("p", _Vec3), ("normal", _Vec3), ("impulse", _Vec3),
        ("separation", C.c_float), ("obstacle", C.c_int32),
    ]


class _Box(C.Structure):
    _fields_ = [("p", _Vec3), ("half", _Vec3)]


def library_path() -> Path:
    """Native adapter selected for this process, also used by offline run manifests."""
    default_path = Path(__file__).resolve().parents[1] / ".deps/roadworld-physx-build/libroadworld_physx.so"
    return Path(os.environ.get("ROADWORLD_PHYSX_LIB", default_path))


@lru_cache(maxsize=1)
def _native():
    path = library_path()
    try:
        lib = C.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"Unable to load {path}. Run tools/build_physx.sh from the repository.") from exc

    try:
        lib.rw_snapshot_size.restype, lib.rw_snapshot_size.argtypes = _U32, ()
        if lib.rw_snapshot_size() != C.sizeof(_Snapshot):
            raise RuntimeError("The native PhysX snapshot does not match the Python binding. Run tools/build_physx.sh.")
        if not hasattr(lib, "rw_create_oriented"):
            raise RuntimeError("The native PhysX library is out of date. Run tools/build_physx.sh.")
    except AttributeError as exc:
        raise RuntimeError("The native PhysX library is out of date. Run tools/build_physx.sh.") from exc

    signatures = {
        "rw_error": (C.c_char_p, ()),
        "rw_create_oriented": (
            _Ptr, (_Ptr, _U32, _Ptr, _U32, _Vec3, C.c_float, C.POINTER(_Box), _U32, C.c_int, C.POINTER(C.c_float)),
        ),
        "rw_destroy": (None, (_Ptr,)),
        "rw_reset": (C.c_int, (_Ptr, _Vec3, C.c_float)),
        "rw_step": (C.c_int, (_Ptr, C.c_float, C.c_float, C.c_float)),
        "rw_read": (None, (_Ptr, C.POINTER(_Snapshot))),
        "rw_contact_count": (_U32, (_Ptr,)),
        "rw_contact": (None, (_Ptr, _U32, C.POINTER(_Contact))),
        "rw_obstacle_pose": (None, (_Ptr, _U32, C.POINTER(_Pose))),
        "rw_obstacle_target": (None, (_Ptr, _U32, _Vec3, C.c_float)),
    }
    if hasattr(lib, "rw_create_compound"):
        signatures["rw_create_compound"] = (
            _Ptr, signatures["rw_create_oriented"][1] + (C.POINTER(_Box), C.POINTER(_U32), _U32)
        )
    if hasattr(lib, "rw_set_state"):
        _Vec4 = C.c_float * 4
        signatures["rw_set_state"] = (C.c_int, (_Ptr, _Vec3, _Vec4, _Vec3, _Vec3, _Vec4, C.c_float, _U32))
    for name, (result, arguments) in signatures.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, arguments
    if hasattr(lib, "rw_step_gear"):
        lib.rw_step_gear.restype, lib.rw_step_gear.argtypes = C.c_int, (_Ptr, C.c_float, C.c_float, C.c_float, C.c_int)
        lib.rw_is_reverse.restype, lib.rw_is_reverse.argtypes = C.c_int, (_Ptr,)
    return lib


def has_compound_collider():
    return hasattr(_native(), "rw_create_compound")


def has_set_state():
    return hasattr(_native(), "rw_set_state")


def _vec3(values, name: str) -> _Vec3:
    coords = np.asarray(values, dtype=np.float32)
    if coords.shape != (3,) or not np.isfinite(coords).all():
        raise ValueError(f"{name} must have three finite coordinates")
    return _Vec3(*coords)


def _yaw(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("yaw must be finite")
    return math.remainder(value, math.tau)


def _pose(raw: _Pose) -> dict:
    q = list(raw.q)
    x, y, z, w = q
    return {
        "position": list(raw.p), "orientation": q,
        "yaw": math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    }


class PhysXVehicle:
    """Own one reference vehicle and its PhysX scene, with a fixed 100 Hz step.

    `vertices` are an Nx3 float array and `triangles` are Mx3 vertex indices.
    Use upward winding for road surfaces. Optional boxes are (center, half_extents)
    pairs or (center, half_extents, yaw) triples with yaw in radians. Their kinematic
    targets move native colliders in the next physics step. obstacle_models
    supplies the matching shells (default saloon). compound=False selects
    the legacy ABI for a paired contact baseline.
    Road-only wheel queries avoid applying a second force to these box contacts.
    The default wheel query is a Vehicle2 sweep. Use `query="raycast"` for comparisons.
    """

    def __init__(self, vertices, triangles, spawn=(0.0, 0.0, NOMINAL_SPAWN_CLEARANCE), yaw=0.0,
                 obstacles=(), *, query="sweep", obstacle_models=None, compound=True):
        self._lock = RLock()
        self._world = None
        self._spawn = (_vec3(spawn, "spawn"), _yaw(yaw))
        if query not in ("sweep", "raycast"):
            raise ValueError("query must be 'sweep' or 'raycast'")
        self.query = query
        points = np.ascontiguousarray(vertices, dtype=np.float32)
        faces = np.asarray(triangles)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("vertices must be a finite Nx3 array of at least three vertices")
        if (
            faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(points)
            or max(len(points), len(faces)) >= 2**32
        ):
            raise ValueError("triangles must be a nonempty Mx3 integer array of valid vertex indices")
        faces = np.ascontiguousarray(faces, dtype=np.uint32)
        boxes, obstacle_yaw = [], []
        for center, half_extents, *heading in obstacles:
            half = _vec3(half_extents, "half_extents")
            if min(half) <= 0:
                raise ValueError("obstacle half_extents must be positive")
            if len(heading) > 1:
                raise ValueError("obstacle must contain center, half_extents and optionally yaw")
            boxes.append(_Box(_vec3(center, "center"), half))
            obstacle_yaw.append(_yaw(heading[0]) if heading else 0.0)
        self._obstacle_extents = [list(box.half) for box in boxes]
        self._lib = _native()
        create = self._lib.rw_create_oriented
        self.collider_model = "single_box"
        self.ego_parts = ((CHASSIS_CENTER, CHASSIS_HALF_EXTENTS),)
        self.obstacle_parts = [(((0., 0., 0.), half),) for half in self._obstacle_extents]
        extra = ()
        if compound and has_compound_collider():
            from .vehicle_collider import ego_parts, traffic_parts

            self.collider_model = "compound"
            models = ["saloon"] * len(boxes) if obstacle_models is None else obstacle_models
            self.ego_parts = ego_parts()
            self.obstacle_parts = [traffic_parts(half, model)
                                   for half, model in zip(self._obstacle_extents, models, strict=True)]
            groups = [self.ego_parts, *self.obstacle_parts]
            parts = [_Box(_vec3(c, "center"), _vec3(h, "half_extents")) for group in groups for c, h in group]
            extra = ((_Box * len(parts))(*parts), (_U32 * len(groups))(*map(len, groups)), len(parts))
            create = self._lib.rw_create_compound
        self._world = create(
            points.ctypes.data, len(points), faces.ctypes.data, len(faces),
            *self._spawn, (_Box * len(boxes))(*boxes), len(boxes), query == "sweep",
            (C.c_float * len(boxes))(*obstacle_yaw), *extra,
        )
        if not self._world:
            raise RuntimeError(self._lib.rw_error().decode())

    def _require_world(self):
        if not self._world:
            raise RuntimeError("PhysX vehicle is closed")
        return self._world

    def close(self):
        with self._lock:
            if self._world:
                self._lib.rw_destroy(self._world)
                self._world = None

    def __del__(self):
        if getattr(self, "_world", None):
            self.close()

    def __enter__(self):
        self._require_world()
        return self

    def __exit__(self, *exc_info):
        self.close()

    def set_state(self, position, orientation, linear_velocity, angular_velocity=(0.0, 0.0, 0.0),
                  wheel_omega=(0.0, 0.0, 0.0, 0.0), steer=0.0, tick=0) -> dict:
        if not hasattr(self._lib, "rw_set_state"):
            raise RuntimeError("Native PhysX library does not support rw_set_state")
        pos = _vec3(position, "position")
        quat = (C.c_float * 4)(*[float(v) for v in orientation])
        vel = _vec3(linear_velocity, "linear_velocity")
        ang = _vec3(angular_velocity, "angular_velocity")
        omega = (C.c_float * 4)(*[float(v) for v in wheel_omega])
        with self._lock:
            if not self._lib.rw_set_state(self._require_world(), pos, quat, vel, ang, omega, float(steer), int(tick)):
                error = self._lib.rw_error().decode()
                raise RuntimeError(error)
            return self.state()

    def reset(self, spawn=None, yaw=None) -> dict:
        original_spawn, original_yaw = self._spawn
        position = original_spawn if spawn is None else _vec3(spawn, "spawn")
        angle = original_yaw if yaw is None else _yaw(yaw)
        with self._lock:
            if not self._lib.rw_reset(self._require_world(), position, angle):
                error = self._lib.rw_error().decode()
                self.close()
                raise RuntimeError(error)
            return self.state()

    def set_obstacle_target(self, index: int, position, yaw: float = 0.0) -> None:
        target, yaw = _vec3(position, "obstacle target"), _yaw(yaw)
        if not 0 <= index < len(self._obstacle_extents):
            raise IndexError("obstacle index is out of range")
        with self._lock:
            self._lib.rw_obstacle_target(self._require_world(), index, target, yaw)

    @property
    def supports_reverse(self):
        return hasattr(self._lib, "rw_step_gear")

    def step(self, throttle=0.0, brake=0.0, steer=0.0, dt=FIXED_DT, *, gear="forward") -> dict:
        """Advance one step with pedals [0,1] and steering [-1,1], positive left."""
        if not math.isclose(float(dt), FIXED_DT, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"the PhysX step must be {FIXED_DT} seconds")
        throttle, brake, steer = map(float, (throttle, brake, steer))
        if not (0 <= throttle <= 1 and 0 <= brake <= 1 and -1 <= steer <= 1):
            raise ValueError("throttle and brake must be in [0,1] and steer in [-1,1]")
        if gear not in ("forward", "reverse"):
            raise ValueError("gear must be forward or reverse")
        if gear == "reverse" and not self.supports_reverse:
            raise RuntimeError("The native PhysX library needs rebuilding to enable reverse.")
        with self._lock:
            if gear == "reverse":
                success = self._lib.rw_step_gear(self._require_world(), throttle, brake, steer, 1)
            else:
                success = self._lib.rw_step(self._require_world(), throttle, brake, steer)
            if not success:
                raise RuntimeError(self._lib.rw_error().decode())
            return self.state()

    def state(self) -> dict:
        """Return the new state and wheel query samples from the step start.

        An SDK overlap retry can provide the contact plane without a reliable hit point.
        `contact_position` is None in that case. The plane is `normal·x + offset = 0`.
        """
        with self._lock:
            world = self._require_world()
            sample = _Snapshot()
            self._lib.rw_read(world, C.byref(sample))
            result = _pose(sample.chassis)
            wheel_states = []
            for name, wheel in zip(WHEEL_IDS, sample.wheels):
                wheel_states.append({
                    **_pose(wheel.pose), "id": name, "contact": bool(wheel.contact), "query_hit": bool(wheel.hit),
                    "contact_position": list(wheel.point) if wheel.hit_position_valid else None,
                    "contact_normal": list(wheel.normal) if wheel.hit else None,
                    "contact_plane_offset": wheel.plane_offset if wheel.hit else None,
                    "suspension_compression": wheel.jounce, "separation": wheel.separation if wheel.hit else None,
                    "rotation_speed": wheel.rotation_speed, "rotation_angle": wheel.rotation_angle,
                    "steer_angle": wheel.steer, "friction": wheel.friction, "load": wheel.load,
                    "suspension_force": list(wheel.suspension_force), "tire_force": list(wheel.tire_force),
                })
            chassis_contacts = []
            for index in range(self._lib.rw_contact_count(world)):
                contact = _Contact()
                self._lib.rw_contact(world, index, C.byref(contact))
                chassis_contacts.append({
                    "other": "road" if contact.obstacle < 0 else "obstacle",
                    "obstacle_index": None if contact.obstacle < 0 else contact.obstacle,
                    "position": list(contact.p), "normal": list(contact.normal),
                    "impulse": list(contact.impulse), "separation": contact.separation,
                })
            obstacle_poses = []
            for index, half_extents in enumerate(self._obstacle_extents):
                pose = _Pose()
                self._lib.rw_obstacle_pose(world, index, C.byref(pose))
                obstacle_poses.append({**_pose(pose), "half_extents": list(half_extents)})

            x, y, z, w = result["orientation"]
            forward = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
            speed = math.hypot(*sample.velocity)
            result.update({
                "tick": sample.tick, "time": sample.tick * FIXED_DT,
                "contact_sample_time": max(0, sample.tick - 1) * FIXED_DT,
                "velocity": list(sample.velocity), "angular_velocity": list(sample.angular_velocity), "speed": speed,
                "wheels": wheel_states, "chassis_contacts": chassis_contacts, "obstacles": obstacle_poses,
                "bus": {
                    "speed_mps": speed, "longitudinal_speed_mps": sum(v * f for v, f in zip(sample.velocity, forward)),
                    "wheel_speed_rad_s": [wheel["rotation_speed"] for wheel in wheel_states],
                    "front_steer_rad": 0.5 * (wheel_states[0]["steer_angle"] + wheel_states[1]["steer_angle"]),
                    "yaw_rate_rad_s": sample.angular_velocity[2],
                    "gear": "reverse" if self.supports_reverse and self._lib.rw_is_reverse(world) else "forward",
                    "throttle": sample.throttle, "brake": sample.brake, "steer": sample.steer,
                    "wheel_contact": [wheel["contact"] for wheel in wheel_states],
                },
            })
            return result
