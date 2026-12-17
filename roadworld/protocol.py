"""Road World Model v1 contracts for state, observations and actuation."""

from dataclasses import dataclass
from io import BytesIO
import math
from typing import TypedDict

import numpy as np


PROTOCOL_VERSION = 1
MAX_SCENARIO_DURATION_S = 300.0
NAV_COMMANDS = ("LEFT", "RIGHT", "STRAIGHT", "LANEFOLLOW", "CHANGELANELEFT", "CHANGELANERIGHT")
WORLD_FRAME_ID = "road_world"
ROAD_AXES = "+X forward, +Y left, +Z up"
CAMERA_AXES = "+X right, +Y down, +Z forward"
STEERING_LIMIT_RAD = math.radians(30)


class Pose(TypedDict):
    """Position in world meters and body-to-world XYZW unit quaternion."""

    position: list[float]
    orientation: list[float]


class Contact(TypedDict):
    other: str
    actor_id: int | None
    impulse: list[float]


class VehicleBus(TypedDict):
    speed_mps: float
    longitudinal_speed_mps: float
    yaw_rate_rad_s: float
    front_steer_rad: float
    gear: str


class VehicleState(Pose):
    """The minimum ego state. Adapters may also supply optional diagnostics."""

    bus: VehicleBus
    wheels: list[Pose]
    chassis_contacts: list[Contact]


@dataclass(frozen=True)
class WorldState:
    """One physics sample. The session owns the timestamp and actor IDs."""

    vehicle: VehicleState
    actors: dict[int, Pose]

    def validate(self):
        for pose in (self.vehicle, *self.actors.values(), *self.vehicle["wheels"]):
            position, orientation = pose["position"], pose["orientation"]
            if (len(position) != 3 or len(orientation) != 4
                    or not all(math.isfinite(x) for x in (*position, *orientation))
                    or not math.isclose(math.hypot(*orientation), 1., abs_tol=1e-4)):
                raise ValueError("WorldState requires finite XYZ and a unit XYZW quaternion")
        bus = self.vehicle["bus"]
        quantities = (bus["speed_mps"], bus["longitudinal_speed_mps"],
                      bus["yaw_rate_rad_s"], bus["front_steer_rad"])
        if not all(math.isfinite(value) for value in quantities) or bus["speed_mps"] < 0:
            raise ValueError("WorldState requires finite bus quantities and nonnegative speed")
        if bus["gear"] not in ("forward", "reverse"):
            raise ValueError("WorldState gear must be forward or reverse")


def simulation_header(session_id, run_id):
    return {"protocol_version": PROTOCOL_VERSION, "session_id": session_id,
            "run_id": run_id, "frame_id": WORLD_FRAME_ID}


def sensor_header(session_id, run_id, kind, sequence, start_ms, end_ms, delivery_ms):
    header = {**simulation_header(session_id, run_id), "sensor": kind, "sequence": sequence,
              "sample_start_s": start_ms / 1000, "sample_end_s": end_ms / 1000,
              "delivery_time_s": delivery_ms / 1000}
    if kind == "camera":
        return {**header, "encoding": "jpeg", "pixel_format": "rgb8", "camera_axes": CAMERA_AXES}
    return {**header, "encoding": "json", "coordinate_units": "m"}


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class VehicleControl:
    steering_rad: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    gear: str = "forward"

    def as_dict(self):
        return vars(self).copy()


NEUTRAL = VehicleControl()


def number(value, name, minimum, maximum):
    if type(value) not in (float, int) or not minimum <= value <= maximum:
        raise RequestError(f"{name} must be a number in [{minimum}, {maximum}]")
    return float(value)


def choice(value, name, choices):
    if value not in choices:
        raise RequestError(f"{name} must be one of {', '.join(choices)}")
    return value


def fields(payload, allowed):
    if not isinstance(payload, dict):
        raise RequestError("the JSON body must be an object")
    extra = payload.keys() - set(allowed)
    if extra:
        raise RequestError(f"unknown field: {min(extra)}")


def finite_number(value, name):
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            result = float(value)
            if math.isfinite(result):
                return result
        except OverflowError:
            pass
    raise RequestError(f"{name} must be a finite number")


def normalize_navigation(navigation):
    """Return only the command and optional ego-frame target (+x forward, +y left)."""
    if navigation is None:
        return None
    fields(navigation, ("command", "target_point_m"))
    command = navigation.get("command")
    if not isinstance(command, str):
        raise RequestError("expected a navigation command")
    result = {"command": choice(command.strip().upper(), "command", NAV_COMMANDS)}
    if "target_point_m" in navigation:
        target = navigation["target_point_m"]
        if not isinstance(target, (list, tuple)) or len(target) != 2:
            raise RequestError("expected target_point_m [x, y]")
        result["target_point_m"] = [finite_number(v, "target_point_m") for v in target]
    return result


def control_request(payload):
    fields(payload, ("steering_rad", "throttle", "brake", "gear"))
    return VehicleControl(
        number(payload.get("steering_rad", 0.0), "steering_rad", -STEERING_LIMIT_RAD, STEERING_LIMIT_RAD),
        number(payload.get("throttle", 0.0), "throttle", 0.0, 1.0),
        number(payload.get("brake", 0.0), "brake", 0.0, 1.0),
        choice(payload.get("gear", "forward"), "gear", ("forward", "reverse")),
    )


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    depth_z_m: np.ndarray
    alpha: np.ndarray
    world_from_camera: np.ndarray
    sample_time_s: float
    captured_actor_ids: tuple[int, ...] = ()

    def jpeg(self, quality=88):
        from PIL import Image

        with BytesIO() as output:
            Image.fromarray(self.rgb).save(output, format="JPEG", quality=quality)
            return output.getvalue()
