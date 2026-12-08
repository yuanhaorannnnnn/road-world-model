"""Validate the scenario editor's single lead-vehicle braking scenario."""

from math import pi

import numpy as np

from .protocol import RequestError, fields, number
from .scenarios import FRONT_HALF_EXTENTS, FRONT_VEHICLE_ID, ScenarioActor


def editor_document(payload):
    fields(payload, ("name", "ego", "lead", "brake", "duration_s"))
    name = payload.get("name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80 or any(ord(char) < 32 for char in name):
        raise RequestError("scenario name must contain 1–80 printable characters")
    result = {"name": name.strip()}
    for role in ("ego", "lead"):
        pose = payload.get(role)
        keys = ("x_m", "y_m", "yaw_rad") + (("speed_mps",) if role == "lead" else ())
        fields(pose, keys)
        result[role] = {
            "x_m": number(pose.get("x_m"), f"{role}.x_m", -10000, 10000),
            "y_m": number(pose.get("y_m"), f"{role}.y_m", -10000, 10000),
            "yaw_rad": number(pose.get("yaw_rad"), f"{role}.yaw_rad", -pi, pi),
        }
        if role == "lead":
            result[role]["speed_mps"] = number(pose.get("speed_mps"), "lead.speed_mps", 0.1, 20)
    brake = payload.get("brake")
    fields(brake, ("time_s", "deceleration_mps2"))
    duration = number(payload.get("duration_s"), "duration_s", 0.1, 60)
    time_s = number(brake.get("time_s"), "brake.time_s", 0, duration)
    deceleration = number(brake.get("deceleration_mps2"), "brake.deceleration_mps2", 0.1, 12)
    if np.floor(time_s * 100 + 1e-9) + np.ceil(result["lead"]["speed_mps"] / deceleration * 100 - 1e-9) > np.floor(duration * 100 + 1e-9):
        raise RequestError("scenario duration must allow the lead vehicle to stop")
    return {**result, "brake": {"time_s": time_s, "deceleration_mps2": deceleration}, "duration_s": duration}


def default_document(engines):
    def pose(position):
        return {"x_m": position[0], "y_m": position[1], "yaw_rad": engines.yaw}

    if engines.front_spawn is None:
        raise RequestError("no lead-vehicle spawn in the road package", 503)
    return {"name": "前车制动", "ego": pose(engines.spawn), "lead": {**pose(engines.front_spawn), "speed_mps": 3},
            "brake": {"time_s": 2, "deceleration_mps2": 2}, "duration_s": 6}


def covered_height(height_at, pose):
    z = height_at(pose["x_m"], pose["y_m"])
    if z is None:
        raise RequestError("vehicle spawn falls outside the measured road surface")
    return z


def lead_actor(document, height_at):
    lead = document["lead"]
    z = covered_height(height_at, lead) + FRONT_HALF_EXTENTS[2]
    return ScenarioActor(FRONT_VEHICLE_ID, (lead["x_m"], lead["y_m"], z),
                         FRONT_HALF_EXTENTS, lead["yaw_rad"], lead["speed_mps"])


def contact_tiles(surface):
    """Merge contiguous valid columns within each row for the top-down editor."""
    tiles = []
    for index, column in enumerate(surface.valid):
        cuts = np.flatnonzero(np.diff(np.r_[False, column, False]))
        tiles.extend([float(surface.x[index]), float(surface.y[start]),
                      float(surface.x[index + 1]), float(surface.y[end])]
                     for start, end in zip(cuts[::2], cuts[1::2]))
    return tiles
