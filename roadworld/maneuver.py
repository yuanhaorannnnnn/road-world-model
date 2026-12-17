"""A measured-offset cut-in. Coordinates follow the initial heading, never an inferred lane ID."""

import math

from .protocol import MAX_SCENARIO_DURATION_S, RequestError, fields, number, choice
from .scenarios import FRONT_HALF_EXTENTS, FRONT_VEHICLE_ID, ScenarioActor

DEFAULTS = {
    "distance_m": 20.0,
    "offset_m": 3.5,
    "speed_mps": 4.0,
    "trigger_m": 16.0,
    "change_s": 3.0,
    "duration_s": 14.0,
    "early_brake_s": 2.5,
}


def maneuver_document(payload):
    fields(payload, (*DEFAULTS, "path"))
    doc = {**DEFAULTS, **payload}
    for key, lo, hi in (
        ("distance_m", 5, 100),
        ("offset_m", -7, 7),
        ("speed_mps", 1, 15),
        ("trigger_m", 2, 60),
        ("change_s", 1, 10),
        ("duration_s", 2, MAX_SCENARIO_DURATION_S),
        ("early_brake_s", 0, MAX_SCENARIO_DURATION_S),
    ):
        doc[key] = number(doc[key], key, lo, hi)
    if abs(doc["offset_m"]) < 2:
        raise RequestError("横向偏移至少 2 m，负值表示右侧")
    if doc["distance_m"] <= doc["trigger_m"]:
        raise RequestError("初始纵距须大于触发距离")
    if max(doc["change_s"], doc["early_brake_s"]) >= doc["duration_s"]:
        raise RequestError("仿真时限必须长于切入用时和提前制动时刻")
    if choice(doc.get("path", "heading"), "path", ("heading", "route")) == "heading":
        doc.pop("path", None)
    return doc


def start_actor(engines, doc):
    yaw = engines.yaw
    c, s = math.cos(yaw), math.sin(yaw)
    x = engines.spawn[0] + doc["distance_m"] * c - doc["offset_m"] * s
    y = engines.spawn[1] + doc["distance_m"] * s + doc["offset_m"] * c
    if doc.get("path") == "route":
        if engines.route is None:
            raise RequestError("此世界没有可用的参考轨迹。")
        initial = engines.route.at(doc["distance_m"], doc["offset_m"])
        if initial is None:
            raise RequestError("旁车起点超出参考轨迹，请减小初始纵距。")
        x, y, yaw = initial
    z = engines.height_at(x, y)
    if z is None:
        raise RequestError("旁车起点超出接触网格，请调整纵距或横向偏移")
    return ScenarioActor(
        FRONT_VEHICLE_ID, (x, y, z + FRONT_HALF_EXTENTS[2]), FRONT_HALF_EXTENTS, yaw, doc["speed_mps"]
    )


def longitudinal(ego, other, yaw):
    return (other[0] - ego[0]) * math.cos(yaw) + (other[1] - ego[1]) * math.sin(yaw)


def lane_change(doc, elapsed):
    progress = min(1.0, elapsed / doc["change_s"]) if elapsed is not None else 0.0
    a = math.pi * progress
    offset = doc["offset_m"] * (0.5 + 0.5 * math.cos(a))
    lateral_speed = -doc["offset_m"] * 0.5 * math.pi * math.sin(a) / doc["change_s"]
    return offset, lateral_speed


def next_target(actor, spawn_yaw, doc, elapsed, dt):
    """Local cosine transition; integrate longitudinal speed along the path."""
    offset, lateral_speed = lane_change(doc, elapsed)
    yaw = spawn_yaw + math.atan2(lateral_speed, doc["speed_mps"])
    forward = doc["speed_mps"] * dt
    side = offset - actor
    c, s = math.cos(spawn_yaw), math.sin(spawn_yaw)
    return forward * c - side * s, forward * s + side * c, yaw


def propose(surface, spawn, route=None):
    """Prefer the side with continuous support for the nominal untriggered trajectory."""
    import numpy as np

    doc = DEFAULTS.copy()
    if route is not None:
        doc["path"] = "route"
    c, s = math.cos(spawn["yaw_rad"]), math.sin(spawn["yaw_rad"])
    stations = np.linspace(doc["distance_m"], doc["distance_m"] + doc["speed_mps"] * doc["duration_s"], 301)
    candidates = []
    for side in (doc["offset_m"], -doc["offset_m"]):
        if route is None:
            x = spawn["x_m"] + c * stations - s * side
            y = spawn["y_m"] + s * stations + c * side
            points = np.c_[x, y]
        else:
            points = np.array([p[:2] for d in stations if (p := route.at(d, side)) is not None]).reshape(
                -1, 2
            )
        supported = np.isfinite(surface.heights(points)[0])
        candidates.append((int(supported.sum()), side))
    doc["offset_m"] = max(candidates)[1]
    return doc
