"""Recompute the registered comparison from metric samples on import.

The importer checks the original file digests. These arithmetic checks do
not validate the camera calibration or the manual selection of lane marks.
"""

import math

import numpy as np


def _match(expected, actual, what):
    # This tolerance is for serialization and matrix arithmetic only.
    if not np.allclose(expected, actual, rtol=0.0, atol=1e-7):
        raise ValueError(f"registered comparison disagrees on {what}")


def _lines(reg, shift):
    edges = ("left", "divider", "right")
    rows = reg["samples"]
    ids = {}
    for r in rows:
        digest = reg["frames_sha256"][str(r["frame"])]
        if r["group"] not in ("fit", "check") or ids.setdefault(digest, r["group"]) != r["group"]:
            raise ValueError("registered comparison reuses a check exposure")
    fit = [r for r in rows if r["group"] == "fit" and r["xyz_m"] is not None]
    valid = [r for r in rows if r["group"] == "check" and r["xyz_m"] is not None]
    if (
        not fit
        or not valid
        or reg["held_out_points"] != len(valid)
        or reg["unsupported_points"] != len(rows) - len(fit) - len(valid)
    ):
        raise ValueError("inconsistent lane sample counts")
    a = np.array([[r["xyz_m"][0], *(r["edge"] == k for k in edges)] for r in fit], float)
    b = np.array([r["xyz_m"][1] for r in fit], float)
    params, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != 4 or not params[1] > params[2] > params[3]:
        raise ValueError("invalid lane geometry")
    angle = math.atan(params[0])
    _match(angle, reg["heading_rad"], "heading")
    _match(params[1:], [reg["intercepts_m"][k] for k in edges], "line intercepts")
    c, s = math.cos(angle), math.sin(angle)
    _match(-np.diff(params[1:]) * c, reg["lane_widths_m"], "lane widths")
    residual = []
    for k in edges:
        values = []
        for r in valid:
            if r["edge"] != k:
                continue
            x, y, _ = r["xyz_m"]
            v = (y - reg["intercepts_m"][k]) * c - x * s
            _match(v, r["error_m"], "mark residual")
            values.append(v)
        item = reg["held_out_by_edge"][k]
        if not values or len(values) != item["n"]:
            raise ValueError("invalid held-out edge count")
        _match(np.percentile(np.abs(values), 95), item["abs_p95_m"], "edge P95")
        residual.extend(values)
    _match(np.percentile(np.abs(residual), 95), reg["held_out_abs_p95_m"], "lane P95")
    _match(
        np.percentile(np.abs(np.asarray(residual) - shift), 95),
        reg["shifted_left_1m_abs_p95_m"],
        "shifted P95",
    )
    return np.array(sorted(r["xyz_m"][:2] for r in valid if r["edge"] == "divider")), np.array([c, s])


def _axles(frames, direction):
    ego = np.array([f["ego_rear_xy"] for f in frames])
    npc = np.array([f["npc_rear_xy"] for f in frames])
    if ego.shape != npc.shape or ego.shape != (len(frames), 2):
        raise ValueError("expected two rear axle XY pairs per time")
    _match((npc - ego) @ direction, [f["gap"] for f in frames], "same-step gap")
    return npc


def validate_registration(doc):
    event = doc["evidence"]
    normal = doc["runs"]["approach"]
    braking = doc["runs"]["early_brake"]
    dt = doc["dt"]
    early = doc["inputs"]["early_brake_s"]
    n = doc["matched_prefix_samples"]
    if n != round(early / dt) or not 0 <= n <= len(normal["frames"]):
        raise ValueError("wrong pre-braking sample count")
    for key, run in doc["runs"].items():
        checksums = event["digests"]
        if (
            checksums["manifest.json"] != doc["version"]
            or checksums[key + ".csv"] != run["trajectory_sha256"]
            or checksums[key + "-repeat.csv"] != run["trajectory_sha256"]
        ):
            raise ValueError("registered trajectory or world checksums differ")
    for f, g in zip(normal["frames"][:n], braking["frames"][:n]):
        if any(f[k] != g[k] for k in ("ego", "npc", "gap", "brake", "throttle")):
            raise ValueError("trajectories differ before the first planned brake")
    shift = event["shift_m"]
    _match(1.0, shift, "prescribed 1 m control")
    reg = event["registration"]
    divider, direction = _lines(reg, shift)
    events = {e["type"]: e["time_s"] for e in normal["events"]}
    if any(e["type"] == "cutin_trigger" for e in braking["events"]):
        raise ValueError("early braking triggered a lane change")
    _match(events["cross"], event["original"]["time_s"], "crossing time")
    threshold = doc["inputs"]["threshold_m"]

    def below(rows):
        return next((f["t"] for f in rows if f["gap"] < threshold), None)

    if below(braking["frames"]) is not None or below(normal["frames"]) is None:
        raise ValueError("inconsistent threshold history")
    _match(below(normal["frames"]), events["below"], "threshold time")
    _match(events["cutin_trigger"] - events["below"], event["trigger_lag_s"], "trigger lag")
    for t in (events["cutin_trigger"], event["shifted_trigger_s"]):
        tick = round(t / dt)
        if not 1 <= tick <= len(normal["frames"]):
            raise ValueError("trigger outside the registered trace")
        _match(t, tick * dt, "trigger time")
    _match([f["t"] for f in normal["frames"]], [v[0] for v in event["shifted_track"]], "shifted track time")
    # Older v1 exports lack raw axle pairs. Still check the interpolation
    # and schedule, and only check every axle pair if present.
    measurements = event.get("shifted_measurements")
    if measurements is not None:
        _axles(braking["frames"], direction)
        _match([f["t"] for f in normal["frames"]], [f["t"] for f in measurements], "shifted sample time")
    for name, offset, frames in [("original", 0.0, normal["frames"]), ("shifted", shift, measurements)]:
        mark = event[name]
        x, y = mark["x_m"], mark["y_m"]
        if not divider[0, 0] <= x <= divider[-1, 0]:
            raise ValueError("crossing beyond held-out divider")
        _match(y - np.interp(x, *divider.T), mark["y_minus_interpolated_check_m"], "crossing residual")
        if measurements is None:
            continue
        rear = _axles(frames, direction)
        longitudinal, lateral = rear.T
        signed = (
            (lateral - reg["intercepts_m"]["divider"]) * direction[0] - longitudinal * direction[1] - offset
        )
        changes = np.flatnonzero(np.diff(signed < 0)) + 1
        if len(changes) != 1:
            raise ValueError("expected one physical divider crossing")
        i = int(changes[0])
        _match(rear[i], [x, y], "rear axle at crossing")
        _match(signed[i - 1 : i + 1], mark["signed_distance_before_after_m"], "distances at crossing")
        _match(frames[i]["t"], mark["time_s"], "axle crossing time")
        if name == "shifted":
            t = below(frames)
            if t is None:
                raise ValueError("no physical threshold in shifted control")
            _match(event["shifted_trigger_s"] - t, event["shifted_lag_s"], "shifted trigger lag")
    return doc
