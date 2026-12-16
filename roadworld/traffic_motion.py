"""Opt-in planar motion over a directed reference. No inferred lanes or contact."""

from math import cos, isfinite, remainder, sin, sqrt, tau

import numpy as np

from .protocol import RequestError


def origin(spec, route, *, validate=True):
    """Project the existing centre. A path request never implicitly rotates the box."""
    pose = spec["pose"]
    if route is None:
        raise RequestError("这条道路没有有向参考轨迹，不能沿参考轨迹行驶。", 422)
    foot = route.project((pose["x_m"], pose["y_m"]))
    if foot is None:
        raise RequestError(f"{spec['name']} 的起点超出参考轨迹或没有唯一投影。", 422)
    if validate and abs(remainder(pose["yaw_rad"] - foot.heading, tau)) > 1e-6:
        raise RequestError(f"{spec['name']} 的起始方向未对齐参考轨迹，请先预览并应用方向校准。", 422)
    return foot


def align(doc, key, route):
    """Apply a requested preview to a newly normalized document; preserve world XY."""
    actor = next((a for a in doc["actors"] if a["id"] == key), None)
    if type(key) is not int or actor is None or actor.get("path") != "route":
        raise RequestError("请选择一辆沿参考轨迹行驶的交通车。")
    foot = origin(actor, route, validate=False)
    before = actor["pose"]
    after = dict(before, yaw_rad=remainder(foot.heading, tau))
    actor["pose"] = after
    if "source" in actor and after != before:
        actor["source"]["edited"] = True
    return dict(
        id=key,
        before=before,
        after=after,
        station_m=foot.station,
        offset_m=foot.offset,
        delta_yaw_rad=remainder(after["yaw_rad"] - before["yaw_rad"], tau),
    )


class RouteExit(Exception):
    """A rejected target must not commit timers, distances or any other vehicle."""

    def __init__(self, reason, **detail):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


class TravelPath:
    """Walk a fixed offset polyline at its own arc speed, not the reference speed."""

    def __init__(self, spec, route):
        self.route = route
        foot = origin(spec, route)
        # A nearest segment and the smoothly interpolated heading need not be
        # exactly perpendicular. Carry the full initial offset, rotated with the
        # reference, and insert the unchanged start as the first vertex.
        start = spec["pose"]["x_m"], spec["pose"]["y_m"]
        centre = route.at(foot.station)
        dx, dy = start[0] - centre[0], start[1] - centre[1]
        i = np.searchsorted(route.s, foot.station, side="right")
        stations = np.r_[foot.station, route.s[i:]]
        headings = np.r_[foot.heading, route.heading[i:]]
        c, s = np.cos(headings - foot.heading), np.sin(headings - foot.heading)
        ref = np.vstack((centre[:2], route.xy[i:]))
        xy = ref + np.column_stack((dx * c - dy * s, dx * s + dy * c))
        xy[0] = start
        delta = np.diff(xy, axis=0)
        # Stop before entering a fold (offset beyond the local turning radius).
        folded = np.flatnonzero(np.sum(delta * np.diff(ref, axis=0), axis=1) <= 0)
        n = int(folded[0]) + 1 if folded.size else len(xy)
        self.stop = "traffic_route_ambiguous" if folded.size else "traffic_outside_route"
        self.stations = stations[:n]
        self.headings = headings[:n]
        self.xy = xy[:n]
        self.lengths = np.r_[0.0, np.cumsum(np.hypot(*delta[: n - 1].T))]

    def preview(self):
        """Two XY polylines for the editor, sampled by offset distance, not by time.

        No future support, leader selection or speed assumptions. The reference
        is the original road curve at the same stations, not an inferred lane.
        """
        end = min(32.0, float(self.lengths[-1]))
        distances = np.linspace(0, end, 1 + int(np.ceil(end / 0.5)))
        stations = np.interp(distances, self.lengths, self.stations)
        return {
            "span_m": end,
            "path_xy_m": np.column_stack([np.interp(distances, self.lengths, col) for col in self.xy.T]).tolist(),
            "reference_xy_m": [list(self.route.at(s)[:2]) for s in stations],
        }

    def station(self, distance):
        return float(np.interp(distance, self.lengths, self.stations))

    def position(self, distance):
        last = float(self.lengths[-1])
        if not isfinite(distance) or distance < 0:
            raise ValueError("invalid path distance")
        if distance > last + 1e-9:
            raise RouteExit(self.stop, requested_m=distance, available_m=last)
        x, y, yaw = (float(np.interp(distance, self.lengths, a)) for a in (*self.xy.T, self.headings))
        # Do not silently jump to another section of a folded or ambiguous path.
        station = self.station(distance)
        foot = self.route.project((x, y))
        if foot is None or abs(foot.station - station) > 2 * abs(foot.offset) + 1e-5:
            raise RouteExit("traffic_route_ambiguous", requested_m=distance, reference_m=station)
        return x, y, remainder(yaw, tau)

    def separation(self, own, other):
        # Both positions measured on the follower's offset path. Beyond its
        # first fold there is no meaningful longitudinal gap.
        if other.station > self.stations[-1]:
            raise RouteExit(self.stop, reference_m=other.station, end_m=float(self.stations[-1]))
        pair = np.interp([own.station, other.station], self.stations, self.lengths)
        return float(pair[1] - pair[0])


def _leader(key, boxes, speeds, path, projections):
    def project(uid):
        # One route and one immutable snapshot for this entire step.
        if uid not in projections:
            projections[uid] = path.route.project(boxes[uid][:2])
        if projections[uid] is None:
            raise RouteExit("traffic_route_ambiguous", reference_id=uid)
        return projections[uid]

    x, y, yaw, length, width = boxes[key]
    best = None
    if path is not None:
        own = project(key)
    for uid, (ox, oy, angle, ol, ow) in boxes.items():
        if uid == key:
            continue
        if path is None:
            ahead = (ox - x) * cos(yaw) + (oy - y) * sin(yaw)
            side = (oy - y) * cos(yaw) - (ox - x) * sin(yaw)
            relative = angle - yaw
        else:
            other = project(uid)
            ahead = other.station - own.station
            side = other.offset - own.offset
            relative = angle - other.heading
        c, s = cos(relative), abs(sin(relative))
        if ahead <= 0 or c < 0.5 or 2 * abs(side) > width + ow * c + ol * s:
            continue
        if path is not None:
            ahead = path.separation(own, other)
        gap = ahead - (length + ol * c + ow * s) * 0.5
        candidate = gap, uid, speeds[uid] * c
        if best is None or candidate < best:
            best = candidate
    return best or (None, None, None)


def idm_acceleration(spec, speed, gap, lead_speed):
    """Bounded IDM. Free-road acceleration, comfortable braking and clamp in m/s²."""
    a, b, braking = 2.2, 2.0, 4.5
    desired = spec["speed_mps"]
    if not (isfinite(speed) and speed >= 0 and isfinite(desired) and desired > 0):
        raise ValueError("invalid IDM speed")
    if gap is not None and not (isfinite(gap) and isfinite(lead_speed)):
        raise ValueError("invalid IDM leader")
    # These saturated branches avoid division by zero and overflow at tiny
    # positive desired speeds or clearances. The lower clamp is already active.
    if speed >= 2 * desired:
        return -braking
    interaction = 0.0
    if gap is not None:
        dynamic = speed * spec["headway_s"] + speed * (speed - lead_speed) / (2 * sqrt(a * b))
        wanted = spec["gap_m"] + max(0.0, dynamic)
        if wanted >= 2 * gap:
            return -braking
        interaction = (wanted / gap) ** 2
    return max(-braking, a * (1 - (speed / desired) ** 4 - interaction))


def follow(spec, boxes, speeds, dt, path=None, *, projections=None):
    key = spec["id"]
    v = speeds[key]
    if not isfinite(dt) or dt <= 0.0:
        raise ValueError("invalid IDM time step")
    gap, leader, lead_speed = _leader(key, boxes, speeds, path, {} if projections is None else projections)
    a = idm_acceleration(spec, v, gap, lead_speed)
    # Integrate only until reaching a bound, then keep that speed for the
    # rest of the step. Initial speeds above the goal still brake gradually.
    end = v + a * dt
    new = min(spec["speed_mps"], end) if a > 0 else max(0.0, end)
    active = dt if new == end else (new - v) / a
    distance = 0.5 * (v + new) * active + new * (dt - active)
    return new, leader, gap, distance
