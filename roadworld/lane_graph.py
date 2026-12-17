"""Directed polylines. Stations follow horizontal arc length, as in ReferenceRoute and OpenDRIVE."""

from collections import deque
from dataclasses import dataclass, fields
import math
from types import MappingProxyType

import numpy as np

from .protocol import RequestError, fields as check_fields, finite_number

SCHEMA = "roadworld.lane-graph.v1"


def _id(value):
    if not isinstance(value, str) or not value.strip():
        raise RequestError("expected nonempty identifier")
    return value


def _nonnegative(value, name):
    value = finite_number(value, name)
    if value < 0:
        raise RequestError(f"{name} must be nonnegative")
    return value


def _positive(value, name):
    value = finite_number(value, name)
    if value <= 0:
        raise RequestError(f"{name} must be positive")
    return value


def _coordinates(value):
    try:
        points = np.asarray(value)
        if points.dtype.kind in "iuf":
            points = points.astype(np.float64)
            if np.isfinite(points).all():
                return points
    except (TypeError, ValueError, OverflowError):
        pass
    raise RequestError("expected finite coordinates")


@dataclass(frozen=True, eq=False)
class Lane:
    id: str
    centerline_xyz_m: np.ndarray
    width_m: float
    speed_limit_mps: float = 13.9
    lane_type: str = "driving"
    predecessors: tuple[str, ...] = ()
    successors: tuple[str, ...] = ()
    left_neighbor: str | None = None
    right_neighbor: str | None = None
    stop_line_s_m: float | None = None
    signal_group_id: str | None = None

    def __post_init__(self):
        _id(self.id)
        _id(self.lane_type)
        for name in ("width_m", "speed_limit_mps"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        for name in ("predecessors", "successors"):
            refs = getattr(self, name)
            if not isinstance(refs, (tuple, list)):
                raise RequestError("expected lane reference list")
            object.__setattr__(self, name, tuple(_id(i) for i in refs))
        for ref in (self.left_neighbor, self.right_neighbor, self.signal_group_id):
            if ref is not None:
                _id(ref)
        xyz = _coordinates(self.centerline_xyz_m)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2:
            raise RequestError("expected Nx3 lane centerline")
        delta = np.diff(xyz[:, :2], axis=0)
        lengths = np.hypot(*delta.T)
        stations = np.r_[0., np.cumsum(lengths)]
        if not np.isfinite(stations).all() or np.any(np.diff(stations) <= 0):
            raise RequestError("invalid length or duplicate adjacent lane vertices")
        for name, value in (("centerline_xyz_m", xyz), ("s", stations), ("_lengths", lengths),
                            ("_direction", delta / lengths[:, None])):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.stop_line_s_m is not None:
            stop = _nonnegative(self.stop_line_s_m, "stop_line_s_m")
            if stop > self.length_m:
                raise RequestError("stop line outside lane")
            object.__setattr__(self, "stop_line_s_m", stop)

    @property
    def length_m(self):
        return float(self.s[-1])

    def document(self):
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        return dict(data, centerline_xyz_m=self.centerline_xyz_m.tolist(),
                    predecessors=list(self.predecessors), successors=list(self.successors))


@dataclass(frozen=True)
class ConflictZone:
    id: str
    lane_a: str
    s_a_m: float
    lane_b: str
    s_b_m: float
    radius_m: float

    def __post_init__(self):
        for value in (self.id, self.lane_a, self.lane_b):
            _id(value)
        for key in ("s_a_m", "s_b_m"):
            object.__setattr__(self, key, _nonnegative(getattr(self, key), key))
        object.__setattr__(self, "radius_m", _positive(self.radius_m, "radius_m"))


@dataclass(frozen=True)
class LaneProjection:
    lane_id: str
    s_m: float
    lateral_m: float
    z_m: float
    yaw_rad: float
    distance_m: float


@dataclass(frozen=True)
class AheadMatch:
    actor_id: int | str
    lane_id: str
    s_gap_m: float
    lateral_m: float
    z_m: float
    lane_path: tuple[str, ...]


def _records(items, cls):
    if not isinstance(items, list):
        raise RequestError(f"expected list of {cls.__name__}")
    result = []
    for item in items:
        check_fields(item, [f.name for f in fields(cls)])
        try:
            result.append(cls(**item))
        except TypeError as exc:
            raise RequestError(f"invalid {cls.__name__} record") from exc
    return result


class LaneGraph:
    def __init__(self, lanes, conflict_zones=()):
        by_id = {}
        for lane in lanes:
            if not isinstance(lane, Lane) or lane.id in by_id:
                raise RequestError("invalid or duplicate lane")
            by_id[lane.id] = lane
        if not by_id:
            raise RequestError("expected at least one lane")
        for lane in by_id.values():
            for ref in (*lane.predecessors, *lane.successors, lane.left_neighbor, lane.right_neighbor):
                if ref is not None and ref not in by_id:
                    raise RequestError(f"unknown lane {ref}")
            if lane.id in (lane.left_neighbor, lane.right_neighbor):
                raise RequestError("lane cannot neighbor itself")
        self.lanes = MappingProxyType(by_id)
        self.conflict_zones = tuple(conflict_zones)
        seen = set()
        for zone in self.conflict_zones:
            if not isinstance(zone, ConflictZone) or zone.id in seen or zone.lane_a == zone.lane_b:
                raise RequestError("invalid or duplicate conflict zone")
            seen.add(zone.id)
            for key, s in ((zone.lane_a, zone.s_a_m), (zone.lane_b, zone.s_b_m)):
                if key not in by_id or s > by_id[key].length_m:
                    raise RequestError("invalid conflict zone lane or station")

    def to_document(self):
        return dict(schema=SCHEMA, lanes=[lane.document() for lane in self.lanes.values()],
                    conflict_zones=[vars(zone).copy() for zone in self.conflict_zones])

    @classmethod
    def from_document(cls, raw):
        check_fields(raw, ("schema", "lanes", "conflict_zones"))
        if raw.get("schema") != SCHEMA:
            raise RequestError("expected " + SCHEMA)
        return cls(_records(raw.get("lanes"), Lane), _records(raw.get("conflict_zones", []), ConflictZone))

    @classmethod
    def from_reference_route(cls, route, *, width_m=3.5, left_lanes=0, right_lanes=0, z_m=0.0,
                             height_at=None, speed_limit_mps=13.9):
        if any(type(n) is not int or n < 0 for n in (left_lanes, right_lanes)):
            raise RequestError("expected nonnegative integer lane counts")
        width = _positive(width_m, "width_m")
        base = finite_number(z_m, "z_m")
        normal = np.column_stack((-np.sin(route.heading), np.cos(route.heading)))
        lanes = []
        # Signed lane indices: 0 is the reference, positive is left.
        ids = {i: str(i) for i in range(-right_lanes, left_lanes + 1)}
        for i, key in ids.items():
            xy = route.xy + normal * (width * i)
            heights = [height_at(x, y) if height_at is not None else None for x, y in xy]
            z = [base if h is None else finite_number(h, "height") for h in heights]
            lanes.append(Lane(key, np.column_stack((xy, z)), width, speed_limit_mps,
                              left_neighbor=ids.get(i + 1), right_neighbor=ids.get(i - 1)))
        return cls(lanes)

    def neighbor_lanes(self, lane_id):
        lane = self.lanes[lane_id]
        return {"left": lane.left_neighbor, "right": lane.right_neighbor}

    def point_at(self, lane_id, s_m, lateral_m=0.0):
        lane = self.lanes.get(lane_id)
        s = finite_number(s_m, "s_m")
        lateral = finite_number(lateral_m, "lateral_m")
        if lane is None or not 0 <= s <= lane.length_m:
            return None
        i = max(0, int(np.searchsorted(lane.s, s)) - 1)
        a, b = lane.centerline_xyz_m[i:i + 2]
        t = (s - lane.s[i]) / (lane.s[i + 1] - lane.s[i])
        x, y, z = (1 - t) * a + t * b
        u, v = lane._direction[i]
        return float(x - lateral * v), float(y + lateral * u), float(z), math.atan2(v, u)

    def project(self, point, *, max_z_diff_m=2.0, max_lateral_m=None, lane_ids=None):
        p = _coordinates(point)
        if p.shape not in ((2,), (3,)):
            raise RequestError("expected XY or XYZ")
        dz = _nonnegative(max_z_diff_m, "max_z_diff_m")
        limit = math.inf if max_lateral_m is None else _nonnegative(max_lateral_m, "max_lateral_m")
        best = None
        for key in self.lanes if lane_ids is None else lane_ids:
            if key not in self.lanes:
                raise RequestError(f"unknown lane {key}")
            lane = self.lanes[key]
            xyz, direction = lane.centerline_xyz_m, lane._direction
            rel = p[:2] - xyz[:-1, :2]
            along = np.clip(np.einsum("ij,ij->i", rel, direction), 0, lane._lengths)
            error = rel - along[:, None] * direction
            distance = np.hypot(*error.T)
            t = along / lane._lengths
            z = (1 - t) * xyz[:-1, 2] + t * xyz[1:, 2]
            if len(p) == 3:
                distance[np.abs(z - p[2]) > dz] = np.inf
            i = int(np.argmin(distance))
            if not math.isfinite(distance[i]) or distance[i] > limit:
                continue
            if best is None or distance[i] < best.distance_m:
                u, v = direction[i]
                lateral = u * error[i, 1] - v * error[i, 0]
                best = LaneProjection(key, float(lane.s[i] + along[i]), float(lateral), float(z[i]),
                                      math.atan2(v, u), float(distance[i]))
        return best

    def ahead_of(self, ego_proj, candidates, *, max_distance_m=150.0, max_z_diff_m=2.0, same_lane_only=True):
        limit = _nonnegative(max_distance_m, "max_distance_m")
        dz = _nonnegative(max_z_diff_m, "max_z_diff_m")
        start = ego_proj.lane_id
        origin = self.point_at(start, ego_proj.s_m)
        if origin is None or abs(origin[2] - ego_proj.z_m) > dz:
            return []
        # Signed distance to each lane's start. Revisit merges if a shorter route is found.
        offsets = {start: -ego_proj.s_m}
        parents = {start: None}
        if not same_lane_only:
            for neighbor in self.neighbor_lanes(start).values():
                if neighbor is not None:
                    foot = self.project(origin[:2], lane_ids=[neighbor])
                    if foot and abs(foot.z_m - origin[2]) <= dz:
                        offsets[neighbor] = -foot.s_m
                        parents[neighbor] = start
        pending = deque(offsets)
        while pending:
            key = pending.popleft()
            lane = self.lanes[key]
            end = offsets[key] + lane.length_m
            if end > limit:
                continue
            for child in lane.successors:
                if child in offsets and offsets[child] <= end:
                    continue
                # Check the seam, not total climb. A continuous uphill lane can gain many metres.
                if abs(lane.centerline_xyz_m[-1, 2] - self.lanes[child].centerline_xyz_m[0, 2]) <= dz:
                    offsets[child] = end
                    parents[child] = key
                    pending.append(child)
        result = []
        for actor_id, candidate in candidates.items():
            p = candidate if isinstance(candidate, LaneProjection) else self.project(candidate, max_z_diff_m=dz)
            if p is None or p.lane_id not in offsets:
                continue
            gap = offsets[p.lane_id] + p.s_m
            if 0 < gap <= limit:
                pos = self.point_at(p.lane_id, p.s_m)
                if pos and abs(pos[2] - p.z_m) <= dz:
                    path = [p.lane_id]
                    while parents[path[-1]] is not None:
                        path.append(parents[path[-1]])
                    result.append(AheadMatch(actor_id, p.lane_id, gap, p.lateral_m, p.z_m, tuple(reversed(path))))
        return sorted(result, key=lambda match: match.s_gap_m)
