"""CPU traffic on B2 directed lane stations. Every policy reads one frozen frame."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from .lane_graph import LaneGraph, LaneProjection
from .protocol import RequestError, fields, finite_number
from .signals import SignalController

SCHEMA = "roadworld.reactive-traffic.v1"
# Desired speed, length, width, height, lateral acceleration (SI).
_PROFILES = {
    "vehicle": (13.9, 4.5, 1.8, 1.5, 4.5),
    "cyclist": (5., 1.8, .7, 1.6, 2.5),
    "pedestrian": (1.4, .6, .6, 1.7, 2.),
}


def _positive(x, name):
    if finite_number(x, name) <= 0:
        raise RequestError(f"{name} must be positive")
    return float(x)


@dataclass(frozen=True)
class IDMParams:
    v0_mps: float = 13.9
    s0_m: float = 2.
    T_s: float = 1.5
    a_max_mps2: float = 2.
    b_comf_mps2: float = 2.5
    delta: float = 4.
    b_emerg_mps2: float = 8.

    def __post_init__(self):
        for k, v in vars(self).items():
            value = finite_number(v, k)
            if value < 0 or (value == 0 and k != "v0_mps"):
                raise RequestError(f"invalid {k}")


@dataclass(frozen=True)
class MOBILParams:
    politeness: float = .3
    b_safe_mps2: float = 4.
    a_thr_mps2: float = .2
    cooldown_s: float = 3.

    def __post_init__(self):
        for k, v in vars(self).items():
            if finite_number(v, k) < 0:
                raise RequestError(f"negative {k}")


@dataclass(frozen=True)
class AgentState:
    id: int | str
    lane_id: str
    s_m: float
    speed_mps: float = 0.
    kind: str = "vehicle"
    idm: IDMParams | None = None
    # Output coordinates are at road level. s and speed refer to the longitudinal axis.
    x_m: float = 0.
    y_m: float = 0.
    z_m: float = 0.
    yaw_rad: float = 0.
    accel_mps2: float = 0.
    lat_accel_mps2: float = 0.
    yaw_rate_rad_s: float = 0.
    curvature: float = 0.
    target_lane_id: str | None = None
    leader_id: int | str | None = None
    gap_m: float | None = None

    def __post_init__(self):
        if (type(self.id) not in (str, int) or self.id == "" or not isinstance(self.lane_id, str)
                or not isinstance(self.kind, str) or self.kind not in _PROFILES):
            raise RequestError("invalid agent id or kind")
        if self.idm is None:
            object.__setattr__(self, "idm", IDMParams(_PROFILES[self.kind][0]))
        if not isinstance(self.idm, IDMParams) or finite_number(self.speed_mps, "speed_mps") < 0:
            raise RequestError("invalid IDM parameters or speed")

    @property
    def length_m(self):
        return _PROFILES[self.kind][1]

    @property
    def width_m(self):
        return _PROFILES[self.kind][2]

    @property
    def height_m(self):
        return _PROFILES[self.kind][3]

    @property
    def size_m(self):
        return _PROFILES[self.kind][1:4]


@dataclass(frozen=True)
class Transition:
    accel_mps2: float
    lateral_shift_m: float
    peak_lat_accel_mps2: float
    curvature: float
    yaw_rate_rad_s: float
    clamped: bool


# y/d = 10u^3 - 15u^4 + 6u^5. Derivative maxima on [0,1].
_SLOPE = 15 / 8
_BEND = 10 / math.sqrt(3)


def clamp_transition(speed_mps, dt_s, lateral_shift_m=0., *, accel_mps2=0., kind="vehicle",
                     idm=IDMParams(), max_lat_accel_mps2=None, max_curvature=.25,
                     max_yaw_rate_rad_s=1.):
    """Bound a rest-to-rest quintic shift, including its unsampled interior peaks."""
    v = finite_number(speed_mps, "speed_mps")
    t = _positive(dt_s, "dt_s")
    d = finite_number(lateral_shift_m, "lateral_shift_m")
    a = finite_number(accel_mps2, "accel_mps2")
    if v < 0 or kind not in _PROFILES:
        raise RequestError("invalid speed or kind")
    lat = _PROFILES[kind][4] if max_lat_accel_mps2 is None else _positive(max_lat_accel_mps2, "lateral limit")
    k = _positive(max_curvature, "max_curvature")
    yaw = _positive(max_yaw_rate_rad_s, "max_yaw_rate_rad_s")
    bounded = max(-idm.b_emerg_mps2, -v / t, min(a, idm.a_max_mps2))
    if not d:
        return Transition(bounded, 0., 0., 0., 0., a != bounded)
    # For a time polynomial, |k| <= |y''|/v_min² + |a y'|/v_min³.
    low = min(v, v + bounded * t)
    rate = _BEND / t**2
    turn = rate + abs(bounded) * _SLOPE / (t * low) if low > 0 else rate
    cap = min(lat / turn, k * low**2 / turn, yaw * low / turn)
    shift = math.copysign(min(abs(d), cap), d)
    omega = abs(shift) * turn / low if low > 0 else 0.
    return Transition(bounded, shift, abs(shift) * rate, omega / low if low > 0 else 0.,
                      omega, shift != d or a != bounded)


def validate_maneuver(*args, **kwargs):
    return not clamp_transition(*args, **kwargs).clamped


@dataclass(frozen=True)
class _Change:
    target: str
    start: float
    offset: float       # target station minus source station
    shift: float
    distance: float
    speed_cap: float

    def lateral(self, s):
        u = min(1., max(0., (s - self.start) / self.distance))
        y = self.shift * u**3 * (10 + u * (-15 + 6 * u))
        slope = self.shift * 30 * (u * (1 - u))**2 / self.distance
        return y, math.atan(slope)

    def clear(self, a, s):
        y, angle = self.lateral(s)
        return abs(y) >= a.width_m + a.length_m * abs(math.sin(angle)) / 2


class _Geometry:
    """Interpolate unwrapped tangents between chord midpoints, not vertex yaw jumps."""

    def __init__(self, lane):
        self.mid = (lane.s[1:] + lane.s[:-1]) / 2
        delta = np.diff(lane.centerline_xyz_m[:, :2], axis=0)
        self.heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        self.bends = np.abs(np.diff(self.heading) / np.diff(self.mid))

    def yaw(self, s):
        return float(np.interp(s, self.mid, self.heading))

    def bend(self, start, end):
        if not len(self.bends):
            return 0.
        i = max(0, bisect_right(self.mid, start) - 1)
        j = bisect_right(self.mid, end)
        return float(self.bends[i:j].max(initial=0.))


@dataclass(frozen=True)
class _Drive:
    accel: float
    leader: int | str | None = None
    gap: float | None = None
    ttc: float = math.inf
    leader_speed: float | None = None


def _idm(a, speed_limit, obstacles):
    p, v = a.idm, a.speed_mps
    if not p.v0_mps:
        return _Drive(-p.b_comf_mps2 if v else 0.)
    free = 1 - (v / min(p.v0_mps, speed_limit)) ** p.delta
    if not obstacles:
        return _Drive(p.a_max_mps2 * free)
    gap, speed, key = min(obstacles, key=lambda item: item[0])
    closing = v - speed
    desired = p.s0_m + max(0., v * p.T_s + v * closing / (2 * math.sqrt(p.a_max_mps2 * p.b_comf_mps2)))
    return _Drive(p.a_max_mps2 * (free - (desired / max(.01, gap))**2), key, gap,
                  max(0., gap) / closing if closing > 0 else math.inf, speed)


def _entry_time(gap, speed):
    return 0. if gap <= 0 else gap / speed if speed > 0 else math.inf


class _Frame:
    def __init__(self, sim, ego, time_s):
        self.sim = sim
        self.graph = sim.graph
        self.rows = defaultdict(dict)
        self.lights = {}
        self.stops = defaultdict(list)
        for a in sim.states.values():
            self.rows[a.lane_id][a.id] = a
            if a.id in sim.changes:
                self.reserve(a, sim.changes[a.id])
        if ego is not None:
            self.rows[ego.lane_id][None] = ego  # private key cannot shadow an agent
        if sim.signals:
            self.lights = {key: sim.signals.state_at(key, time_s) for key in sim.signals.groups}
            # Latch a real commitment, never one from a hypothetical MOBIL evaluation.
            for name, row in self.rows.items():
                lane = self.graph.lanes[name]
                if self.lights.get(lane.signal_group_id) == "yellow":
                    for key, a in row.items():
                        gap = self.line_gap(a, lane, a.s_m)
                        if key is not None and gap is not None and 0 <= gap < a.speed_mps**2 / (2 * a.idm.b_comf_mps2):
                            sim.committed.add((key, name))
        for zone in self.graph.conflict_zones:
            self.crossing(zone)

    def reserve(self, a, change):
        self.rows[change.target][a.id] = replace(a, lane_id=change.target, s_m=a.s_m + change.offset)

    def line_gap(self, a, lane, s):
        line = lane.stop_line_s_m
        if line is None and a.kind != "vehicle":
            line = self.sim.crosswalk_entry.get(lane.id)
        return None if line is None else line - s - a.length_m / 2

    def signal_gap(self, a, lane, s):
        if self.lights.get(lane.signal_group_id) not in ("red", "yellow"):
            return None
        gap = self.line_gap(a, lane, s)
        if gap is None or gap < 0 or (a.id, lane.id) in self.sim.committed:
            return None
        return gap

    def crossing(self, zone):
        for road, sc, walk, sw in ((zone.lane_a, zone.s_a_m, zone.lane_b, zone.s_b_m),
                                   (zone.lane_b, zone.s_b_m, zone.lane_a, zone.s_a_m)):
            if not self.rows[road] or not self.rows[walk]:
                continue
            if abs(self.graph.point_at(road, sc)[2] - self.graph.point_at(walk, sw)[2]) > 2:
                continue
            for key, car in self.rows[road].items():
                rc = zone.radius_m + car.length_m / 2
                if car.kind != "vehicle" or car.s_m > sc + rc:
                    continue
                dc = sc - rc - car.s_m
                tc = _entry_time(dc, car.speed_mps)
                for uid, vru in self.rows[walk].items():
                    rv = zone.radius_m + vru.length_m / 2
                    if vru.kind == "vehicle" or vru.s_m > sw + rv:
                        continue
                    dv = sw - rv - vru.s_m
                    tv = _entry_time(dv, vru.speed_mps)
                    light = self.signal_gap(vru, self.graph.lanes[walk], vru.s_m)
                    if dv > 0 and light is not None and light <= dv:
                        continue
                    # An occupant has priority. Do not command both to wait.
                    committed = dc <= 0 or (tc <= 1.5 and (
                        key is None or dc <= car.speed_mps**2 / (2 * car.idm.b_comf_mps2) + car.idm.s0_m))
                    if dv > 0 and committed:
                        self.stops[uid, walk].append((dv, 0., car.id))
                    elif dc > 0 and tv <= 2.:
                        self.stops[key, road].append((dc, 0., vru.id))

    def drive(self, a, *, omit=None, extra=None):
        lane = self.graph.lanes[a.lane_id]
        obstacles = list(self.stops[a.id, lane.id])
        if self.lights:
            for name, offset in self.sim.route[lane.id]:
                segment = self.graph.lanes[name]
                stop = self.signal_gap(a, segment, a.s_m - offset)
                if stop is not None:
                    obstacles.append((stop, 0., "signal:" + segment.signal_group_id))
                    break
        # Shortlist by rear bumper. B2-1 resolves directed distance and z seams.
        candidates = {}
        nearest = None
        for key, other in self.rows[lane.id].items():
            if key == a.id or (omit is not None and key == omit) or other.s_m <= a.s_m:
                continue
            if nearest is None or other.s_m - other.length_m / 2 < nearest[1].s_m - nearest[1].length_m / 2:
                nearest = key, other
        if nearest:
            candidates[nearest[0]] = nearest[1]
        if extra is not None:
            candidates[extra.id] = extra
        for name, _ in self.sim.route[lane.id][1:]:
            for key, other in self.rows.get(name, {}).items():
                if key != a.id and (omit is None or key != omit):
                    candidates.setdefault(key, other)
        if candidates:
            def projection(b):
                return LaneProjection(b.lane_id, b.s_m, 0., b.z_m, b.yaw_rad, 0.)

            matches = self.graph.ahead_of(projection(a), {k: projection(b) for k, b in candidates.items()})
            for m in matches:
                b = candidates[m.actor_id]
                obstacles.append((m.s_gap_m - (a.length_m + b.length_m) / 2, b.speed_mps, b.id))
        return _idm(a, lane.speed_limit_mps, obstacles)

    def follower_delta(self, candidate, *, entering):
        row = self.rows[candidate.lane_id]
        behind = [b for k, b in row.items() if k != candidate.id and b.s_m < candidate.s_m]
        if not behind:
            return 0.
        follower = max(behind, key=lambda b: b.s_m)
        before = self.drive(follower).accel
        after = (self.drive(follower, extra=candidate) if entering else
                 self.drive(follower, omit=candidate.id)).accel
        if entering and after < -self.sim.mobil.b_safe_mps2:
            return -math.inf
        return after - before

    def choose_lane(self, a):
        p = self.sim.mobil
        if (p is None or a.kind != "vehicle" or not a.idm.v0_mps or
                a.id in self.sim.cooldown or a.id in self.sim.changes):
            return None
        neighbors = self.graph.neighbor_lanes(a.lane_id).values()
        if not any(neighbors):
            return None
        old = self.drive(a)
        best, chosen = p.a_thr_mps2, None
        old_delta = self.follower_delta(a, entering=False)
        for name in neighbors:
            if name is None or self.graph.lanes[name].lane_type != self.graph.lanes[a.lane_id].lane_type:
                continue
            plan = self.sim.plan_shift(a, name)
            if plan is None:
                continue
            # Avoid stranding a stationary vehicle between lanes on a short approach.
            if old.leader_speed == 0 and not plan.clear(a, a.s_m + old.gap - a.idm.s0_m):
                continue
            candidate = replace(a, lane_id=name, s_m=a.s_m + plan.offset)
            if any(abs(b.s_m - candidate.s_m) <= (a.length_m + b.length_m) / 2
                   for b in self.rows[name].values()):
                continue
            new_delta = self.follower_delta(candidate, entering=True)
            if not math.isfinite(new_delta):
                continue
            new = self.drive(candidate)
            gain = new.accel - old.accel + p.politeness * (new_delta + old_delta)
            if new.accel >= -p.b_safe_mps2 and gain > best:
                best, chosen = gain, plan
        return chosen


class ReactiveTrafficSim:
    def __init__(self, graph: LaneGraph, agents=(), *, signals: SignalController | None = None,
                 mobil=MOBILParams(), respawn=False, max_curvature=.25, max_yaw_rate_rad_s=1.,
                 max_lat_accel_mps2=None):
        if not isinstance(graph, LaneGraph) or (signals is not None and not isinstance(signals, SignalController)):
            raise RequestError("expected lane graph and optional signal controller")
        if type(respawn) is not bool or (mobil is not None and not isinstance(mobil, MOBILParams)):
            raise RequestError("invalid respawn or MOBIL settings")
        if signals and any(lane.signal_group_id and lane.signal_group_id not in signals.groups
                           for lane in graph.lanes.values()):
            raise RequestError("unknown lane signal group")
        self.graph, self.signals, self.mobil = graph, signals, mobil
        self.respawn = respawn
        self.max_curvature = _positive(max_curvature, "max_curvature")
        self.max_yaw_rate_rad_s = _positive(max_yaw_rate_rad_s, "max_yaw_rate_rad_s")
        self.max_lat_accel_mps2 = (None if max_lat_accel_mps2 is None else
                                   _positive(max_lat_accel_mps2, "max_lat_accel_mps2"))
        self.geometry = {k: _Geometry(lane) for k, lane in graph.lanes.items()}
        self.successor = {
            k: next((n for n in lane.successors
                     if abs(lane.centerline_xyz_m[-1, 2] - graph.lanes[n].centerline_xyz_m[0, 2]) <= 2), None)
            for k, lane in graph.lanes.items()
        }
        self.route = {k: tuple(self._ahead(k)) for k in graph.lanes}
        self.crosswalk_entry = {}
        for zone in graph.conflict_zones:
            for name, s in ((zone.lane_a, zone.s_a_m), (zone.lane_b, zone.s_b_m)):
                self.crosswalk_entry[name] = min(s - zone.radius_m, self.crosswalk_entry.get(name, math.inf))
        self.committed = set()
        self.states = {}
        self.changes = {}
        self.cooldown = {}
        self.pending = {}
        self.diagnostics = dict(clamps_count=0, max_lat_accel_mps2=0., min_ttc_s=None,
                                lane_changes=0, despawned=0, respawned=0)
        for a in sorted(agents, key=lambda b: (type(b.id).__name__, b.id)):
            if a.id in self.states or len(self.states) >= 64:
                raise RequestError("duplicate id or more than 64 reactive agents")
            self.states[a.id] = self._place(a)
        self.initial = self.states.copy()

    def _ahead(self, start):
        # Match ahead_of's default horizon, following the first traversable branch.
        name, offset, seen = start, 0., set()
        while name and name not in seen and offset <= self.graph.lanes[start].length_m + 150.:
            yield name, offset
            seen.add(name)
            offset += self.graph.lanes[name].length_m
            name = self.successor[name]

    def _place(self, a):
        point = self.graph.point_at(a.lane_id, a.s_m)
        if point is None:
            raise RequestError("agent outside lane")
        return AgentState(a.id, a.lane_id, a.s_m, a.speed_mps, a.kind, a.idm,
                          *point[:3], self.geometry[a.lane_id].yaw(a.s_m))

    def to_document(self):
        return dict(schema=SCHEMA, graph=self.graph.to_document(),
                    agents=[dict(id=a.id, lane_id=a.lane_id, s_m=a.s_m, speed_mps=a.speed_mps,
                                 kind=a.kind, idm=asdict(a.idm)) for a in self.initial.values()],
                    signals=self.signals.to_document() if self.signals else None,
                    mobil=asdict(self.mobil) if self.mobil else None, respawn=self.respawn,
                    max_curvature=self.max_curvature, max_yaw_rate_rad_s=self.max_yaw_rate_rad_s,
                    max_lat_accel_mps2=self.max_lat_accel_mps2)

    @classmethod
    def from_document(cls, doc):
        fields(doc, ("schema", "graph", "signals", "agents", "mobil", "respawn", "max_curvature",
                     "max_yaw_rate_rad_s", "max_lat_accel_mps2"))
        if "graph" not in doc or not isinstance(doc.get("agents"), list):
            raise RequestError("expected graph and agent list")
        for a in doc["agents"]:
            fields(a, ("id", "lane_id", "s_m", "speed_mps", "kind", "idm"))
            if not {"id", "lane_id", "s_m"} <= a.keys():
                raise RequestError("expected agent id, lane_id and s_m")
            if "idm" in a:
                fields(a["idm"], IDMParams.__dataclass_fields__)
        if doc.get("mobil") is not None:
            fields(doc["mobil"], MOBILParams.__dataclass_fields__)
        data = dict(doc)
        if data.pop("schema", None) != SCHEMA:
            raise RequestError("expected " + SCHEMA)
        data["graph"] = LaneGraph.from_document(data["graph"])
        data["agents"] = [AgentState(**dict(a, idm=IDMParams(**a["idm"]) if "idm" in a else None))
                          for a in data["agents"]]
        if data.get("signals") is not None:
            data["signals"] = SignalController.from_document(data["signals"])
        if data.get("mobil") is not None:
            data["mobil"] = MOBILParams(**data["mobil"])
        return cls(**data)

    def _ego(self, state):
        if isinstance(state, AgentState):
            return self._place(state)
        if state is None:
            return None
        xyz = state.get("position")
        if xyz is None:
            xyz = (state["x_m"], state["y_m"], state.get("z_m", 0.))
        p = self.graph.project(xyz)
        if p is None or p.distance_m > self.graph.lanes[p.lane_id].width_m / 2:
            return None
        speed = state.get("speed_mps", state.get("bus", {}).get("longitudinal_speed_mps", 0.))
        return self._place(AgentState("ego", p.lane_id, p.s_m, max(0., finite_number(speed, "ego speed"))))

    def _limit(self, a):
        return self.max_lat_accel_mps2 or _PROFILES[a.kind][4]

    def plan_shift(self, a, target):
        # Use a distance polynomial so a stopped vehicle cannot slide sideways.
        # Straight parallel stretches admit an exact constant station offset.
        foot = self.graph.project((a.x_m, a.y_m, a.z_m), lane_ids=[target])
        if foot is None or abs(foot.lateral_m) < a.width_m:
            return None
        d, v = abs(foot.lateral_m), max(4., a.speed_mps)
        lat = self._limit(a)
        # |y_tt| <= max|y_ss| v² + max|y_s| max|s_tt|. Solve for distance.
        linear = _SLOPE * d * max(a.idm.b_emerg_mps2, a.idm.a_max_mps2)
        distance = max((linear + math.sqrt(linear**2 + 4 * lat * _BEND * d * v**2)) / (2 * lat),
                       math.sqrt(_BEND * d / self.max_curvature),
                       math.sqrt(_BEND * d * v / self.max_yaw_rate_rad_s))
        for name, start in ((a.lane_id, a.s_m), (target, foot.s_m)):
            if (start + distance > self.graph.lanes[name].length_m or
                    self.geometry[name].bend(start, start + distance) > 1e-8):
                return None
        if abs(math.remainder(foot.yaw_rad - a.yaw_rad, math.tau)) > 1e-6:
            return None
        if abs(foot.distance_m - d) > 1e-5:
            return None
        return _Change(target, a.s_m, foot.s_m - a.s_m, -foot.lateral_m, distance, v)

    def _advance(self, frame, a, dt):
        name, s, v, p = a.lane_id, a.s_m, a.speed_mps, a.idm
        move = self.changes.get(a.id)
        drive = frame.drive(a)
        cap = math.inf
        if move:
            target = frame.drive(frame.rows[move.target][a.id])
            # Once clear, the original leader no longer constrains passing.
            if move.clear(a, s) or target.accel < drive.accel:
                drive = target
            cap = move.speed_cap
        lat = self._limit(a)
        bend = self.geometry[name].bend(s, s + v * dt + v**2 / (2 * p.b_comf_mps2) + 1.)
        if bend:
            cap = min(cap, math.sqrt(lat / bend), self.max_yaw_rate_rad_s / bend)
            if bend > self.max_curvature:
                cap = 0.
        accel = clamp_transition(v, dt, accel_mps2=min(drive.accel, (cap - v) / dt), idm=p,
                                 kind=a.kind).accel_mps2
        new_v = max(0., v + accel * dt)
        ds = (v + new_v) * dt / 2
        s += ds
        if move and s >= move.start + move.distance:
            name, s = move.target, s + move.offset
            del self.changes[a.id]
            self.cooldown[a.id] = self.mobil.cooldown_s
            move = None
        lane = self.graph.lanes[name]
        while s > lane.length_m:
            name = self.successor[name]
            if name is None:
                return None
            s -= lane.length_m
            lane = self.graph.lanes[name]
        y, angle = move.lateral(s) if move else (0., 0.)
        x, y_world, z, _ = self.graph.point_at(name, s, y)
        if move:
            tz = self.graph.point_at(move.target, s + move.offset)[2]
            z += (tz - z) * y / move.shift
        desired = self.geometry[name].yaw(s) + angle
        turn = math.remainder(desired - a.yaw_rad, math.tau)
        # Also constrain discrete yaw across seams and initially overspeed bends.
        bound = min(self.max_curvature * ds, self.max_yaw_rate_rad_s * dt,
                    lat * dt / max(v, new_v, 1e-12))
        applied = max(-bound, min(bound, turn))
        lateral = applied / dt * (v + new_v) / 2
        stats = self.diagnostics
        stats["clamps_count"] += int(accel != drive.accel or abs(turn - applied) > 1e-10)
        stats["max_lat_accel_mps2"] = max(stats["max_lat_accel_mps2"], abs(lateral))
        if math.isfinite(drive.ttc) and (stats["min_ttc_s"] is None or drive.ttc < stats["min_ttc_s"]):
            stats["min_ttc_s"] = drive.ttc
        return AgentState(a.id, name, s, new_v, a.kind, p, x, y_world, z, a.yaw_rad + applied,
                          accel, lateral, applied / dt, applied / ds if ds else 0.,
                          move.target if move else None, drive.leader, drive.gap)

    def _refill(self, ego):
        for key, seed in list(self.pending.items()):
            blockers = [a for a in self.states.values() if a.lane_id == seed.lane_id]
            if ego and ego.lane_id == seed.lane_id:
                blockers.append(ego)
            for uid, move in self.changes.items():
                if move.target == seed.lane_id:
                    a = self.states[uid]
                    blockers.append(replace(a, s_m=a.s_m + move.offset))
            speed = seed.speed_mps
            if blockers:
                b = min(blockers, key=lambda a: a.s_m - a.length_m / 2)
                space = b.s_m - (seed.length_m + b.length_m) / 2 - seed.idm.s0_m
                if space < 0:
                    continue
                speed = min(speed, b.speed_mps, space / seed.idm.T_s)
            self.states[key] = self._place(replace(seed, s_m=0., speed_mps=speed))
            self.diagnostics["respawned"] += 1
            del self.pending[key]

    def step(self, dt_s, *, ego_state=None, time_s=0.) -> dict[int | str, AgentState]:
        dt = _positive(dt_s, "dt_s")
        if finite_number(time_s, "time_s") < 0:
            raise RequestError("negative time")
        ego = self._ego(ego_state)
        frame = _Frame(self, ego, time_s)
        # Ordered reservations resolve simultaneous claims on the same gap.
        for a in self.states.values():
            move = frame.choose_lane(a)
            if move:
                self.changes[a.id] = move
                frame.reserve(a, move)
                self.diagnostics["lane_changes"] += 1
        self.cooldown = {k: t - dt for k, t in self.cooldown.items() if t > dt}
        result = {}
        for a in self.states.values():
            updated = self._advance(frame, a, dt)
            if updated is not None:
                result[a.id] = updated
            else:
                self.diagnostics["despawned"] += 1
                self.cooldown.pop(a.id, None)
                if self.respawn:
                    self.pending[a.id] = self.initial[a.id]
        self.states = result
        self.committed = {(key, name) for key, name in self.committed if key in result and
                          name in (result[key].lane_id, result[key].target_lane_id) and
                          frame.lights.get(self.graph.lanes[name].signal_group_id) in ("yellow", "red")}
        if self.pending:
            self._refill(ego)
        return self.states.copy()
