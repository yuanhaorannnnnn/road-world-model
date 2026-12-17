"""World-coordinate traffic plans. All agents read the same completed physics step.

The ego is a dynamic PhysX vehicle. Other vehicles are kinematic boxes, with
their own dimensions, sensor instances, and optional reaction to a leader.
"""

from bisect import bisect_right
from itertools import combinations
from math import cos, hypot, pi, remainder, sin, tau
import re

from .protocol import MAX_SCENARIO_DURATION_S, RequestError, choice, fields, number
from .maneuver import longitudinal, next_target
from .scenarios import ScenarioActor
from . import traffic_events, traffic_motion

SCHEMA = "roadworld.traffic.v1"
LIMIT = 12
EGO_ID = 2
EGO_SIZE = (4.5, 1.72, 1.32)
STYLES = {
    "compact": [3.84, 1.74, 1.43],
    "saloon": [4.3, 1.76, 1.34],
    "estate": [4.82, 1.94, 1.7],
    "van": [5.2, 2.04, 2.12],
}
BEHAVIORS = ("cruise", "yield", "keys", "parked", "merge", "sequence", "idm")
POSE = ("x_m", "y_m", "yaw_rad")


def _label(value):
    if not isinstance(value, str) or not value.isprintable() or not 1 <= len(value.strip()) <= 64:
        raise RequestError("名称需要 1 到 64 个可显示字符。")
    return value.strip()


def pose(d):
    fields(d, POSE)
    return {
        k: number(d.get(k), k, -pi if k == "yaw_rad" else -1.0e4, pi if k == "yaw_rad" else 1.0e4)
        for k in POSE
    }


def size(d):
    if not isinstance(d, list) or len(d) != 3:
        raise RequestError("车辆外形需要长、宽、高三项米制尺寸。")
    return [number(v, "size_m", lo, hi) for v, (lo, hi) in zip(d, ((2.0, 10.0), (1.0, 3.5), (1.0, 4.5)))]


def entry(d, duration):
    fields(
        d,
        (
            "id",
            "name",
            "pose",
            "behavior",
            "speed_mps",
            "headway_s",
            "initial_mps",
            "gap_m",
            "paint",
            "size_m",
            "keys",
            "source",
            "model",
            "appearance",
            "trigger_m",
            "change_s",
            "events",
            "path",
        ),
    )
    key = d.get("id")
    if type(key) is not int or not 1 <= key <= 65535 or key == EGO_ID:
        raise RequestError("车辆标识需要正整数，2 为物理自车保留。")
    paint = d.get("paint", "#466b7f")
    if not isinstance(paint, str) or not re.fullmatch("#[a-fA-F0-9]{6}", paint):
        raise RequestError("请选择六位十六进制车漆色。")
    policy = choice(d.get("behavior", "cruise"), "behavior", BEHAVIORS)
    speed = number(d.get("speed_mps", 3.0), "speed_mps", 0, 45)
    dimensions = size(d.get("size_m", STYLES["saloon"]))
    default_model = next((k for k, v in STYLES.items() if v == dimensions), "saloon")
    item = dict(
        id=key,
        name=_label(d.get("name", f"车辆 {key}")),
        pose=pose(d.get("pose")),
        behavior=policy,
        speed_mps=0.0 if policy == "parked" else speed,
        headway_s=number(d.get("headway_s", 1.4), "headway_s", 0.3, 6),
        gap_m=number(d.get("gap_m", 2.0), "gap_m", 0.2, 15),
        paint=paint.lower(),
        size_m=dimensions,
        model=choice(d.get("model", default_model), "model", tuple(STYLES)),
        keys=[],
    )
    keys = d.get("keys", [])
    if policy == "sequence":
        if keys:
            raise RequestError("事件序列和轨迹关键帧不能同时驱动同一辆车。")
        item["events"] = traffic_events.normalize(d.get("events"), duration, key, speed, item["name"])
    elif "events" in d:
        raise RequestError("为车辆选择「事件序列」后再设置事件。")
    if policy == "idm" and not speed:
        raise RequestError("IDM 期望速度必须大于零，请用初始速度指定静止起步。")
    if policy == "idm" and keys:
        raise RequestError("IDM 和轨迹关键帧不能同时驱动同一辆车。")
    if "path" in d:
        item["path"] = choice(d["path"], "path", ("route",))
        if policy not in ("cruise", "sequence", "idm") or keys:
            raise RequestError("仅匀速、调速序列或 IDM 可以沿参考轨迹行驶。")
        if any(e["action"]["kind"] != "speed" for e in item.get("events", ())):
            raise RequestError("沿参考轨迹行驶不支持横移，请改用调速事件或关闭沿轨迹行驶。")
    if policy == "merge":
        item.update(
            trigger_m=number(d.get("trigger_m"), "trigger_m", 0.5, 100),
            change_s=number(d.get("change_s"), "change_s", 0.5, 15),
        )
        if not speed or item["change_s"] >= duration:
            raise RequestError("切入车辆需向前运动，切入用时须短于场景时长。")
    elif "trigger_m" in d or "change_s" in d:
        raise RequestError("只有条件切入车辆需要触发距离和切入时间。")
    if "appearance" in d:
        key = d["appearance"]
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
            raise RequestError("需要已登记的车辆外观摘要。")
        item["appearance"] = key
    if "initial_mps" in d:
        if policy not in ("yield", "idm"):
            raise RequestError("初始速度仅适用于跟驰车辆。")
        item["initial_mps"] = number(d["initial_mps"], "initial_mps", 0, 45)
    if not isinstance(keys, list) or len(keys) > 640:
        raise RequestError("关键帧列表过长。")
    if policy == "keys" and len(keys) < 2:
        raise RequestError("轨迹至少需要起点和终点。")
    for frame in keys:
        fields(frame, (*POSE, "time_s"))
        t = number(frame.get("time_s"), "time_s", 0, MAX_SCENARIO_DURATION_S)
        sample = dict(time_s=t, **pose({k: frame.get(k) for k in POSE}))
        if not item["keys"]:
            if t != 0 or any(sample[k] != item["pose"][k] for k in POSE):
                raise RequestError("第一关键帧必须是 0 秒的车辆起点。")
        else:
            previous = item["keys"][-1]
            dt = t - previous["time_s"]
            if dt < 0.009999:
                raise RequestError("关键帧必须按时间递增，相邻至少 10 ms。")
            distance = hypot(sample["x_m"] - previous["x_m"], sample["y_m"] - previous["y_m"])
            if distance > dt * 55:
                raise RequestError("轨迹相邻点间跳变过大，请核对位置和时间。")
        item["keys"].append(sample)
    if policy == "keys" and item["keys"][-1]["time_s"] + 1.0e-7 < duration:
        raise RequestError("轨迹没有覆盖整段实验。请补充关键帧或缩短时长。")
    if "source" in d:
        source = d["source"]
        fields(source, ("track", "sha256", "edited"))
        if (
            not isinstance(source.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", source["sha256"])
            or type(source.get("edited", False)) is not bool
        ):
            raise RequestError("来源轨迹摘要不完整。")
        item["source"] = dict(
            track=_label(source.get("track")), sha256=source["sha256"], edited=source.get("edited", False)
        )
    return item


def relative(ego, point):
    yaw = ego["yaw_rad"]
    dx = point["x_m"] - ego["x_m"]
    dy = point["y_m"] - ego["y_m"]
    return dx * cos(yaw) + dy * sin(yaw), dy * cos(yaw) - dx * sin(yaw)


def alternatives(rows, duration):
    from .future_inputs import intervention

    if not isinstance(rows, list) or len(rows) > 6:
        raise RequestError("每份多车计划最多预设六个独立对照。")
    results = []
    for row in rows:
        fields(row, ("name", "action"))
        name = _label(row.get("name"))
        if len(name) > 52:
            raise RequestError("对照名称不能超过 52 字。")
        action = intervention(row.get("action"))
        command = action.pop("command_ms")
        if command >= round(duration * 1000):
            raise RequestError("对照指令的控制周期已经超出场景时长。")
        if command + action.get("hold_ms", 0) > round(duration * 1000):
            raise RequestError("请缩短对照动作或延长场景。")
        if any(action == v["action"] or name == v["name"] for v in results):
            raise RequestError("对照名称或操作重复。")
        results.append(dict(name=name, action=action))
    return results


def document(raw):
    fields(raw, ("schema", "name", "duration_s", "ego", "actors", "variants"))
    if raw.get("schema") != SCHEMA:
        raise RequestError("请使用当前交通场景格式。")
    duration = number(raw.get("duration_s"), "duration_s", 0.1, MAX_SCENARIO_DURATION_S)
    if abs(duration * 100 - round(duration * 100)) > 1.0e-6:
        raise RequestError("场景时长需要落在 10 ms 物理采样点上。")
    actors = raw.get("actors")
    if not isinstance(actors, list) or len(actors) > LIMIT:
        raise RequestError("每段场景最多布置 12 辆交通车。")
    cast = sorted((entry(item, duration) for item in actors), key=lambda b: b["id"])
    if len({item["id"] for item in cast}) != len(cast):
        raise RequestError("车辆标识重复。")
    traffic_events.references(cast, EGO_ID)
    ego = pose(raw.get("ego"))
    for a in cast:
        if a["behavior"] != "merge":
            continue
        distance, lateral = relative(ego, a["pose"])
        if abs(remainder(a["pose"]["yaw_rad"] - ego["yaw_rad"], tau)) > 1.0e-6:
            raise RequestError(a["name"] + " 的切入起点航向须与自车平行。")
        if distance <= a["trigger_m"] or abs(lateral) < 0.25:
            raise RequestError(a["name"] + " 的初始纵距应大于触发距离，且需有横向偏移。")
    variants = alternatives(raw.get("variants", []), duration)
    return dict(
        schema=SCHEMA,
        name=_label(raw.get("name", "多车实验")),
        duration_s=duration,
        ego=ego,
        actors=cast,
        **({"variants": variants} if variants else {}),
    )


def sample(keys, seconds):
    """Piecewise-linear centres and shortest-arc headings, never extrapolated."""
    if seconds < 0 or seconds > keys[-1]["time_s"] + 1.0e-7:
        raise ValueError("trajectory outside keyframe domain")
    j = min(len(keys) - 1, max(1, bisect_right(keys, seconds, key=lambda k: k["time_s"])))
    lo, hi = keys[j - 1], keys[j]
    dt = hi["time_s"] - lo["time_s"]
    u = min(1.0, (seconds - lo["time_s"]) / dt)
    dx, dy = hi["x_m"] - lo["x_m"], hi["y_m"] - lo["y_m"]
    yaw = remainder(lo["yaw_rad"] + u * remainder(hi["yaw_rad"] - lo["yaw_rad"], tau), tau)
    return lo["x_m"] + dx * u, lo["y_m"] + dy * u, yaw, hypot(dx, dy) / dt


def overlaps(a, b):
    # Separating axes of the two oriented plan-view rectangles.
    ax, ay, ar, al, aw = a
    bx, by, br, bl, bw = b
    delta = br - ar
    c, s = abs(cos(delta)), abs(sin(delta))
    for r, extent, other in (
        (ar, al, bl * c + bw * s),
        (ar + pi / 2, aw, bw * c + bl * s),
        (br, bl, al * c + aw * s),
        (br + pi / 2, bw, aw * c + al * s),
    ):
        projection = abs((ax - bx) * cos(r) + (ay - by) * sin(r))
        if 2 * projection >= extent + other:
            return False
    return True


def rectangle(pose, size):
    return (*(pose[k] for k in POSE), *size[:2])


def placement(doc, height_at, clearance, *, route=None):
    boxes = [("自车", rectangle(doc["ego"], EGO_SIZE))]
    all_boxes = {
        EGO_ID: boxes[0][1],
        **{spec["id"]: rectangle(spec["pose"], spec["size_m"]) for spec in doc["actors"]},
    }
    actors = []
    for spec in doc["actors"]:
        p = spec["pose"]
        x, y, yaw = (p[k] for k in POSE)
        z = height_at(x, y)
        if z is None:
            raise RequestError(f"{spec['name']} 中心在接触路面之外。", 422)
        boxes.append((spec["name"], rectangle(p, spec["size_m"])))
        half = tuple(value / 2 for value in spec["size_m"])
        speed = spec["speed_mps"] if spec["behavior"] != "keys" else sample(spec["keys"], 0)[3]
        if spec.get("path") == "route":
            traffic_motion.origin(spec, route)
        if spec["behavior"] == "idm":
            speed = spec.get("initial_mps", speed)
        if spec["behavior"] == "yield":
            speed = spec.get("initial_mps", _target(spec, all_boxes[spec["id"]], all_boxes)[0])
        actors.append(ScenarioActor(spec["id"], (x, y, z + half[2]), half, yaw, speed, spec.get("model", "saloon")))
    for (an, a), (bn, b) in combinations(boxes, 2):
        if overlaps(a, b):
            raise RequestError(f"{an} 和 {bn} 在起点重叠。", 422)
    x, y, yaw = (doc["ego"][k] for k in POSE)
    z = height_at(x, y)
    if z is None:
        raise RequestError("自车中心在接触路面之外。", 422)
    return ((x, y, z + clearance), yaw), tuple(actors)


def paint(spec):
    return tuple(bytes.fromhex(spec["paint"][1:]))


def _target(actor, box, others):
    x, y, yaw, length, width = box
    c, s = cos(yaw), sin(yaw)
    nearest = None
    for uid, (ox, oy, angle, other_length, other_width) in others.items():
        if uid == actor["id"] or cos(yaw - angle) < 0.5:
            continue
        ahead = (ox - x) * c + (oy - y) * s
        side = abs((oy - y) * c - (ox - x) * s)
        longitudinal = abs(cos(angle - yaw))
        lateral = abs(sin(angle - yaw))
        if ahead <= 0 or 2 * side > width + other_width * longitudinal + other_length * lateral:
            continue
        gap = ahead - (length + other_length * longitudinal + other_width * lateral) / 2
        if nearest is None or gap < nearest[0]:
            nearest = (gap, uid)
    target = actor["speed_mps"]
    leader = None
    if nearest:
        limited = max(0, (nearest[0] - actor["gap_m"]) / actor["headway_s"])
        if limited < target:
            target = limited
            leader = nearest[1]
    return target, leader, None if nearest is None else nearest[0]


def _following(actor, box, others, velocity, dt):
    target, leader, gap = _target(actor, box, others)
    speed = velocity + max(-4.5 * dt, min(2.2 * dt, target - velocity))
    return speed, leader, gap


class Traffic:
    def __init__(self, doc, actors, *, route=None):
        self.doc = doc
        self.specs = {a["id"]: a for a in doc["actors"]}
        self.velocity = {a.id: a.speed_mps for a in actors}
        self.leaders = dict.fromkeys(self.specs)
        self.clearances = dict.fromkeys(self.specs)
        self.overlap = set()
        self.paths = {
            key: traffic_motion.TravelPath(item, route)
            for key, item in self.specs.items()
            if item.get("path") == "route"
        }
        self.travel = dict.fromkeys(self.paths, 0.0)
        self.has_idm = any(item["behavior"] == "idm" for item in self.specs.values())
        self.programs = {
            key: traffic_events.Sequence(item, doc["ego"]["yaw_rad"])
            for key, item in self.specs.items()
            if item["behavior"] == "sequence"
        }
        self.merges = {
            k: dict(**spec, offset_m=relative(doc["ego"], spec["pose"])[1])
            for k, spec in self.specs.items()
            if spec["behavior"] == "merge"
        }
        self.started = {}
        self.finished = set()

    def snapshot(self, poses):
        return {
            key: {
                **p,
                "speed_mps": self.velocity[key],
                "leader": self.leaders[key],
                "gap_m": self.clearances[key],
            }
            for key, p in poses.items()
        }

    def step(self, s, dt):
        # Freeze all source poses before computing any policy's next target.
        boxes = {EGO_ID: (*s.vehicle["position"][:2], s.vehicle["yaw"], *EGO_SIZE[:2])}
        for key, p in s.actors.items():
            boxes[key] = (*p["position"][:2], p["yaw"], *self.specs[key]["size_m"][:2])
        goals = {}
        next_ms = s.elapsed_ms + round(dt * 1000)
        if self.paths:
            travel = {}
        if self.programs:
            pending, events = {}, []
        if self.has_idm:
            projections = {}
        if self.programs or self.has_idm:
            speeds = {**self.velocity, EGO_ID: s.vehicle["bus"]["longitudinal_speed_mps"]}
        for key, actor in self.specs.items():
            x, y, yaw, length, width = boxes[key]
            policy = actor["behavior"]
            previous = self.velocity[key]
            speed = previous
            leader = gap = None
            if policy == "idm":
                try:
                    speed, leader, gap, distance = traffic_motion.follow(
                        actor, boxes, speeds, dt, self.paths.get(key), projections=projections
                    )
                except traffic_motion.RouteExit as exc:
                    return self._reject(s, next_ms, key, exc.reason, **exc.detail)
                x += distance * cos(yaw)
                y += distance * sin(yaw)
            elif policy == "sequence":
                pending[key], (x, y, yaw, speed) = self.programs[key].propose(
                    s.elapsed_ms, next_ms, boxes, speeds, events
                )
            elif policy == "keys":
                x, y, yaw, speed = sample(actor["keys"], next_ms / 1000)
            elif policy == "merge":
                origin = self.doc["ego"]
                heading = origin["yaw_rad"]
                side = -(x - origin["x_m"]) * sin(heading) + (y - origin["y_m"]) * cos(heading)
                elapsed = (next_ms - self.started[key]) / 1000 if key in self.started else None
                dx, dy, yaw = next_target(side, heading, self.merges[key], elapsed, dt)
                x += dx
                y += dy
            else:
                if policy == "yield":
                    speed, leader, gap = _following(actor, boxes[key], boxes, previous, dt)
                distance = (speed + previous) * dt * 0.5
                x += distance * cos(yaw)
                y += distance * sin(yaw)
            if key in self.paths:
                if policy != "idm":
                    distance = (speed + previous) * dt * 0.5
                travel[key] = self.travel[key] + distance
                try:
                    x, y, yaw = self.paths[key].position(travel[key])
                except traffic_motion.RouteExit as exc:
                    return self._reject(s, next_ms, key, exc.reason, **exc.detail)
            z = s.engines.height_at(x, y)
            if z is None:
                return self._reject(
                    s, next_ms, key, "traffic_outside_contact_domain", unsupported_xy_m=[x, y]
                )
            goals[key] = ((x, y, z + actor["size_m"][2] / 2), yaw, speed, leader, gap)
        if self.paths:
            self.travel = travel
        if self.programs:
            self.programs = pending
            s.journal["events"].extend(events)
        for key, (p, yaw, speed, leader, gap) in goals.items():
            if self.leaders[key] != leader:
                kind = "yield_start" if leader is not None else "yield_release"
                if self.specs[key]["behavior"] == "idm":
                    kind = "idm_leader" if leader is not None else "idm_release"
                s.journal["events"].append(
                    dict(
                        type=kind,
                        actor_id=key,
                        leader_id=leader,
                        previous_id=self.leaders[key],
                        gap_m=gap,
                        time_s=s.elapsed_ms / 1000,
                    )
                )
            self.velocity[key], self.leaders[key], self.clearances[key] = speed, leader, gap
            s.physics.set_actor_target(key, p, yaw)
        if s.front_actor:
            s.actor_speed_mps = self.velocity[s.front_actor.id]

    @staticmethod
    def _reject(s, next_ms, key, reason, **detail):
        s.terminal = reason
        s.journal["events"].append(
            dict(type=reason, time_s=s.elapsed_ms / 1000, actor_id=key, query_time_s=next_ms / 1000, **detail)
        )

    def measure(self, s):
        for program in self.programs.values():
            program.finish(s.elapsed_ms, s.journal["events"])
        for key, spec in self.merges.items():
            gap = longitudinal(s.vehicle["position"], s.actors[key]["position"], self.doc["ego"]["yaw_rad"])
            if key not in self.started and gap < spec["trigger_m"]:
                self.started[key] = s.elapsed_ms
                if s.trigger_ms is None:
                    s.trigger_ms = s.elapsed_ms
                kind = "cutin_trigger"
            elif (
                key in self.started
                and key not in self.finished
                and s.elapsed_ms - self.started[key] >= spec["change_s"] * 1000 - 1.0e-7
            ):
                self.finished.add(key)
                kind = "cutin_complete"
            else:
                continue
            s.journal["events"].append(
                dict(type=kind, time_s=s.elapsed_ms / 1000, actor_id=key, projected_center_gap_m=gap)
            )
        boxes = {k: (*p["position"][:2], p["yaw"], *self.specs[k]["size_m"][:2]) for k, p in s.actors.items()}
        current = {pair for pair in combinations(boxes, 2) if overlaps(boxes[pair[0]], boxes[pair[1]])}
        for pair in sorted(current - self.overlap):
            s.journal["events"].append(
                dict(type="kinematic_overlap", actors=list(pair), time_s=s.elapsed_ms / 1000)
            )
        self.overlap = current
        if s.engines.height_at(*s.vehicle["position"][:2]) is None:
            s.terminal = "outside_contact_domain"
            s.journal["events"].append(dict(type=s.terminal, time_s=s.elapsed_ms / 1000))
        elif s.elapsed_ms >= round(self.doc["duration_s"] * 1000):
            s.terminal = "scenario_complete"


def default_plan(engines, *, duration=8.0):
    """Construct a numerical demonstration on available contact support only."""
    x, y, _ = engines.spawn
    yaw = engines.yaw
    c, s = cos(yaw), sin(yaw)
    ego = dict(x_m=x, y_m=y, yaw_rad=yaw)
    actors = []
    for key, name, candidates, speed, behavior, style, color in (
        (1, "前车", [(17.0, 0.0), (10.0, 0.0), (7.0, 0.0)], 3.5, "cruise", "estate", "#3f87ac"),
        (3, "后车", [(-8.0, 0.0), (-6.0, 0.0)], 6.0, "yield", "saloon", "#e89758"),
        (4, "邻车", [(10.0, -3.45), (10.0, 3.45)], 4.5, "cruise", "compact", "#6e948c"),
    ):
        for forward, left in candidates:
            u = x + forward * c - left * s
            v = y + forward * s + left * c
            if engines.height_at(u, v) is None:
                continue
            actors.append(
                dict(
                    id=key,
                    name=name,
                    behavior=behavior,
                    pose=dict(x_m=u, y_m=v, yaw_rad=yaw),
                    speed_mps=speed,
                    size_m=STYLES[style],
                    paint=color,
                )
            )
            break
    return document(dict(schema=SCHEMA, name="多车跟驰", duration_s=duration, ego=ego, actors=actors))


class ReactiveTraffic:
    """Fixed-cast bridge to Session's kinematic targets and participant sensors."""

    @staticmethod
    def actors(plan, scenario):
        if scenario not in ("straight", "solo", "traffic") or plan.respawn:
            raise RequestError("reactive sessions require a fixed cast and straight, solo or traffic")
        actors = []
        for a in plan.initial.values():
            if type(a.id) is not int or not 1 <= a.id <= 65535 or a.id == EGO_ID:
                raise RequestError("reactive session actor requires a uint16 id other than zero or ego")
            actors.append(ScenarioActor(a.id, (a.x_m, a.y_m, a.z_m + a.height_m / 2),
                                        tuple(v / 2 for v in a.size_m), a.yaw_rad, a.speed_mps))
        return tuple(actors)

    def __init__(self, plan, signals):
        self.sim = plan.from_document(plan.to_document())
        self.sim.signals = signals
        self.specs = {a.id: dict(id=a.id, kind=a.kind, size_m=list(a.size_m), paint="#466b7f", model="saloon")
                      for a in self.sim.states.values()}

    def snapshot(self, poses):
        return {key: dict(poses[key], speed_mps=a.speed_mps, leader=a.leader_id, gap_m=a.gap_m,
                          kind=a.kind, lane_id=a.lane_id, s_m=a.s_m)
                for key, a in self.sim.states.items()}

    def step(self, s, dt):
        states = self.sim.step(dt, ego_state=s.vehicle, time_s=s.elapsed_ms / 1000)
        # PhysX has no per-actor removal API. End before publishing a partial frame.
        if len(states) != len(self.specs):
            s.terminal = "scenario_complete"
            s.journal["events"].append(dict(type="reactive_exit", time_s=s.elapsed_ms / 1000,
                                            actors=sorted(self.specs.keys() - states.keys())))
            return
        for a in states.values():
            if s.engines.height_at(a.x_m, a.y_m) is None:
                return Traffic._reject(s, s.elapsed_ms + round(dt * 1000), a.id,
                                       "traffic_outside_contact_domain", unsupported_xy_m=[a.x_m, a.y_m])
        for a in states.values():
            s.physics.set_actor_target(a.id, (a.x_m, a.y_m, a.z_m + a.height_m / 2), a.yaw_rad)
        if s.front_actor:
            s.actor_speed_mps = states[s.front_actor.id].speed_mps

    def measure(self, s):
        if s.engines.height_at(*s.vehicle["position"][:2]) is None:
            s.terminal = "outside_contact_domain"
            s.journal["events"].append(dict(type=s.terminal, time_s=s.elapsed_ms / 1000))
