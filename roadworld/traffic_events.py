"""Ordered kinematic actions evaluated against one completed physics sample.

A group is a conjunction. At least one complete group must remain true for
the hold interval. An event fires once and owns the actor until completion.
"""

from copy import copy
from dataclasses import asdict, dataclass
from math import atan2, cos, hypot, pi, sin

from .protocol import RequestError, choice, fields, number

LIMIT = 8
MAX_GROUPS = 4
MAX_TERMS = 4
METRICS = ("clock", "elapsed", "speed", "range", "longitudinal")


def _seconds(value, limit, minimum=0.0):
    value = number(value, "seconds", minimum, limit)
    if abs(value * 100 - round(value * 100)) > 1.0e-7:
        raise RequestError("时间必须对齐到 0.01 秒的物理步。")
    return round(100 * value) / 100


def _condition(item, duration, actor_id):
    metric = choice(item.get("metric") if isinstance(item, dict) else None, "metric", METRICS)
    if metric in ("clock", "elapsed"):
        fields(item, ("metric", "value"))
        return dict(metric=metric, value=_seconds(item.get("value"), duration))
    fields(item, ("metric", "op", "value", "reference"))
    op = choice(item.get("op"), "op", ("lte", "gte"))
    ref = item.get("reference")
    if type(ref) is not int or not 1 <= ref <= 65535:
        raise RequestError("请选择一个有效的参考车辆。")
    if metric != "speed" and ref == actor_id:
        raise RequestError("车距条件不能把当前车辆与自身比较。")
    limits = {"speed": (-100.0, 100.0), "range": (0.0, 30000.0), "longitudinal": (-30000.0, 30000.0)}
    return dict(
        metric=metric, op=op, value=number(item.get("value"), "value", *limits[metric]), reference=ref
    )


def _event(item, duration, actor_id, speed):
    fields(item, ("when", "action", "hold_s"))
    groups = item.get("when")
    if not isinstance(groups, list) or not 1 <= len(groups) <= MAX_GROUPS:
        raise RequestError(f"请设置 1 到 {MAX_GROUPS} 个条件组。")
    conditions = []
    for group in groups:
        if not isinstance(group, list) or not 1 <= len(group) <= MAX_TERMS:
            raise RequestError(f"每组需要 1 到 {MAX_TERMS} 个条件。")
        conditions.append([_condition(term, duration, actor_id) for term in group])
    action = item.get("action")
    kind = choice(action.get("kind") if isinstance(action, dict) else None, "action", ("speed", "shift"))
    seconds = _seconds(action.get("duration_s"), duration, 0.01)
    if kind == "speed":
        fields(action, ("kind", "speed_mps", "duration_s"))
        goal = dict(
            kind=kind, duration_s=seconds, speed_mps=number(action.get("speed_mps"), "speed_mps", 0, 45)
        )
    else:
        fields(action, ("kind", "left_m", "duration_s"))
        left = number(action.get("left_m"), "left_m", -12, 12)
        if not left or not speed:
            raise RequestError("横移需要非零偏移和正的前进速度。可先设置加速事件。")
        if hypot(speed, left * pi / (2 * seconds)) > 55:
            raise RequestError("横移峰值速度超过轨迹上限，请延长动作。")
        goal = dict(kind=kind, duration_s=seconds, left_m=left)
    return dict(when=conditions, hold_s=_seconds(item.get("hold_s", 0.0), duration), action=goal)


def normalize(rows, duration, actor_id, initial_mps, name):
    if not isinstance(rows, list) or not 1 <= len(rows) <= LIMIT:
        raise RequestError(f"{name} 需要 1 到 {LIMIT} 个事件。")
    speed = initial_mps
    result = []
    for index, row in enumerate(rows, 1):
        try:
            item = _event(row, duration, actor_id, speed)
        except RequestError as exc:
            raise RequestError(f"{name} 的事件 {index} · {exc}") from exc
        result.append(item)
        speed = item["action"].get("speed_mps", speed)
    return result


def references(actors, ego_id):
    ids = {ego_id, *(item["id"] for item in actors)}
    for actor in actors:
        for i, event in enumerate(actor.get("events", ()), 1):
            for group in event["when"]:
                for term in group:
                    if "reference" in term and term["reference"] not in ids:
                        raise RequestError(f"{actor['name']} 的事件 {i} 引用了不存在的车辆 {term['reference']}。")


def read_condition(term, key, now, since, boxes, speeds, axis):
    metric = term["metric"]
    if metric == "clock":
        return now / 1000
    if metric == "elapsed":
        return (now - since) / 1000
    reference = term["reference"]
    if metric == "speed":
        return speeds[reference]
    dx = boxes[key][0] - boxes[reference][0]
    dy = boxes[key][1] - boxes[reference][1]
    return hypot(dx, dy) if metric == "range" else dx * axis[0] + dy * axis[1]


@dataclass(frozen=True)
class Started:
    time_ms: int
    origin: tuple
    speed: float


class Sequence:
    def __init__(self, spec, heading):
        self.actor = spec["id"]
        self.items = spec["events"]
        self.axis = (cos(heading), sin(heading))
        self.heading = spec["pose"]["yaw_rad"]
        self.cursor = 0
        self.previous = 0
        self.held = {}
        self.active = None

    def state(self):
        # Two cars with equal poses may have accumulated different hold intervals.
        return dict(
            next_event=self.cursor + 1,
            previous_ms=self.previous,
            held_ms={str(i): t for i, t in self.held.items()},
            active=asdict(self.active) if self.active else None,
        )

    def propose(self, now, next_ms, boxes, speeds, journal):
        # Publish timers and receipts only after every projected centre has support.
        trial = self
        if self.active is None and self.cursor < len(self.items):
            trial = copy(self)
            trial.held = self.held.copy()
        return trial, trial._target(now, next_ms, boxes, speeds, journal)

    def _match(self, item, now, boxes, speeds):
        hold_ms = round(item["hold_s"] * 1000)
        for idx, terms in enumerate(item["when"], 1):
            values = [
                read_condition(t, self.actor, now, self.previous, boxes, speeds, self.axis) for t in terms
            ]
            good = all(
                (v <= t["value"] if t.get("op") == "lte" else v >= t["value"])
                for t, v in zip(terms, values, strict=True)
            )
            if not good:
                self.held.pop(idx, None)
                continue
            since = self.held.setdefault(idx, now)
            if now - since >= hold_ms:
                return dict(group=idx, values=values, held_from_s=since / 1000)
        return None

    def _receipt(self, kind, now, **details):
        return dict(
            type=kind,
            actor_id=self.actor,
            event=self.cursor + 1,
            time_s=now / 1000,
            action=self.items[self.cursor]["action"]["kind"],
            **details,
        )

    def _target(self, now, next_ms, boxes, speeds, journal):
        x, y = boxes[self.actor][:2]
        speed = speeds[self.actor]
        if self.active is None and self.cursor < len(self.items):
            found = self._match(self.items[self.cursor], now, boxes, speeds)
            if found is not None:
                self.active = Started(now, (x, y), speed)
                journal.append(self._receipt("action_trigger", now, **found))
        start = self.active
        c, s = cos(self.heading), sin(self.heading)
        if start is None:
            step = (next_ms - now) * 0.001 * speed
            return x + c * step, y + s * step, self.heading, speed
        action = self.items[self.cursor]["action"]
        delta_ms = next_ms - start.time_ms
        duration = round(action["duration_s"] * 1000)
        ratio = min(1.0, delta_ms / duration)
        seconds = delta_ms / 1000
        yaw = self.heading
        if action["kind"] == "speed":
            target = action["speed_mps"]
            speed = target if ratio == 1 else start.speed + (target - start.speed) * ratio
            forward = seconds * (start.speed + speed) * 0.5
            lateral = 0.0
        else:
            left = action["left_m"]
            forward = start.speed * seconds
            lateral = left * 0.5 * (1.0 - cos(pi * ratio))
            across = 0.0 if ratio == 1 else left * 0.5 * pi * sin(pi * ratio) / action["duration_s"]
            yaw += atan2(across, start.speed)
            speed = hypot(across, start.speed)
        u, v = start.origin
        return u + c * forward - s * lateral, v + s * forward + c * lateral, yaw, speed

    def finish(self, now, journal):
        if self.active is None:
            return
        action = self.items[self.cursor]["action"]
        if now - self.active.time_ms < round(action["duration_s"] * 1000):
            return
        journal.append(self._receipt("action_complete", now, started_s=self.active.time_ms / 1000))
        self.active = None
        self.previous = now
        self.cursor += 1
        self.held.clear()
