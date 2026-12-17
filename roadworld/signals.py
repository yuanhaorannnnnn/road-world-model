"""Clock-driven signal groups shared by observation, scoring and behavior."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

from .protocol import RequestError, choice, fields, finite_number

SCHEMA = "roadworld.signals.v1"
STATES = ("green", "yellow", "red", "off")
_PRIORITY = ("off", "green", "yellow", "red")


def _id(value):
    if not isinstance(value, str) or not value.strip():
        raise RequestError("expected a nonempty signal or stop line id")
    return value


def _phase(item):
    if isinstance(item, dict):
        fields(item, ("state", "duration_s"))
        state, duration = item.get("state"), item.get("duration_s")
    elif isinstance(item, (tuple, list)) and len(item) == 2:
        state, duration = item
    else:
        raise RequestError("expected a signal phase")
    duration = finite_number(duration, "duration_s")
    if duration <= 0:
        raise RequestError("duration_s must be positive")
    if not isinstance(state, str):
        raise RequestError("expected signal state")
    return choice(state, "state", STATES), duration


@dataclass(frozen=True)
class SignalGroup:
    id: str
    phases: tuple
    offset_s: float = 0.0

    def __post_init__(self):
        _id(self.id)
        if not isinstance(self.phases, (tuple, list)) or not self.phases:
            raise RequestError("expected nonempty phases")
        object.__setattr__(self, "phases", tuple(_phase(p) for p in self.phases))
        object.__setattr__(self, "offset_s", finite_number(self.offset_s, "offset_s"))

    @cached_property
    def _schedule(self):
        # Decimal clock boundaries such as 0.1 + 0.2 must switch at tick 0.3.
        end = Fraction(0)
        schedule = []
        for state, duration in self.phases:
            end += Fraction(str(duration))
            schedule.append((end, state))
        return schedule

    def _phase_at(self, clock):
        position = (clock + Fraction(str(self.offset_s))) % self._schedule[-1][0]
        end, state = next(p for p in self._schedule if position < p[0])
        return {"state": state, "remaining_s": float(end - position)}


def _clock(time_s):
    t = finite_number(time_s, "time_s")
    if t < 0:
        raise RequestError("negative signal time")
    return Fraction(str(t))


class SignalController:
    def __init__(self, groups, stop_lines=None):
        if not isinstance(groups, (tuple, list)):
            raise RequestError("expected signal groups")
        self.groups = {}
        for group in groups:
            if not isinstance(group, SignalGroup) or group.id in self.groups:
                raise RequestError("invalid or duplicate signal group")
            self.groups[group.id] = group
        self.stop_lines = {}
        if stop_lines is not None:
            if not isinstance(stop_lines, dict):
                raise RequestError("expected stop_lines mapping")
            for line, ids in stop_lines.items():
                if not isinstance(ids, (list, tuple)) or any(_id(i) not in self.groups for i in ids):
                    raise RequestError("invalid stop line group references")
                self.stop_lines[_id(line)] = tuple(ids)

    def state_at(self, group_id, time_s):
        if _id(group_id) not in self.groups:
            raise RequestError("unknown signal group")
        return self.groups[group_id]._phase_at(_clock(time_s))["state"]

    def snapshot(self, time_s):
        clock = _clock(time_s)
        return {k: group._phase_at(clock) for k, group in self.groups.items()}

    def stop_line_state(self, stop_line_id, time_s):
        clock = _clock(time_s)
        states = (self.groups[k]._phase_at(clock)["state"] for k in self.stop_lines.get(_id(stop_line_id), ()))
        return max(states, key=_PRIORITY.index, default="off")

    def to_document(self):
        return dict(schema=SCHEMA, groups=[
            dict(id=g.id, offset_s=g.offset_s, phases=[dict(state=s, duration_s=d) for s, d in g.phases])
            for g in self.groups.values()
        ], stop_lines={k: list(v) for k, v in self.stop_lines.items()})

    @classmethod
    def from_document(cls, raw):
        fields(raw, ("schema", "groups", "stop_lines"))
        if raw.get("schema") != SCHEMA or not isinstance(raw.get("groups"), list):
            raise RequestError("expected " + SCHEMA)
        groups = []
        for item in raw["groups"]:
            fields(item, ("id", "phases", "offset_s"))
            groups.append(SignalGroup(item.get("id"), item.get("phases"), item.get("offset_s", 0.0)))
        if not isinstance(raw.get("stop_lines", {}), dict):
            raise RequestError("expected stop_lines mapping")
        return cls(groups, raw.get("stop_lines"))
