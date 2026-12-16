"""Rebuild ordered actions from retained samples without executing an actor policy.

Evidence is about these observations and commands. It is not a test of the
accuracy of the road, an unobserved trajectory or what another driver would do.
"""

from math import cos, hypot, sin

from .future_inputs import digest
from .traffic import EGO_ID


def _observed(term, frame, key, index, origin, axis):
    metric = term["metric"]
    if metric == "clock":
        return frame["t"]
    if metric == "elapsed":
        return (index - origin) / 100
    other = frame if term["reference"] == EGO_ID else frame["actors"][str(term["reference"])]
    if metric == "speed":
        return other["speed"]
    point = other["ego"] if other is frame else other["pose"]
    pose = frame["actors"][key]["pose"]
    dx, dy = pose[0] - point[0], pose[1] - point[1]
    if metric == "longitudinal":
        return dx * axis[0] + dy * axis[1]
    return hypot(dx, dy)


def _observe(frames, spec, first, key, axis):
    # The last sample has no committed successor. A condition that
    # first becomes true there has not yet caused an action.
    groups = spec["when"]
    windows = [dict(minimum=[], maximum=[], longest_s=None) for group in groups]
    streaks = [0] * len(groups)
    needed = round(spec["hold_s"] * 100) + 1
    count = 0
    for i in range(first, len(frames) - 1):
        count += 1
        hit = None
        for j, group in enumerate(groups):
            values = [_observed(t, frames[i], key, i, first, axis) for t in group]
            w = windows[j]
            for label, choose in (("minimum", min), ("maximum", max)):
                prev = w[label] or values
                w[label] = [choose(x, y) for x, y in zip(prev, values, strict=True)]
            if any(
                v > t["value"] if t.get("op") == "lte" else v < t["value"]
                for v, t in zip(values, group, strict=True)
            ):
                streaks[j] = 0
                continue
            streaks[j] += 1
            w["longest_s"] = max(w["longest_s"] or 0, (streaks[j] - 1) / 100)
            if hit is None and streaks[j] >= needed:
                hit = dict(group=j + 1, held_from_s=(i + 1 - streaks[j]) / 100, values=values)
        if hit is not None:
            return i, count, windows, hit
    return None, count, windows, None


def _motion(a, b, key, yaw):
    u = a["actors"][key]
    v = b["actors"][key]
    x = v["pose"][0] - u["pose"][0]
    y = v["pose"][1] - u["pose"][1]
    return dict(
        from_mps=u["speed"],
        to_mps=v["speed"],
        forward_m=x * cos(yaw) + y * sin(yaw),
        left_m=y * cos(yaw) - x * sin(yaw),
    )


def _sequence(actor, frames, axis, expected):
    first = 0
    key = str(actor["id"])
    for n, item in enumerate(actor["events"], 1):
        action = item["action"]
        info = dict(actor_id=actor["id"], event=n, action=action["kind"])
        if first is None:
            yield dict(**info, status="blocked", samples=0)
            continue
        start, count, windows, hit = _observe(frames, item, first, key, axis)
        row = dict(**info, samples=count, eligible_s=first / 100, groups=windows)
        if start is None:
            yield dict(**row, status="untriggered" if count else "unobserved")
            first = None
            continue
        begin = start / 100
        expected.append(dict(**info, type="action_trigger", time_s=begin, **hit))
        end = start + round(action["duration_s"] * 100)
        last = min(end, len(frames) - 1)
        row.update(
            started_s=begin,
            observed_until_s=last / 100,
            group=hit["group"],
            **_motion(frames[start], frames[last], key, actor["pose"]["yaw_rad"]),
        )
        if last == end:
            expected.append(dict(**info, type="action_complete", time_s=end / 100, started_s=begin))
            yield dict(**row, status="completed")
            first = end
        else:
            yield dict(**row, status="interrupted")
            first = None


def review(traffic, frames, events):
    """Derive first matches and check original receipts including sampled values."""
    actual = [e for e in events if e["type"] in ("action_trigger", "action_complete")]
    programs = [a for a in traffic["actors"] if a["behavior"] == "sequence"]
    if not programs and not actual:
        return []
    if not frames or any(f["t"] != i / 100 for i, f in enumerate(frames)):
        raise ValueError("incomplete 10 ms traffic sample history")
    yaw = traffic["ego"]["yaw_rad"]
    axis = (cos(yaw), sin(yaw))
    expected = []
    rows = [r for a in programs for r in _sequence(a, frames, axis, expected)]
    expected.sort(key=lambda e: (e["time_s"], e["type"] != "action_complete", e["actor_id"]))
    if digest(expected) != digest(actual):
        raise ValueError("event receipts differ from observed traffic samples")
    return rows
