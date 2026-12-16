"""Measurements from the exported time series, including censored runs."""

from math import dist
from .future_inputs import digest
from .runtime import PHYSICS_MS

RAN = ("completed", "interrupted")
UNRUN = ("unsupported", "unreached", "failed")


def stamp(sample):
    return round(sample["t"] * 1000)


def difference(left, right):
    """Only compare simultaneous samples. A shorter trajectory has no future."""
    end = min(len(left), len(right)) - 1
    first = next(
        (
            stamp(a)
            for a, b in zip(left, right)
            if a["ego"] != b["ego"]
            or a["speed"] != b["speed"]
            or any(actor["pose"] != b["actors"][key]["pose"] for key, actor in a["actors"].items())
        ),
        None,
    )
    return dict(
        common_ms=end * PHYSICS_MS,
        first_difference_ms=first,
        separation_m=dist(left[end]["ego"][:2], right[end]["ego"][:2]),
        speed_difference_mps=right[end]["speed"] - left[end]["speed"],
    )


def measure(data, reference=None):
    if data["status"] not in RAN:
        return dict(status=data["status"], reason=data["reason"])
    frames = data["frames"]
    events = data["brief"]["events"]
    order = [e for e in events if e["type"] == "cutin_trigger"]
    actions = [
        {k: row[k] for k in ("actor_id", "event", "action", "status", "started_s", "observed_until_s") if k in row}
        for row in data["brief"].get("actions", [])
    ]
    impacts = [e for e in events if e["type"] == "chassis_collision"]
    overlaps = [e for e in events if e["type"] == "kinematic_overlap"]
    near = min(
        (
            (dist(f["ego"][:2], a["pose"][:2]), stamp(f), int(k))
            for f in frames
            for k, a in f["actors"].items()
        ),
        default=(None, None, None),
    )
    braking = next((stamp(f) for f in frames if f["brake"] > 0), None)
    return dict(
        status=data["status"],
        stop=data["brief"]["stop"],
        end_ms=stamp(frames[-1]),
        triggers=[dict(id=e["actor_id"], ms=round(e["time_s"] * 1000)) for e in order],
        **({"actions": actions} if actions else {}),
        contact_count=len(impacts),
        overlap_count=len(overlaps),
        first_contact_ms=round(impacts[0]["time_s"] * 1000) if impacts else None,
        centre_m=near[0],
        nearest_ms=near[1],
        nearest_id=near[2],
        brake_sample_ms=braking,
        travel_m=sum(dist(a["ego"][:2], b["ego"][:2]) for a, b in zip(frames, frames[1:])),
        last_speed_mps=frames[-1]["speed"],
        scan_count=len(data["scans"]),
        delivered_count=sum(1 for s in data["scans"] if not s.get("withheld")),
        command_ms=data["action"]["command_ms"],
        effective_ms=data["proof"]["effective_ms"] if data["proof"] else None,
        **(difference(reference["frames"], frames) if reference else {}),
    )


def summarize(job, data, reference=None):
    return dict(
        row=job["row"],
        column=job["column"],
        pass_index=job["pass_index"],
        evidence_sha256=digest(data),
        **measure(data, reference),
    )


def results(spec, records):
    """Per layout and condition. Keep failure repeats out of trajectory counts."""
    grouped = {}
    for record in records:
        grouped.setdefault((record["row"], record["column"]), []).append(record)
    cells = []
    counts = dict.fromkeys((*RAN, *UNRUN), 0)
    for rows in grouped.values():
        first = rows[0]
        complete = len(rows) == spec["repeats"]
        ran = all(row["status"] in RAN for row in rows)
        different = len({r["evidence_sha256"] for r in rows}) > 1
        match = False if different else (True if complete and ran and len(rows) > 1 else None)
        cells.append({**first, "passes": len(rows), "repeat_match": match})
        counts[first["status"]] += 1
    return dict(
        cells=cells,
        counts=counts,
        finished=len(records),
        repeated=sum(c["repeat_match"] is True for c in cells),
        mismatches=sum(c["repeat_match"] is False for c in cells),
    )


def range_pair(observed, withheld):
    """Find the first different decision and physical response under a matched mask."""
    left, right = observed, withheld
    if any(d["status"] not in RAN for d in (left, right)):
        return None
    if left["action"] != {"policy": "scan", "at_ms": 0, "command_ms": 0} or right["action"] != {
        "policy": "withheld",
        "at_ms": 0,
        "command_ms": 0,
    }:
        raise ValueError("inconsistent scan comparison")
    decisions = zip(left["scans"], right["scans"])
    differing = next(((a, b) for a, b in decisions if a["command"] != b["command"]), None)
    scan = differing[0] if differing else None
    diff = difference(left["frames"], right["frames"])
    stamp_ms = scan["decision_ms"] if scan else diff["common_ms"]
    a, b = ([s for s in d["scans"] if s["decision_ms"] <= stamp_ms] for d in (left, right))
    same = (
        bool(a)
        and len(a) == len(b)
        and all(
            u["input_sha256"] == v["geometry_sha256"] and u["decision_ms"] == v["decision_ms"]
            for u, v in zip(a, b)
        )
    )
    contact = next(
        (round(e["time_s"] * 1000) for e in left["brief"]["events"] if e["type"] == "chassis_collision"), None
    )
    effect = (
        next(
            (
                c["effective_time_s"]
                for c in left["commands"]
                if round(c["generated_time_s"] * 1000) == stamp_ms
            ),
            None,
        )
        if scan
        else None
    )
    motion = diff["first_difference_ms"]
    direct = bool(scan and same and (motion is None or motion > stamp_ms))
    return dict(
        geometry_matched=same,
        matched_decisions=len(a) if same else None,
        paired_decision=direct,
        changed_decision_ms=scan["decision_ms"] if scan else None,
        sample_end_ms=scan["sample_end_ms"] if scan else None,
        delivery_ms=scan["delivery_ms"] if scan else None,
        nearest_x_m=scan["nearest_m"] if scan else None,
        control=scan["command"] if scan else None,
        blind_control=differing[1]["command"] if differing else None,
        applied_ms=round(effect * 1000) if effect is not None else None,
        first_contact_ms=contact,
        **diff,
    )


def mask_columns(plan, spec):
    if not plan["scan"]:
        return None
    # An authored variant may already supply either start-at-zero condition.
    return tuple(
        next(
            i
            for i, v in enumerate(spec["conditions"])
            if v["action"]["policy"] == k and v["action"]["at_ms"] == 0
        )
        for k in ("scan", "withheld")
    )


def paired(plan, spec, job, data, read):
    columns = mask_columns(plan, spec)
    if columns is None or job["column"] != max(columns):
        return None
    other = read(min(columns))
    return range_pair(other, data) if columns[0] < columns[1] else range_pair(data, other)
