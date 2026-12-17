"""Deterministic closed-loop trials and first differences on the simulator clock."""
from base64 import b64encode
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from itertools import combinations, product
import logging
import math
from pathlib import Path
import re

from PIL import Image

from . import traffic
from .maneuver import maneuver_document
from .policy_check import encode, digest, supply
from .protocol import MAX_SCENARIO_DURATION_S, RequestError, choice, fields, normalize_navigation, number
from .runtime import ACTUATOR_DELAY_MS, CAMERA_PERIOD_MS, CONTROL_MS, PHYSICS_MS, TRACE_WINDOW_S, Session
from .scenarios import SCENARIOS
from .scene import file_sha256
from .synthesize import _open
from .physics import library_path

SCHEMA = "roadworld.eval-matrix.v1"
STATES = ("completed", "interrupted", "unsupported")
PEDALS = ("steering_rad", "throttle", "brake")


def counts(cells):
    return {s: sum(c["status"] == s for c in cells) for s in STATES}


def maneuver(s):
    if s["scenario"] != "cutin":
        if "maneuver" in s:
            raise RequestError("maneuver requires cutin")
        return None, None
    data = s.get("maneuver", {})
    if not isinstance(data, dict) or "path" in data:
        raise RequestError("set path at scenario level")
    data = dict(data)
    trigger = None
    if "trigger_s" in data:
        t = number(data.pop("trigger_s"), "trigger_s", 0.01, s["duration_s"])
        if abs(t * 1000 - round(t * 100) * 10) > 1e-7 or "trigger_m" in data:
            raise RequestError("choose a 10 ms trigger_s or a distance trigger_m")
        trigger = round(t * 1000)
        data["trigger_m"] = 2  # inactive in time-triggered trials
    # A short trial may end before the full maneuver does.
    data.setdefault("duration_s", max(14, s["duration_s"]))
    doc = maneuver_document(dict(data, path=s.get("path", "heading")))
    if doc["duration_s"] < s["duration_s"]:
        raise RequestError("maneuver ends before trial horizon")
    return doc, trigger


def grid(spec):
    fields(spec, ("schema", "worlds", "models", "scenarios", "width", "lidar_steps", "lidar_mode"))
    choice(spec.get("lidar_mode", "geometric"), "lidar_mode", ("geometric", "physical"))
    if spec.get("schema") != SCHEMA:
        raise RequestError("expected " + SCHEMA)
    for key, lo, hi in (("width", 96, 1920), ("lidar_steps", 8, 720)):
        if key in spec and (type(spec[key]) is not int or not lo <= spec[key] <= hi):
            raise RequestError("invalid " + key)
    for axis, pin in (("worlds", "version"), ("models", "sha256"), ("scenarios", None)):
        rows = spec.get(axis)
        if not isinstance(rows, list) or not 1 <= len(rows) <= 128:
            raise RequestError("expected nonempty " + axis)
        seen = set()
        for row in rows:
            fields(
                row,
                ("id", pin)
                if pin
                else ("id", "scenario", "path", "offset_m", "maneuver", "traffic", "world_id", "world_version",
                      "duration_s", "initial_speed_mps", "navigation"),
            )
            key = row.get("id")
            if not isinstance(key, str) or not re.fullmatch(r"[\w.-]{1,96}", key) or key in seen:
                raise RequestError("invalid or duplicate " + axis + " id")
            seen.add(key)
            if pin:
                if not isinstance(row.get(pin), str) or not re.fullmatch("[0-9a-f]{64}", row[pin]):
                    raise RequestError("missing or invalid " + pin)
                continue
            choice(row.get("scenario"), "scenario", (*SCENARIOS, "cutin", "traffic"))
            if row["scenario"] == "traffic":
                tdoc = traffic.document(row.get("traffic"))
                if tdoc.get("variants"):
                    raise RequestError("select one traffic variant before evaluation")
            elif "traffic" in row:
                raise RequestError("traffic requires scenario=traffic")
            choice(row.get("path", "heading"), "path", ("route", "heading"))
            number(row.get("offset_m", 0), "offset_m", -12, 12)
            number(row.get("initial_speed_mps", 0), "initial_speed_mps", 0, 40)
            normalize_navigation(row.get("navigation"))
            t = number(row.get("duration_s"), "duration_s", 0.1, MAX_SCENARIO_DURATION_S)
            if abs(t * 1000 - round(t * 1000 / CONTROL_MS) * CONTROL_MS) > 1e-7:
                raise RequestError("duration must be a multiple of 50 ms")
            maneuver(row)
    n, m, k = map(len, (spec["worlds"], spec["scenarios"], spec["models"]))
    if n * m * k > 128 or n * m * k * (m + k - 2) > 1024:
        raise RequestError("matrix too large", 413)
    return list(product(spec["worlds"], spec["scenarios"], spec["models"]))


def bindings(spec, catalog, hub):
    rows = grid(spec)
    models = {entry["id"]: entry for entry in hub.list()}
    for w, _, m in rows:
        if w["id"] not in catalog or catalog[w["id"]].version != w["version"]:
            raise RequestError("unknown world or version mismatch", 409)
        if models.get(m["id"], {}).get("sha256") != m["sha256"]:
            raise RequestError("unknown model or version mismatch", 409)
    return rows


def _receipt(packet):
    camera = packet["camera"]
    with Image.open(BytesIO(camera["jpeg"]), formats=["JPEG"]) as im:
        im.thumbnail((320, 192))
        out = BytesIO()
        im.save(out, "JPEG", quality=88)
    scan = packet["lidar"]
    return dict(
        time_s=packet["time_s"],
        camera=digest(camera["jpeg"]),
        stamp=camera["stamp"],
        lidar=digest(encode(scan)) if scan else None,
        lidar_sequence=scan["sequence"] if scan else None,
        lidar_start_s=scan["sample_start_s"] if scan else None,
        lidar_delivery_s=scan["delivery_time_s"] if scan else None,
        bus=packet["vehicle"]["bus"],
        **{k: deepcopy(packet[k]) for k in ("navigation", "signals") if k in packet},
        jpeg_base64=b64encode(out.getvalue()).decode(),
    )


def _sample(session):
    ego = session.vehicle
    x, y, z, w = ego["orientation"]
    return dict(
        time_s=session.elapsed_ms / 1000,
        position_m=ego["position"],
        yaw_rad=math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        speed_mps=ego["bus"]["speed_mps"],
        actor_m=session.actor["position"] if session.actor else None,
    )


def _horizon(s):
    if s["scenario"] == "traffic":
        return min(s["duration_s"], s["traffic"]["duration_s"])
    return s["duration_s"]


def trial(engine, s, cancel):
    samples, inputs = [], []

    def factory():
        planner = engine.controller_factory()

        def step(source):
            packet = supply(source, "reference", b"", signals_only=True)
            inputs.append(_receipt(packet))
            return planner(packet)

        return step

    if s.get("world_version"):
        road_sha = engine.status.get("road", {}).get("manifest_sha256")
        if road_sha and road_sha != s["world_version"]:
            raise RequestError("authored scenario belongs to a different world/version")
    traffic_doc = traffic.document(s["traffic"]) if s["scenario"] == "traffic" else None
    yaw = engine.yaw
    x, y, z = engine.spawn
    if traffic_doc is not None:
        x, y, yaw = (traffic_doc["ego"][k] for k in traffic.POSE)
    d = s.get("offset_m", 0)
    xx, yy = x - math.sin(yaw) * d, y + math.cos(yaw) * d
    height = engine.height_at(xx, yy)
    if height is None:
        raise RequestError("ego outside contact surface")
    if s["scenario"] != "traffic" and s.get("path") == "route" and engine.route is None:
        raise RequestError("missing reference route")
    initial = ((xx, yy, z + height - engine.height_at(*engine.spawn[:2])), yaw)
    if traffic_doc is not None:
        traffic_doc["ego"] = dict(x_m=xx, y_m=yy, yaw_rad=yaw)

    def physics(actors, *, ego_pose=None):
        return engine.physics_factory(actors, ego_pose=ego_pose or initial)

    doc, trigger = maneuver(s)
    active = replace(engine, physics_factory=physics, controller_factory=factory)
    horizon_s = _horizon(s)
    session = Session(
        active,
        s["scenario"],
        "cockpit",
        maneuver=doc,
        traffic=traffic_doc,
        cutin_trigger_ms=trigger,
        initial_speed_mps=s.get("initial_speed_mps", 0.0),
        navigation=s.get("navigation"),
        trace_window_s=min(MAX_SCENARIO_DURATION_S + 5, max(TRACE_WINDOW_S, math.ceil(horizon_s) + 1)),
        on_physics_sample=lambda obj: samples.append(_sample(obj)),
    )
    try:
        while session.elapsed_ms < round(horizon_s * 1000) and not session.terminal:
            if cancel():
                raise InterruptedError
            session.advance({})
        events = [{k: v for k, v in e.items() if k != "error"} for e in session.journal["events"]]
        terminal = session.terminal or "horizon"
        if any(e["type"] == "actor_outside_contact_domain" for e in events):
            terminal = "actor_outside_contact_domain"
        return dict(
            samples=samples,
            inputs=inputs,
            commands=list(session.journal["actuation"]),
            events=events,
            terminal=terminal,
        )
    finally:
        session.close()


def _runs(engine, s, cancel):
    if not engine.controller_factory:
        return dict(unsupported="human has no replayable controller")
    try:
        first = trial(engine, s, cancel)
    except (ValueError, RuntimeError) as exc:
        return dict(unsupported=str(exc))
    if cancel():
        raise InterruptedError
    try:
        second = trial(engine, s, cancel)
    except (ValueError, RuntimeError) as exc:
        second = dict(error=str(exc))
    same = encode(first) == encode(second)
    return dict(first=first, repeat_sha256=digest(encode(second)), **({} if same else {"repeat": second}))


def summarize(i, row, record):
    w, s, m = row
    cell = dict(
        id=f"c{i:04d}",
        world=w["id"],
        scenario=s["id"],
        model=m["id"],
        status="unsupported",
        repeated=None,
        trigger_s=None,
        elapsed_s=0,
        min_center_distance_m=None,
        collision=None,
        final_speed_mps=None,
    )
    if "unsupported" in record:
        return dict(cell, reason=record["unsupported"], terminal="unsupported")
    first = record["first"]
    samples = first["samples"]
    for index, sample in enumerate(samples):
        if sample["time_s"] != index * PHYSICS_MS / 1000:
            raise ValueError("invalid physics clock")
    for index, frame in enumerate(first["inputs"]):
        if frame["time_s"] != (CONTROL_MS + index * CAMERA_PERIOD_MS) / 1000:
            raise ValueError("invalid sensor clock")
    for index, command in enumerate(first["commands"]):
        packet = first["inputs"][index]
        due = round(packet["time_s"] * 1000) + ACTUATOR_DELAY_MS
        if (
            command["generated_time_s"] != packet["time_s"]
            or command["input_sequences"]
            != {"camera": packet["stamp"]["sequence"], "lidar": packet["lidar_sequence"]}
            or command["scheduled_effective_time_s"] != due / 1000
            or command["effective_time_s"] != (due / 1000 if command["result"] == "applied" else None)
        ):
            raise ValueError("unmatched actuation receipt")
    end = samples[-1]
    same = "repeat" not in record
    if digest(encode(record.get("repeat", first))) != record["repeat_sha256"]:
        raise ValueError("repeat checksum")
    terminal = first["terminal"]
    ok = (
        same
        and terminal in ("horizon", "scenario_complete")
        and abs(end["time_s"] - _horizon(s)) < 1e-6
        and bool(first["commands"])
    )
    events = first["events"]
    trigger_mode = None
    if s["scenario"] == "cutin":
        trigger_mode = "time" if "trigger_s" in s.get("maneuver", {}) else "distance"
    trigger = next((e["time_s"] for e in events if e["type"] == "cutin_trigger"), None)
    collision = next((e["time_s"] for e in events if e["type"] == "chassis_collision"), None)
    gaps = (math.dist(x["position_m"][:2], x["actor_m"][:2]) for x in samples if x["actor_m"] is not None)
    return dict(
        cell,
        status="completed" if ok else "interrupted",
        repeated=same,
        reason=terminal if same else "unstable_replay",
        terminal=terminal,
        elapsed_s=end["time_s"],
        trigger_s=trigger,
        trigger_mode=trigger_mode,
        collision=collision is not None,
        collision_s=collision,
        min_center_distance_m=min(gaps, default=None),
        final_speed_mps=end["speed_mps"],
        travel_m=sum(
            math.dist(a["position_m"][:2], b["position_m"][:2]) for a, b in zip(samples, samples[1:])
        ),
    )


def _aligned(a, b, kind, time="time_s"):
    right = {round(x[time] * 1000): x for x in b.get(kind, [])}
    for x in a.get(kind, []):
        ms = round(x[time] * 1000)
        if ms in right:
            yield ms / 1000, x, right[ms]


def divergence(a, b, left, right):
    """All signed deltas B minus A. Never infer an application from its due time."""
    gap = a["min_center_distance_m"], b["min_center_distance_m"]
    delta = dict(
        min_center_distance_m=None if None in gap else gap[1] - gap[0],
        collision=[a["collision"], b["collision"]],
        terminal=[a["terminal"], b["terminal"]],
    )
    result = dict(
        a=a["id"],
        b=b["id"],
        world=a["world"],
        kind="model" if a["model"] != b["model"] else "scenario",
        statuses=[a["status"], b["status"]],
        comparable=a["status"] == b["status"] == "completed",
        first_input_diff_s=None,
        first_camera_diff_s=None,
        first_lidar_diff_s=None,
        input_channels=[],
        first_command_diff_s=None,
        command_delta=None,
        actuation_s=None,
        scheduled_actuation_s=None,
        actuator_delay_ms=ACTUATOR_DELAY_MS,
        first_motion_diff_s=None,
        motion_delta=None,
        outcome_delta=delta,
        thumbnails=None,
    )
    frames = list(_aligned(left, right, "inputs"))
    for channel in ("camera", "lidar"):
        result[f"first_{channel}_diff_s"] = next(
            (t for t, x, y in frames if x[channel] != y[channel]), None
        )
    for t, x, y in frames:
        changed = [key for key in ("camera", "stamp", "lidar", "bus", "navigation", "signals")
                   if x.get(key) != y.get(key)]
        if changed:
            result.update(first_input_diff_s=t, input_channels=changed)
            break
    for t, x, y in _aligned(left, right, "commands", "generated_time_s"):
        if x["value"] != y["value"]:
            applied = [c["effective_time_s"] for c in (x, y)]
            result.update(
                first_command_diff_s=t,
                commands=[x["value"], y["value"]],
                command_delta={k: y["value"][k] - x["value"][k] for k in PEDALS},
                scheduled_actuation_s=x["scheduled_effective_time_s"],
                effective_times_s=applied,
                actuation_s=applied[0] if applied[0] == applied[1] else None,
            )
            break
    for t, x, y in _aligned(left, right, "samples"):
        motion = dict(
            position_m=math.dist(x["position_m"], y["position_m"]),
            speed_mps=y["speed_mps"] - x["speed_mps"],
            yaw_rad=math.remainder(y["yaw_rad"] - x["yaw_rad"], math.tau),
        )
        if any(motion.values()):
            result.update(first_motion_diff_s=t, motion_delta=motion)
            break
    times = [
        result[k]
        for k in ("first_input_diff_s", "first_command_diff_s", "first_motion_diff_s")
        if result[k] is not None
    ]
    cmd = result["first_command_diff_s"]
    inp = result["first_input_diff_s"]
    result["same_inputs_through_command"] = None if cmd is None else (inp is None or inp > cmd)
    if times and frames:
        t, x, y = min(frames, key=lambda f: abs(f[0] - min(times)))
        result["thumbnails"] = dict(time_s=t, view="cockpit", a=x["jpeg_base64"], b=y["jpeg_base64"])
    return result


def summaries(spec, records):
    cells = [summarize(i, row, r) for i, (row, r) in enumerate(zip(grid(spec), records, strict=True))]
    pairs = []
    for (i, a), (j, b) in combinations(enumerate(cells), 2):
        if a["world"] == b["world"] and (a["scenario"] == b["scenario"] or a["model"] == b["model"]):
            pairs.append(divergence(a, b, records[i].get("first", {}), records[j].get("first", {})))
    return dict(
        cells=cells, counts=counts(cells), divergences=pairs, completed=len(cells), total=len(cells)
    )


def generate(spec, catalog, hub, out, *, appearance=None, cancel=lambda: False, progress=None):
    from .eval_evidence import write

    rows = bindings(spec, catalog, hub)
    records, builds = [], {}
    engine = None
    for i, (w, s, m) in enumerate(rows):
        if cancel():
            raise InterruptedError
        key = w["id"]
        if key not in builds:
            try:
                engine = _open(
                    catalog[key], spec.get("width", 512), spec.get("lidar_steps", 120), appearance,
                    spec.get("lidar_mode", "geometric"),
                )
                camera = engine.status["camera"]
                builds[key] = {
                    k: camera.get(k)
                    for k in ("provider", "runtime", "width", "height", "appearance_sha256")
                }
                builds[key].update(lidar_mode=engine.status["lidar"]["mode"],
                                   lidar=engine.status["lidar"],
                                   collider_model=engine.status["physics"].get("collider_model"))
            except (ValueError, RuntimeError, OSError) as exc:
                logging.getLogger(__name__).warning("matrix activation %s: %s", key, exc)
                engine = None
                builds[key] = dict(error="world activation failed; check service log")
        record = (
            _runs(hub.bind(engine, m["id"], m["sha256"]), s, cancel)
            if engine
            else dict(unsupported=builds[key]["error"])
        )
        records.append(record)
        if progress:
            progress(summarize(i, (w, s, m), record))
    if cancel():
        raise InterruptedError
    # Strip URLs and mutable probe state. The hub hash pins the registration,
    # not the contents of a separate HTTP process.
    requested = {m["id"] for m in spec["models"]}
    models = {
        entry["id"]: {k: entry[k] for k in ("kind", "version", "sensors", "sha256", "source_sha256")}
        for entry in hub.list()
        if entry["id"] in requested
    }
    meta = dict(
        worlds=builds,
        models=models,
        physics_sha256=file_sha256(library_path())
        if any("error" not in b for b in builds.values())
        else None,
        source_sha256={
            f: file_sha256(Path(__file__).with_name(f))
            for f in ("eval_matrix.py", "runtime.py", "model_hub.py", "maneuver.py",
                      "engines.py", "lidar.py", "lidar_materials.py", "vehicle_collider.py",
                      "physics.py", "physx_adapter.py", "composite.py", "composite_mesh.py")
        },
    )
    return write(Path(out), spec, records, meta, cancel)
