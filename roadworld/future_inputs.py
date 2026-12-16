"""Snapshot ownership, retained controls and bounded, declarative driving interventions.

A snapshot pins the generating inputs and observable state. Rebuilding a new
simulation from the start also reconstructs hidden integrator state. No native
pointer, controller implementation or untrusted Python object is serialized.
"""

from copy import deepcopy
from hashlib import sha256
import json

from .protocol import RequestError, choice, control_request, fields, number
from .runtime import ACTUATOR_DELAY_MS, CONTROL_MS, PHYSICS_MS, TRACE_WINDOW_S, SENSOR_TIMING_MS, VIEWS, observation_payload
from .maneuver import maneuver_document
from .scenarios import SCENARIOS
from .scenario_editor import editor_document


RANGE_POLICIES = ("scan", "withheld")
POLICIES = (
    "follow",
    "brake",
    "accelerate",
    "left",
    "right",
    "coast",
    "hold",
    "manual",
    *RANGE_POLICIES,
    "repeat",
)
MAX_MS = TRACE_WINDOW_S * 1000
DEFAULT_FUTURE_MS = 8000


def digest(obj):
    return sha256(
        json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def integer(value, low, high, step=1):
    if type(value) is not int or not low <= value <= high or value % step:
        raise RequestError(f"请输入 {low} 到 {high} 之间的整数，间隔 {step}。")
    return value


def next_tick(ms, period):
    return ((ms + period - 1) // period) * period


def intervention(packet, period=CONTROL_MS, *, root=False):
    fields(packet, ("at_ms", "policy", "control", "hold_ms", "level"))
    at = integer(packet.get("at_ms", 0), 0, MAX_MS, PHYSICS_MS)
    policy = choice(packet.get("policy", "follow"), "policy", POLICIES)
    if root and policy == "repeat":
        raise RequestError("复跑需要已有的父版本。")
    out = dict(policy=policy, at_ms=at, command_ms=next_tick(at, period))
    if policy == "manual":
        out["control"] = control_request(packet.get("control")).as_dict()
        if out["control"]["throttle"] and out["control"]["brake"]:
            raise RequestError("不能同时指定油门与制动。")
    elif "control" in packet:
        raise RequestError("请仅在自定操作中输入具体车辆指令。")
    if policy in ("brake", "accelerate", "left", "right"):
        direction = policy in ("left", "right")
        default = 0.07 if direction else (0.72 if policy == "brake" else 0.65)
        out["level"] = number(packet.get("level", default), "level", 0, 0.36 if direction else 1.0)
    elif "level" in packet:
        raise RequestError("这个策略不接收操作幅度。")
    if policy not in ("follow", "repeat", *RANGE_POLICIES):
        hold = packet.get("hold_ms", 1000 if policy in ("left", "right") else 0)
        out["hold_ms"] = integer(hold, 0, MAX_MS, period)
    elif "hold_ms" in packet:
        raise RequestError("这个策略不接收持续时间。")
    return out


def scene_spec(body):
    fields(body, ("scenario", "maneuver", "editor", "duration_ms", "driver", "view", "traffic"))
    scenario = choice(body.get("scenario", "cutin"), "scenario", (*SCENARIOS, "cutin", "editor", "traffic"))
    if (scenario == "traffic") != ("traffic" in body):
        raise RequestError("场景与交通计划不符。")
    if (scenario != "cutin" and "maneuver" in body) or (scenario != "editor" and "editor" in body):
        raise RequestError("场景输入与类型不一致。")
    doc = dict(
        scenario=scenario,
        view=choice(body.get("view", "chase"), "view", VIEWS),
        period=CONTROL_MS,
        manual_clock=False,
        from_capture=False,
    )
    default = DEFAULT_FUTURE_MS
    if scenario == "traffic":
        from .traffic import document

        doc["traffic"] = document(body["traffic"])
        default = next_tick(round(doc["traffic"]["duration_s"] * 1000), CONTROL_MS)
    if scenario == "cutin":
        doc["maneuver"] = maneuver_document(body.get("maneuver", {}))
        default = next_tick(round(doc["maneuver"]["duration_s"] * 1000), CONTROL_MS)
    if scenario == "editor":
        doc["editor"] = editor_document(body.get("editor"))
        default = next_tick(round(doc["editor"]["duration_s"] * 1000) + 1, CONTROL_MS)
    doc["duration_ms"] = integer(
        body.get("duration_ms", min(MAX_MS, default)), CONTROL_MS, MAX_MS, CONTROL_MS
    )
    action = intervention(body.get("driver", {}), root=True)
    if action["at_ms"] != 0:
        raise RequestError("初始驾驶策略必须从起点开始。")
    return doc, action


def state(session):
    """A stable, id-free boundary including the actuator FIFO and actor history."""
    s = session
    return dict(
        time_ms=s.elapsed_ms,
        vehicle=s.vehicle,
        actor=s.actor,
        view=s.view,
        manual=s.manual,
        requested=s.requested.as_dict(),
        applied=s.applied.as_dict(),
        pending=[
            dict(
                due_ms=ms,
                order=order,
                command=control.as_dict(),
                source=entry["source"],
                generated_s=entry["generated_time_s"],
                available_s=entry["available_time_s"],
            )
            for ms, order, control, entry in s.actuation_queue
        ],
        latest=s.requested_key,
        applied_key=s.applied_key,
        order=s.actuation_order,
        trigger_ms=s.trigger_ms,
        change_complete=s.change_complete,
        actor_speed=s.actor_speed_mps,
        actor_goal=s.actor_goal_lateral,
        actor_lateral=s.actor_lateral_offset_m,
        contacts=sorted(map(repr, s.active_contacts)),
        editor_result=s.scenario_result,
        **(
            {
                "merges": {str(k): t for k, t in s.traffic.started.items()},
                "completed_merges": sorted(s.traffic.finished),
            }
            if s.traffic and s.traffic.merges
            else {}
        ),
        **(
            {"traffic_travel_m": {str(k): v for k, v in s.traffic.travel.items()}}
            if s.traffic and s.traffic.travel
            else {}
        ),
        **(
            {"programs": {str(k): program.state() for k, program in s.traffic.programs.items()}}
            if s.traffic and s.traffic.programs
            else {}
        ),
        **(
            {"traffic": {str(k): a for k, a in s.actors.items()}, "overlaps": sorted(s.traffic.overlap)}
            if s.traffic
            else {}
        ),
    )


def _packet(stamp, data, status):
    data = observation_payload(data)
    fingerprint = sha256(data).hexdigest() if isinstance(data, bytes) else digest(data)
    keys = (
        "sensor",
        "sequence",
        "sample_start_s",
        "sample_end_s",
        "delivery_time_s",
        "pose_time_s",
        "view",
        "sensor_id",
    )
    return {**{k: stamp[k] for k in keys if k in stamp}, "status": status, "sha256": fingerprint}


def capture_live(session, body):
    fields(body, ("tick", "run_id", "future_ms"))
    with session.lock:
        session._require_run(body.get("run_id"))
        if not body.get("run_id") or type(body.get("tick")) is not int or body["tick"] != session.tick:
            raise RequestError("驾驶时刻已改变。请暂停并重新选择。", 409)
        if session.asynchronous_mode and not session.async_paused:
            raise RequestError("请先暂停异步驾驶。", 409)
        if session.terminal:
            raise RequestError("当前驾驶已结束，请选取结束前的记录。", 409)
        if not session._trace_retention()["complete"]:
            raise RequestError("历史记录已有截断，无法核对同一起点。请从新一轮驾驶创建分支。", 409)
        ms = session.elapsed_ms
        if ms != session.tick * session.tick_ms or ms + session.tick_ms > MAX_MS:
            raise RequestError("可追溯的连续驾驶时间不足，无法建立分支。", 409)
        length = integer(
            body.get("future_ms", min(DEFAULT_FUTURE_MS, MAX_MS - ms)),
            session.tick_ms,
            MAX_MS - ms,
            session.tick_ms,
        )
        scenario = session.scenario
        doc = dict(
            scenario=scenario,
            view=session.initial_view,
            period=session.tick_ms,
            manual_clock=session.asynchronous_mode or session.engines.controller != "manual",
            duration_ms=ms + length,
            from_capture=True,
        )
        if scenario == "cutin":
            doc["maneuver"] = deepcopy(session.maneuver)
        if scenario == "editor":
            doc["editor"] = deepcopy(session.editor)
        if scenario == "traffic":
            doc["traffic"] = deepcopy(session.traffic_document)
        entries = [
            _packet(stamp, data, "delivered") for ring in session.delivered.values() for stamp, data in ring
        ]
        entries.extend(
            _packet(stamp, data, "pending") for _, _, stamp, data, _ in session.pending_observations
        )
        commands = []
        for event in session.journal["commands"]:
            payload = {
                k: v
                for k, v in event["input"].items()
                if k not in ("steps", "expected_tick", "observations", "paused")
            }
            commands.append(dict(tick=event["tick"], input=deepcopy(payload)))
        # A configured controller is not restarted or run on different inputs.
        # Copy only commands actually admitted by this session before the split.
        controls = [deepcopy(x) for x in session.journal["actuation"] if x["source"] == "controller"]
        anchor = deepcopy(state(session))
        history = dict(
            until_ms=ms,
            commands=commands,
            controller_requests=controls,
            captured_tick=session.tick,
            clock="async" if session.asynchronous_mode else "sync" if session.synchronous_mode else "step",
            state=anchor,
            state_sha256=digest(anchor),
            physics_sha256=digest(list(session.journal["physics_samples"])),
            commands_sha256=digest([commands, controls]),
            sensors=entries,
            sensors_sha256=digest(entries),
            sensor_clock=SENSOR_TIMING_MS,
            delivery_scope="retained_and_in_flight",
            skipped=len(session.journal["skipped_observations"]),
            actuator_delay_ms=ACTUATOR_DELAY_MS,
        )
        doc["history"] = history
        return doc, intervention({"at_ms": ms, "policy": "hold"}, session.tick_ms, root=True)


def verify_capture(session, history):
    if (
        digest(history["state"]) != history["state_sha256"]
        or digest([history["commands"], history["controller_requests"]]) != history["commands_sha256"]
        or digest(history["sensors"]) != history["sensors_sha256"]
        or digest(state(session)) != history["state_sha256"]
        or digest(list(session.journal["physics_samples"])) != history["physics_sha256"]
    ):
        raise RequestError("重放与驾驶快照不一致，已停止创建分支。", 409)
    return dict(
        state_sha256=history["state_sha256"],
        history_sha256=history["physics_sha256"],
        until_ms=session.elapsed_ms,
        commands_sha256=history["commands_sha256"],
        sensors_sha256=history["sensors_sha256"],
    )


def recording_steps(history):
    actions = {}
    for c in history["commands"]:
        actions.setdefault(c["tick"], []).append(c["input"])
    decisions = {}
    for r in history["controller_requests"]:
        decisions.setdefault(r["request_tick"], []).append(r)
    return actions, decisions
