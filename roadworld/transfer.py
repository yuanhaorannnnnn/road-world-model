"""One row of a fixed-input, multi-world experiment.

A browser submits the same checked scalars and one version-pinned world per
request. The sweep never evicts a user's live replay. Opening a row reruns it
and requires an exact match of the complete numeric report.
"""

from hashlib import sha256
import json
import re

from .maneuver import maneuver_document, start_actor
from .protocol import RequestError, fields
from .replay import compare, ComparisonStopped, gap_basis


def summarize_trial(run):
    events = run["events"]
    frames = run["frames"]

    def first(name):
        return next((e["time_s"] for e in events if e["type"] == name), None)

    return dict(
        samples=len(frames),
        end_s=frames[-1]["t"],
        termination=run["termination"],
        trigger_s=first("cutin_trigger"),
        complete_s=first("cutin_complete"),
        brake_s=first("brake_applied"),
        contact_s=first("chassis_collision"),
        min_gap_m=run["min_gap"],
        events=events,
        trajectory_sha256=run["trajectory_sha256"],
    )


def measure(world, body, *, load_dynamics=None, retain_report=False):
    fields(body, ("name", "maneuver", "open_sha256"))
    inputs = maneuver_document(body.get("maneuver", {}))
    name = body.get("name", "旁车切入")
    if not isinstance(name, str) or not name.isprintable() or not 1 <= len(name.strip()) <= 80:
        raise RequestError("请输入有效场景名称。")
    expected = body.get("open_sha256")
    if expected is not None and (not isinstance(expected, str) or not re.fullmatch("[a-f0-9]{64}", expected)):
        raise RequestError("invalid report digest")
    # Opening a saved row is still a numerical comparison. The later camera
    # request activates the normal world, with all its original asset checks.
    world = world.for_dynamics(load_dynamics)
    engine = world.prepare().engines
    if engine is None:
        raise RequestError("世界未就绪，未获得物理结果。", 503)
    # In particular, do not switch side, shorten the window, select the
    # world's default path, or replace missing contact with extrapolation.
    try:
        start_actor(engine, inputs)
    except RequestError as error:
        full = dict(
            world=world.key,
            version=world.version,
            inputs=inputs,
            name=name.strip(),
            gap_basis=gap_basis(inputs),
            error=str(error),
            runs={},
            status=error.status,
        )
        outcome = "unsupported"
    else:
        try:
            full = compare(world, {"name": name, "maneuver": inputs})
            outcome = "completed"
        except ComparisonStopped as stopped:
            full = stopped.report
            outcome = "interrupted"
    digest = sha256(
        json.dumps(full, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    if expected is not None and digest != expected:
        raise RequestError("复算结果已变化。请重新运行跨世界对照后再打开。", 409)
    result = {k: full[k] for k in ("name", "world", "version", "inputs", "gap_basis")}
    result.update(
        schema="roadworld.transfer-row.v1",
        report_sha256=digest,
        outcome=outcome,
        runs={k: summarize_trial(v) for k, v in full["runs"].items()},
    )
    for key in (
        "physics_step_s",
        "control_step_s",
        "actuator_delay_s",
        "simulator",
        "policy",
        "error",
        "failed_case",
        "matched_prefix_samples",
        "time_s",
        "termination",
    ):
        if key in full:
            result[key] = full[key]
    return result, full if expected or retain_report else None
