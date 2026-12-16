"""Controlled, 3 s sensor intervention. The monitor alone inspects hit IDs.

This example owns an independent simulation. It never switches the driver of
an existing session or chooses executable code from a request.
"""

from dataclasses import replace
from hashlib import sha256
import json

from . import scan_example
from .protocol import RequestError, fields
from .runtime import Session, ACTUATOR_DELAY_MS, CONTROL_MS, PHYSICS_MS
from .replay import comparison_frame, _COMPARE
from .scenarios import FRONT_HALF_EXTENTS, FRONT_VEHICLE_ID

CASES = ("delivered", "repeat", "withheld", "solo")


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def trial(engines, variant):
    """Withhold only the delivered scan at the plugin boundary; still simulate the same sensors."""
    observations = []
    frames = []

    def monitor():
        planner = engines.controller_factory()

        def step(observation):
            camera = observation["camera"]
            stamp = camera["stamp"]
            scan = observation["lidar"]
            inputs = {**observation, "lidar": None if variant == "withheld" else scan}
            hit = scan_example.nearest_hit(inputs["lidar"])
            evidence = None
            if hit is not None:
                _, i = hit
                x, y, z = scan["points_world_m"][i]
                height = engines.height_at(x, y)
                # Diagnostics after the decision input has been selected.
                # This reference identity is not read by the decision rule.
                evidence = dict(
                    index=i,
                    beam_time_s=scan["beam_times_s"][i],
                    actor_id=scan["hit_actor_ids"][i],
                    origin=scan["origins_world_m"][i],
                    point=scan["points_world_m"][i],
                    azimuth_rad=scan["azimuth_rad"][i],
                    elevation_rad=scan["elevation_rad"][i],
                    range_m=scan["ranges_m"][i],
                    height_above_surface_m=z - height if height is not None else None,
                )
            camera_time = stamp["delivery_time_s"]
            scan_time = scan["delivery_time_s"] if scan else None
            if max(camera_time, scan_time or 0) > observation["time_s"] + 1e-9:
                raise ValueError("consumed a future observation")
            beams = (
                None
                if scan is None
                else {k: scan[k] for k in ("status", "ranges_m", "azimuth_rad", "elevation_rad")}
            )
            observations.append(
                dict(
                    tick=observation["tick"],
                    time_s=observation["time_s"],
                    camera_sequence=stamp["sequence"],
                    camera_delivery_s=camera_time,
                    camera_sha256=sha256(camera["jpeg"]).hexdigest(),
                    lidar_sequence=scan["sequence"] if scan else None,
                    lidar_delivery_s=scan_time,
                    delivered_scan_sha256=digest(beams) if beams else None,
                    supplied_lidar=inputs["lidar"] is not None,
                    nearest_forward_m=hit[0] if hit else None,
                    beam=evidence,
                    speed_mps=observation["vehicle"]["bus"]["speed_mps"],
                )
            )
            return planner(inputs)

        return step

    session = Session(
        replace(engines, controller_factory=monitor),
        "solo" if variant == "solo" else "collision",
        "cockpit",
        on_physics_sample=(None if variant == "solo" else lambda s: frames.append(comparison_frame(s))),
    )
    try:
        for _ in range(60):
            result = session.advance({})
            if session.terminal:
                break
        trace = session.trace()
        commands = trace["actuation"]
        if len(commands) != len(observations):
            raise ValueError("decision and actuation histories differ")
        for request, item in zip(commands, observations):
            expected = dict(camera=item["camera_sequence"], lidar=item["lidar_sequence"])
            if request.get("input_sequences") != expected or item["time_s"] != request["generated_time_s"]:
                raise ValueError("controller inputs cannot be associated with the request")
            time = request["effective_time_s"]
            if time is not None and abs(time - item["time_s"] - trace["actuator_delay_s"]) > 1e-8:
                raise ValueError("unexpected actuation timing")
        braking = next((i for i, c in enumerate(commands) if c["value"]["brake"] > 0), None)
        return dict(
            case=trace["create"],
            observations=observations,
            actuation=commands,
            events=trace["events"],
            terminal=session.terminal,
            frames=frames,
            physics_samples=trace["physics_samples"],
            end_speed_mps=result["vehicle"]["bus"]["speed_mps"],
            physics_sha256=digest(trace["physics_samples"]),
            first_brake=None
            if braking is None
            else dict(observation=observations[braking], effective_s=commands[braking]["effective_time_s"]),
        )
    finally:
        session.close()


def summarize(results):
    full, repeat, masked, solo = (results[k] for k in CASES)
    controls = {}
    for name, run in results.items():
        controls[name] = dict(
            input_frames=len(run["observations"]),
            first_brake=run["first_brake"],
            terminal=run["terminal"],
            end_speed_mps=run["end_speed_mps"],
            physics_sha256=run["physics_sha256"],
            chassis_contacts_s=[e["time_s"] for e in run["events"] if e["type"] == "chassis_collision"],
        )
    difference = next(
        (x["time_s"] for x, y in zip(full["physics_samples"], masked["physics_samples"]) if x != y), None
    )
    intervention = full["first_brake"]
    inputs_match = None
    if intervention:
        before = intervention["observation"]["time_s"]

        def prefix(r):
            return [
                (o["time_s"], o["camera_sha256"], o["delivered_scan_sha256"])
                for o in r["observations"]
                if o["time_s"] <= before
            ]

        inputs_match = prefix(full) == prefix(masked)
    claims = dict(
        repeated=full == repeat,
        complete=all(
            item["terminal"] is None and len(item["physics_samples"]) == 301 for item in results.values()
        ),
        identical_inputs_up_to_intervention=inputs_match,
        brake_after_scan=bool(
            intervention
            and intervention["observation"]["supplied_lidar"]
            and intervention["observation"]["nearest_forward_m"] is not None
            and intervention["observation"]["nearest_forward_m"] <= scan_example.LIMIT_M
        ),
        triggered_by_front_actor=bool(
            intervention
            and intervention["observation"]["beam"]
            and intervention["observation"]["beam"]["actor_id"] == str(FRONT_VEHICLE_ID)
        ),
        divergence_after_actuation=bool(
            intervention
            and intervention["effective_s"] is not None
            and difference
            and difference > intervention["effective_s"]
        ),
        withheld_no_brake=masked["first_brake"] is None,
        withheld_contact=bool(controls["withheld"]["chassis_contacts_s"]),
        observed_no_contact=not controls["delivered"]["chassis_contacts_s"],
        solo_no_brake=solo["first_brake"] is None,
    )
    return dict(
        cases=controls,
        first_physics_difference_s=difference,
        checks=claims,
        all_observed=all(claims.values()),
    )


def _replay_run(trial):
    frames = trial["frames"]
    events = [{"type": e["type"], "time_s": e["time_s"]} for e in trial["events"]]
    brake = trial["first_brake"]
    if brake:
        observation = brake["observation"]
        events.append({"type": "scan_delivered", "time_s": observation["lidar_delivery_s"]})
        events.append({"type": "brake_command", "time_s": observation["time_s"]})
        if brake["effective_s"] is not None:
            events.append({"type": "brake_applied", "time_s": brake["effective_s"]})
    return dict(
        frames=frames,
        events=sorted(events, key=lambda e: e["time_s"]),
        trajectory_sha256=trial["physics_sha256"],
        termination=trial["terminal"] or "time_limit",
        min_gap=min(f["gap"] for f in frames),
        observations=trial["observations"],
        commands=trial["actuation"],
    )


def scan_report(world, payload):
    fields(payload, ())
    original = world.prepare().engines
    if original is None or original.front_spawn is None:
        raise RequestError("静止前车起点缺少可用路面。", 422)
    if not _COMPARE.acquire(blocking=False):
        raise RequestError("另一组实验正在运行，请稍后重试。", 409)
    try:
        engine = replace(
            original,
            controller="roadworld.scan_example:controller",
            controller_factory=scan_example.controller,
        )
        results = {key: trial(engine, key) for key in CASES}
    finally:
        _COMPARE.release()
    evidence = summarize(results)
    if not evidence["checks"]["complete"]:
        reason = next((v["terminal"] for v in results.values() if v["terminal"]), "incomplete")
        raise RequestError(f"未完成全部 3 s 观测实验（{reason}），无法同刻比较。", 422)
    runs = {name: _replay_run(results[name]) for name in ("delivered", "withheld")}
    prefix = 0
    for a, b in zip(runs["delivered"]["frames"], runs["withheld"]["frames"]):
        if a != b:
            break
        prefix += 1
    camera = engine.status["camera"]
    inputs = dict(
        duration_s=3.0,
        view="cockpit",
        distance_m=runs["delivered"]["frames"][0]["gap"],
        limit_m=scan_example.LIMIT_M,
        throttle=scan_example.THROTTLE,
        brake=scan_example.BRAKE,
        beams=engine.status["lidar"]["beams"],
        camera={
            k: camera[k]
            for k in ("width", "height", "provider", "asset_sha256", "appearance_sha256", "checkpoint_sha256")
            if k in camera
        },
    )
    return dict(
        schema="roadworld.comparison.v1",
        kind="scan",
        scenario="collision",
        name="静止前车",
        world=world.key,
        version=world.version,
        policy=engine.controller,
        inputs=inputs,
        simulator=world.status["physics"]["backend"],
        matched_prefix_samples=prefix,
        physics_step_s=PHYSICS_MS / 1000,
        control_step_s=CONTROL_MS / 1000,
        actuator_delay_s=ACTUATOR_DELAY_MS / 1000,
        dt=PHYSICS_MS / 1000,
        gap_basis="projected_centers",
        actor_half_extents=FRONT_HALF_EXTENTS,
        runs=runs,
        evidence=evidence,
    )
