"""Check untrusted experiment archives without extracting files or loading providers.

This is a consistency check, not authentication. Optional replay uses only a
trusted local catalog and controller explicitly selected by the caller.
"""

from hashlib import sha256
from math import isfinite
import json
import re
from zipfile import ZipFile

from .bench_metrics import RAN, UNRUN, summarize, paired, results, difference
from .bench_plan import STEPS, normalize, describe, schedule
from .bench_store import HEADER_LIMIT, INDEX_LIMIT, RECORD_LIMIT, trial_name
from .benchmark import request, Experiment, identity
from .future_inputs import RANGE_POLICIES, digest
from .future_run import participants, responses
from .protocol import control_request
from .runtime import ACTUATOR_DELAY_MS, CONTROL_MS, PHYSICS_MS, SENSOR_TIMING_MS
from .scan_example import controller, nearest_return
from .traffic import EGO_ID
from .traffic_review import review


def require(test, description):
    if not test:
        raise ValueError(description)


def _hex(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def decision_limit(data, end):
    # A traffic target can be rejected before PhysX advances. At that boundary
    # the driver's decision and pending-input processing have already happened.
    brief = data["brief"]
    if brief["stop"] not in (
        "traffic_outside_contact_domain",
        "traffic_outside_route",
        "traffic_route_ambiguous",
    ):
        return end
    last = brief["events"][-1] if brief["events"] else {}
    require(
        last.get("type") == brief["stop"]
        and last.get("time_s") == end / 1000
        and last.get("query_time_s") == (end + PHYSICS_MS) / 1000,
        "unverified rejected traffic step",
    )
    return end + 1


def validate_commands(data, end):
    limit = decision_limit(data, end)
    by_time = {}
    for idx, c in enumerate(data["commands"], 1):
        ms = c["request_tick"] * CONTROL_MS
        due = ms + ACTUATOR_DELAY_MS
        require(
            ms not in by_time
            and 0 <= ms < limit
            and c["sequence"] == idx
            and c["generated_time_s"] == c["available_time_s"] == ms / 1000
            and c["scheduled_effective_time_s"] == due / 1000
            and c["source"] == "external",
            "invalid actuation clock",
        )
        require(control_request(c["value"]).as_dict() == c["value"], "invalid command")
        if due < limit:
            require(c["effective_time_s"] == due / 1000 and c["result"] == "applied", "missing applied input")
        else:
            require(c["effective_time_s"] is None and c["result"] == "queued", "late command")
        by_time[ms] = c
    action = data["action"]
    start = action["command_ms"]
    expected = range(0, limit, CONTROL_MS)
    missing = action["policy"] == "hold"
    require(
        list(by_time)
        == [
            ms
            for ms in expected
            if not missing or ms < start or (action["hold_ms"] and ms >= start + action["hold_ms"])
        ],
        "missing decision",
    )
    return by_time


def validate_scans(data, commands, end):
    scans = data["scans"]
    action = data["action"]
    if action["policy"] not in RANGE_POLICIES:
        require(scans == data["packets"] == [], "unexpected feedback")
        return
    withheld = action["policy"] == "withheld"
    period, width, lag = SENSOR_TIMING_MS["lidar"]
    last, expected = None, []
    for ms in range(action["command_ms"], decision_limit(data, end), CONTROL_MS):
        acquired = (ms - lag) // period * period
        if acquired >= width and acquired != last:
            expected.append((ms, acquired))
            last = acquired
    require(len(scans) == len(data["packets"]) == len(expected), "missing decision or scan")
    for (ms, acquired), scan, packet in zip(expected, scans, data["packets"]):
        require(
            scan["delivery_ms"] == acquired + lag <= ms
            and scan["sample_start_ms"] == acquired - width
            and scan["sample_end_ms"] == acquired
            and scan["decision_ms"] == ms,
            "noncausal or missing scan",
        )
        require(
            set(packet) == {"ranges_m", "status", "azimuth_rad", "elevation_rad"}
            and all(isinstance(values, list) and len(values) == 8 * STEPS for values in packet.values()),
            "invalid ray fields",
        )
        inputs = None if withheld else packet
        require(
            _hex(scan["scan_sha256"])
            and scan["input_sha256"] == digest(inputs)
            and scan.get("withheld", False) == withheld
            and (not withheld or scan["geometry_sha256"] == digest(packet))
            and scan["nearest_m"] == nearest_return(inputs),
            "controller input mismatch",
        )
        require(scan["command"] == commands[ms]["value"], "different issued command")


def validate_motion(traffic, frames, brief):
    """Check recorded leader switches against adjacent observations, not lane truth."""
    actors = {a["id"]: a for a in traffic["actors"]}
    ids = [k for k, spec in actors.items() if spec["behavior"] == "idm"]
    events = brief["events"]
    if brief["stop"] in ("traffic_outside_route", "traffic_route_ambiguous"):
        require(
            events and actors.get(events[-1].get("actor_id"), {}).get("path") == "route",
            "rejected step without a routed actor",
        )
    actual = [e for e in events if e["type"] in ("idm_leader", "idm_release")]
    if not ids and not actual:
        return
    expected = []
    for index, frame in enumerate(frames):
        for key in ids:
            actor = frame["actors"][str(key)]
            uid, gap = actor["leader"], actor["gap"]
            require(
                (uid is None and gap is None)
                or (
                    index > 0
                    and type(uid) is int
                    and uid != key
                    and (uid == EGO_ID or uid in actors)
                    and type(gap) in (int, float)
                    and isfinite(gap)
                ),
                "invalid IDM leader",
            )
            if index:
                previous = frames[index - 1]
                old = previous["actors"][str(key)]["leader"]
                if old != uid:
                    expected.append(
                        dict(
                            type="idm_release" if uid is None else "idm_leader",
                            actor_id=key,
                            leader_id=uid,
                            previous_id=old,
                            gap_m=gap,
                            time_s=previous["t"],
                        )
                    )
    require(digest(actual) == digest(expected), "IDM receipts differ from observed traffic samples")


def validate_data(plan, job, data, reference=None):
    for field in ("road", "version", "reflected", "action"):
        require(job[field] == data[field], "different trial inputs")
    try:
        _, scene, _ = request(plan, job["row"])
    except ValueError:
        scene = None
    require(data["scene_sha256"] == digest(scene), "different traffic plan")
    if data["status"] in UNRUN:
        require(
            isinstance(data["reason"], str)
            and data["reason"]
            and not {"frames", "brief", "proof"} & data.keys(),
            "invalid failure",
        )
        if data["status"] == "unreached":
            require(
                reference and reference["brief"]["end_ms"] <= job["action"]["command_ms"],
                "impossible skipped intervention",
            )
        return
    require(scene and data["status"] in RAN, "unknown trial state")
    frames, hashes, brief = data["frames"], data["states"], data["brief"]
    end = brief["end_ms"]
    require(
        (data["status"] == "completed") == (brief["stop"] == "scenario_complete"), "inconsistent termination"
    )
    require(
        end == (len(frames) - 1) * PHYSICS_MS
        and len(frames) == len(hashes) > 0
        and end <= scene["duration_ms"]
        and (data["status"] != "completed" or end == round(scene["traffic"]["duration_s"] * 1000)),
        "wrong physical duration",
    )
    actors = {str(a["id"]) for a in scene["traffic"]["actors"]}
    require(
        all(
            f["t"] == i * PHYSICS_MS / 1000
            and set(f["actors"]) == actors
            and len(f["ego"]) == 7
            and all(len(a["pose"]) == 7 for a in f["actors"].values())
            for i, f in enumerate(frames)
        ),
        "missing frame, actor or pose",
    )
    require(all(_hex(h) for h in hashes) and _hex(brief["trajectory_sha256"]), "invalid hash")

    def prefix(i):
        return sha256(bytes.fromhex("".join(hashes[: i + 1]))).hexdigest()

    gaps = [f["gap"] for f in frames if f["gap"] is not None]
    require(
        brief["root_sha256"] == prefix(len(hashes) - 1)
        and brief["actuation_sha256"] == digest(data["commands"])
        and brief["scan_count"] == len(data["scans"])
        and brief["scans_sha256"] == digest(data["scans"])
        and brief["minimum_gap_m"] == (min(gaps) if gaps else None)
        and brief["end_speed_mps"] == frames[-1]["speed"]
        and brief["participants"] == participants(frames),
        "inconsistent physical summary",
    )
    require(all(0 <= e["time_s"] <= end / 1000 for e in brief["events"]), "event beyond recording")
    validate_motion(scene["traffic"], frames, brief)
    actions = review(scene["traffic"], frames, brief["events"])
    require(digest(actions) == digest(brief.get("actions", [])), "inconsistent action evidence")
    commands = validate_commands(data, end)
    validate_scans(data, commands, end)
    p = data["proof"]
    if job["column"] == 0:
        require(p is None, "unexpected root proof")
        return
    require(reference and reference["status"] in RAN, "missing baseline")
    at, cmd = (job["action"][k] for k in ("at_ms", "command_ms"))
    i, j = at // PHYSICS_MS, cmd // PHYSICS_MS
    require(
        p["time_ms"] == at
        and p["command_ms"] == cmd
        and p["sample_count"] == i + 1
        and p["prefix_sha256"] == prefix(i)
        and p["state_sha256"] == hashes[i]
        and hashes[: j + 1] == reference["states"][: j + 1]
        and frames[: j + 1] == reference["frames"][: j + 1],
        "different branch prefix",
    )
    first = next(
        (
            c["effective_time_s"]
            for ms, c in commands.items()
            if ms >= cmd and c["effective_time_s"] is not None
        ),
        None,
    )
    diff = difference(reference["frames"], frames)
    require(
        p["effective_ms"] == (round(first * 1000) if first is not None else None)
        and p["common_until_ms"] == diff["common_ms"]
        and p["first_motion_difference_ms"] == diff["first_difference_ms"]
        and p["same_run"] == (reference["brief"] == brief)
        and p.get("participants", {}) == responses(reference["frames"], frames),
        "wrong change timing",
    )


def audit(path, catalog=None, *, factory=controller, progress=lambda n: None):
    with ZipFile(path) as z:

        def load(name, limit=HEADER_LIMIT):
            info = z.getinfo(name)
            require(0 < info.file_size <= limit and not info.flag_bits & 1, "invalid archive entry")
            return json.loads(z.read(info))

        plan = load("plan.json")
        require(digest(normalize(plan, catalog)) == digest(plan), "plan was not canonical")
        spec = describe(plan)
        require(
            len(z.infolist()) == spec["total"] + 3
            and set(z.namelist())
            == {"plan.json", "results.json", "runtime.json", *(trial_name(i) for i in range(spec["total"]))},
            "missing or duplicate trials",
        )
        index = load("results.json", INDEX_LIMIT)
        runtime = load("runtime.json")
        require(
            digest(runtime) == index["runtime_sha256"]
            and runtime["physics_ms"] == PHYSICS_MS
            and runtime["delay_ms"] == ACTUATOR_DELAY_MS
            and runtime["control_ms"] == CONTROL_MS
            and runtime["scan_clock_ms"] == list(SENSOR_TIMING_MS["lidar"])
            and runtime["scan_steps"] == STEPS
            and _hex(runtime["range_controller"]["source_sha256"])
            and _hex(runtime["library_sha256"]),
            "runtime metadata mismatch",
        )
        replay = Experiment(plan, catalog, factory) if catalog is not None else None
        if replay:
            require(digest(identity(factory)) == digest(runtime), "runtime differs from archive")
        checked = []
        base = None
        for i, job in enumerate(schedule(plan)):
            data = load(trial_name(i), RECORD_LIMIT)
            if job["column"] == 0:
                base = None
            validate_data(plan, job, data, base)
            row = summarize(job, data, base)
            proof = paired(
                plan, spec, job, data, lambda col: load(trial_name(i - job["column"] + col), RECORD_LIMIT)
            )
            if proof is not None:
                row["range_pair"] = proof
            require(digest(row) == digest(index["records"][i]), f"changed metric or data in trial {i}")
            if replay:
                other = replay.execute(job)
                require(digest(other) == row["evidence_sha256"], f"native replay differs in trial {i}")
            if job["column"] == 0:
                base = data
            checked.append(row)
            progress(i + 1)
        recomputed = results(spec, checked)
        expected = dict(
            schema="roadworld.benchmark-results.v1",
            spec=spec,
            runtime_sha256=digest(runtime),
            records=checked,
            **recomputed,
        )
        require(digest(index) == digest(expected), "summary mismatch")
        return dict(
            verified=True,
            replayed=bool(replay),
            plan_sha256=digest(plan),
            trials=len(checked),
            counts=recomputed["counts"],
            repeated=recomputed["repeated"],
            mismatches=recomputed["mismatches"],
        )
