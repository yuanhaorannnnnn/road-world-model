"""Compare control policies on the same world. Rendering never advances the physics clock."""

from dataclasses import replace
from hashlib import sha256
import json
import math
from threading import Lock

import numpy as np

from .maneuver import longitudinal, maneuver_document
from .protocol import RequestError, choice, fields
from .runtime import ACTUATOR_DELAY_MS, CONTROL_MS, PHYSICS_MS, VIEWS, Session, pose_matrix, view_camera
from .scenarios import FRONT_HALF_EXTENTS


_COMPARE = Lock()


def gap_basis(doc):
    return "route_centers" if doc.get("path") == "route" else "projected_centers"


class ComparisonStopped(RequestError):
    """Keep an interrupted trial auditable, outside the successful replay list."""

    def __init__(self, world, doc, name, runs, failed_case):
        trial = runs[failed_case]
        terminal = trial["termination"]
        seconds = trial["frames"][-1]["t"]
        policy = "正常接近" if failed_case == "approach" else "提前制动"
        reason = {
            "lead_outside_contact_domain": "旁车下一步没有接触网格",
            "outside_contact_domain": "自车驶出了接触网格",
            "reference_exhausted": "旁车下一步超出参考轨迹终点",
            "reference_projection_unavailable": "当前车位无法唯一投影到参考轨迹",
        }.get(terminal, "仿真提前结束")
        super().__init__(f"{policy}在 {seconds:.2f} s 停止，{reason}。", 422)
        self.report = dict(
            schema="roadworld.failed_comparison.v1",
            world=world.key,
            version=world.version,
            scenario="cutin",
            name=name,
            inputs=doc,
            status=self.status,
            error=str(self),
            failed_case=failed_case,
            termination=terminal,
            time_s=seconds,
            runs=runs,
            simulator=world.status["physics"]["backend"],
            policy="state_feedback",
            physics_step_s=PHYSICS_MS / 1000,
            control_step_s=CONTROL_MS / 1000,
            actuator_delay_s=ACTUATOR_DELAY_MS / 1000,
            gap_basis=gap_basis(doc),
        )


def _pose(state):
    return [*state["position"], *state["orientation"]]


def comparison_frame(session):
    ego = session.vehicle
    actor = session.actor
    reference = {}
    if session.route:
        for name, foot in (("ego", session.ego_reference), ("npc", session.npc_reference)):
            reference[name + "_station_m"] = foot.station if foot else None
            reference[name + "_offset_m"] = foot.offset if foot else None
    return dict(
        t=session.elapsed_ms / 1000,
        ego=_pose(ego),
        npc=_pose(actor),
        gap=session.cutin_gap
        if session.scenario == "cutin"
        else longitudinal(ego["position"], actor["position"], session.engines.yaw),
        **reference,
        speed=ego["bus"]["longitudinal_speed_mps"],
        brake=session.applied.brake,
        throttle=session.applied.throttle,
        steering_rad=session.applied.steering_rad,
        contacts=sum(w["contact"] for w in ego["wheels"])
        if all("contact" in w for w in ego["wheels"])
        else None,
    )


def _policy(session, braking):
    """State feedback driver. A reference run looks four metres along its directed path."""
    doc = session.maneuver
    yaw = session.engines.yaw
    pose = session.vehicle
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = np.asarray(pose["position"][:2]) - session.engines.spawn[:2]
    if getattr(session, "traffic", None):
        start = session.traffic.doc["ego"]
        yaw = start["yaw_rad"]
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = pose["position"][0] - start["x_m"], pose["position"][1] - start["y_m"]
    # Yaw is invariant to quaternion scale. The homogeneous expression avoids
    # a BLAS norm whose reduction order can change the last bits of a command.
    x, y, z, w = map(float, pose["orientation"])
    heading = math.atan2(2 * (x * y + z * w), w * w + x * x - y * y - z * z)
    lateral = dy * c - dx * s
    if session.route:
        foot = session.ego_reference
        yaw = session.route.at(min(foot.station + 4.0, session.route.end))[2]
        lateral = foot.offset
    angle = math.remainder(heading - yaw, 2 * math.pi)
    steering = float(np.clip(-0.65 * angle - 0.09 * lateral, -0.36, 0.36))
    target_speed = doc["speed_mps"] + (3 if session.trigger_ms is None else 0)
    if getattr(session, "traffic", None) and session.traffic.merges:
        target_speed = min(
            a["speed_mps"] + (0 if k in session.traffic.started else 3)
            for k, a in session.traffic.merges.items()
        )
    delta = target_speed - pose["bus"]["longitudinal_speed_mps"]
    if braking and session.elapsed_ms >= doc["early_brake_s"] * 1000 - 1e-7:
        return dict(steering_rad=steering, throttle=0.0, brake=0.72)
    return dict(
        steering_rad=steering,
        throttle=min(0.65, max(0.0, delta * 0.25)),
        brake=min(0.5, max(0.0, -delta * 0.15)),
    )


def _trial(engines, doc, braking):
    # No user controller or observation collection: the two reference policies
    # feed off actual vehicle state at the control rate through the usual delay.
    frames = []
    session = Session(
        replace(engines, controller="external", controller_factory=None),
        "cutin",
        maneuver=doc,
        sensors=False,
        on_physics_sample=lambda s: frames.append(comparison_frame(s)),
    )
    try:
        for _ in range(math.ceil(doc["duration_s"] * 1000 / session.tick_ms)):
            session.advance({"control": _policy(session, braking)})
            if session.terminal:
                break
        events = [
            {
                k: event[k]
                for k in (
                    "type",
                    "time_s",
                    "projected_center_gap_m",
                    "unsupported_xy_m",
                    "query_time_s",
                    "station_m",
                    "end_m",
                    "route_center_gap_m",
                )
                if k in event
            }
            for event in session.journal["events"]
        ]
        actuation = list(session.journal["actuation"])
        if braking:
            command = next(
                (x for x in actuation if x["generated_time_s"] >= doc["early_brake_s"] - 1e-9), None
            )
            if command:
                events.append({"type": "brake_command", "time_s": command["generated_time_s"]})
                if command["effective_time_s"] is not None:
                    events.append({"type": "brake_applied", "time_s": command["effective_time_s"]})
        regulator = next(
            (
                x
                for x in actuation
                if x["value"]["brake"]
                and x["effective_time_s"] is not None
                and (not braking or x["generated_time_s"] < doc["early_brake_s"] - 1e-9)
            ),
            None,
        )
        if regulator:
            events.append({"type": "speed_regulation", "time_s": regulator["effective_time_s"]})
        return dict(
            frames=frames,
            events=sorted(events, key=lambda event: event["time_s"]),
            min_gap=min((f["gap"] for f in frames if f["gap"] is not None), default=None),
            termination=session.terminal,
            trajectory_sha256=sha256(
                json.dumps(
                    list(session.journal["physics_samples"]), allow_nan=False, separators=(",", ":")
                ).encode()
            ).hexdigest(),
        )
    finally:
        session.close()


def compare(world, payload):
    fields(payload, ("maneuver", "name"))
    name = payload.get("name", "旁车切入")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80 or not name.isprintable():
        raise RequestError("请使用 1 到 80 个可显示字符为场景命名。")
    doc = maneuver_document(payload.get("maneuver", {}))
    if world.prepare().engines is None:
        raise RequestError("当前世界未就绪", 503)
    if not _COMPARE.acquire(blocking=False):
        raise RequestError("另一组对照正在运行，请稍后重试", 409)
    try:
        runs = {}
        for key in ("approach", "early_brake"):
            runs[key] = _trial(world.engines, doc, key == "early_brake")
            if runs[key]["termination"] != "scenario_complete":
                raise ComparisonStopped(world, doc, name.strip(), runs, key)
    finally:
        _COMPARE.release()
    n = 0
    for a, b in zip(runs["approach"]["frames"], runs["early_brake"]["frames"]):
        if a["t"] > doc["early_brake_s"]:
            break
        if a != b:
            raise RequestError("制动前两组物理状态已分叉，无法比较", 409)
        n += 1
    return dict(
        schema="roadworld.comparison.v1",
        world=world.key,
        version=world.version,
        kind="local",
        scenario="cutin",
        name=name.strip(),
        policy="state_feedback",
        inputs=doc,
        matched_prefix_samples=n,
        simulator=world.status["physics"]["backend"],
        physics_step_s=PHYSICS_MS / 1000,
        control_step_s=CONTROL_MS / 1000,
        actuator_delay_s=ACTUATOR_DELAY_MS / 1000,
        dt=PHYSICS_MS / 1000,
        gap_basis=gap_basis(doc),
        actor_half_extents=FRONT_HALF_EXTENTS,
        runs=runs,
    )


def replay_camera(world, report, params, *, coverage_out=None):
    if report["version"] != world.version or report["world"] != world.key:
        raise RequestError("回放与当前道路版本不匹配", 409)
    run = choice(params.get("case", ["approach"])[0], "case", tuple(report["runs"]))
    try:
        index = int(params["frame"][0])
    except (KeyError, ValueError) as error:
        raise RequestError("expected a sample index") from error
    frames = report["runs"][run]["frames"]
    if not 0 <= index < len(frames):
        raise RequestError("sample outside this run", 404)
    f = frames[index]
    view = choice(params.get("view", ["chase"])[0], "view", VIEWS)
    ego = pose_matrix(f["ego"][:3], f["ego"][3:])
    npc = pose_matrix(f["npc"][:3], f["npc"][3:])
    engines = world.prepare().engines
    if engines is None:
        raise RequestError("当前渲染器未就绪", 503)
    override = view_camera(ego, view)
    jpeg, meta = engines.render_camera(
        engines.recorded_time_origin_s + f["t"],
        ego,
        npc,
        override,
        None,
        front_size=tuple(report["actor_half_extents"]),
    )
    if coverage_out is not None:
        camera = engines.status.get("camera", {})
        coverage_out.update(
            {
                k: meta["coverage"][k]
                for k in (
                    "background_depth_fraction",
                    "supported_rgb_fraction",
                    "angular_sky_fraction",
                    "contact_projection_fraction",
                    "context_fraction",
                    "parallax_fraction",
                    "views",
                )
                if k in meta["coverage"]
            },
            **{
                k: camera[k]
                for k in ("provider", "appearance_sha256", "checkpoint_sha256", "asset_sha256", "scenery_sha256")
                if k in camera
            },
            time_s=f["t"],
            view=view,
            case=run,
            actor_visible_bounds=meta["actor_visible_bounds"],
        )
    pose = np.asarray(meta["world_from_camera"])
    top = npc[:3, 3] + npc[:3, 2] * report["actor_half_extents"][2]
    projection = np.asarray(meta["K"]) @ pose[:3, :3].T @ (top - pose[:3, 3])
    visible = projection[2] > 0.1 and meta["actor_visible_pixels"].get("1", 0) > 0
    anchor = (projection[:2] / projection[2] / [meta["width"], meta["height"]]).tolist() if visible else None
    return jpeg, anchor
