"""Materialize one branch by replaying a prefix into an independent native session."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import dist, cos, sin

import numpy as np

from .traffic_review import review
from .future_driver import Driver, replay_inputs
from .future_inputs import digest, state, recording_steps, verify_capture
from .protocol import RequestError
from .replay import comparison_frame
from .runtime import Session, PHYSICS_MS, SYNC_TICK_MS


def _pose(item):
    return [*item["position"], *item["orientation"]]


def _frame(s):
    if s.actor:
        frame = comparison_frame(s)
    else:
        frame = dict(
            t=s.elapsed_ms / 1000,
            ego=_pose(s.vehicle),
            npc=None,
            gap=None,
            speed=s.vehicle["bus"]["longitudinal_speed_mps"],
            throttle=s.applied.throttle,
            brake=s.applied.brake,
            steering_rad=s.applied.steering_rad,
            contacts=sum(int(w.get("contact", 0)) for w in s.vehicle["wheels"]),
        )
    frame["gear"] = s.applied.gear
    if s.traffic:
        frame["actors"] = {
            str(k): dict(pose=_pose(a), speed=a["speed_mps"], leader=a["leader"], gap=a["gap_m"])
            for k, a in s.actors.items()
        }
        if s.actor:
            ego = s.traffic.doc["ego"]
            x, y = s.vehicle["position"][:2]
            u, v = s.actor["position"][:2]
            frame["gap"] = (u - x) * cos(ego["yaw_rad"]) + (v - y) * sin(ego["yaw_rad"])
    frame["contact"] = bool(s.vehicle.get("chassis_contacts"))
    return frame


def participants(frames):
    """Pairwise distances in the ground plane and following inputs on the previous step."""
    result = {}
    for key in frames[0].get("actors", {}):
        nearest, time = min((dist(f["ego"][:2], f["actors"][key]["pose"][:2]), f["t"]) for f in frames)
        gaps = [f["actors"][key]["gap"] for f in frames if f["actors"][key]["gap"] is not None]
        result[key] = dict(
            min_centre_m=nearest,
            nearest_ms=round(time * 1000),
            min_following_gap_m=min(gaps) if gaps else None,
        )
    return result


def responses(parent, current):
    result = {}
    for key in current[0].get("actors", {}):
        changed = None
        maximum = 0.0
        for a, b in zip(parent, current):
            u, v = a["actors"][key]["pose"], b["actors"][key]["pose"]
            if u != v and changed is None:
                changed = round(a["t"] * 1000)
            maximum = max(maximum, dist(u[:2], v[:2]))
        result[key] = dict(first_pose_difference_ms=changed, max_displacement_m=maximum)
    return result


@dataclass
class Outcome:
    frames: list
    wheels: np.ndarray
    hashes: list
    inputs: list
    events: list
    scans: list
    verification: dict | None
    trajectory: str
    stop: str
    boundary: dict
    actions: list | None = None

    @property
    def end_ms(self):
        return (len(self.frames) - 1) * PHYSICS_MS

    def proof(self, ms):
        if ms > self.end_ms or ms < 0 or ms % PHYSICS_MS:
            raise RequestError("该分支在指定时刻没有物理采样。", 409)
        index = ms // PHYSICS_MS
        return dict(
            time_ms=ms,
            sample_count=index + 1,
            state_sha256=self.hashes[index].hex(),
            prefix_sha256=sha256(b"".join(self.hashes[: index + 1])).hexdigest(),
        )

    def brief(self):
        gap = [f["gap"] for f in self.frames if f["gap"] is not None]
        return dict(
            trajectory_sha256=self.trajectory,
            actuation_sha256=digest(self.inputs),
            root_sha256=self.proof(self.end_ms)["prefix_sha256"],
            events=self.events,
            **({"actions": self.actions} if self.actions else {}),
            scan_count=len(self.scans),
            scans_sha256=digest(self.scans),
            end_ms=self.end_ms,
            stop=self.stop,
            minimum_gap_m=min(gap) if gap else None,
            end_speed_mps=self.frames[-1]["speed"],
            live=self.verification,
            **({"participants": participants(self.frames)} if "actors" in self.frames[0] else {}),
        )

    def audit(self, parent, action):
        point = self.proof(action["at_ms"])
        command_ms = action["command_ms"]
        if point != parent.proof(action["at_ms"]):
            raise RequestError("分叉前的物理状态不同。拒绝比较。", 409)
        # This comparison includes wheel states, actor targets and delayed
        # commands up to, but not including, new requests at this boundary.
        if self.proof(command_ms) != parent.proof(command_ms) or self.boundary[
            "state_sha256"
        ] != parent.boundary_hash(command_ms):
            raise RequestError("控制周期间有差异，不能沿用父分支。", 409)
        changed = next(
            (
                i * PHYSICS_MS
                for i, (a, b) in enumerate(zip(parent.frames, self.frames))
                if a["ego"] != b["ego"] or a["npc"] != b["npc"] or a["speed"] != b["speed"]
            ),
            None,
        )
        changes = responses(parent.frames, self.frames)
        changed = min(
            (
                ms
                for ms in [changed, *(v["first_pose_difference_ms"] for v in changes.values())]
                if ms is not None
            ),
            default=None,
        )
        applied = next(
            (
                r
                for r in self.inputs
                if r["sequence"] > self.boundary["queued_before"] and r["effective_time_s"] is not None
            ),
            None,
        )
        same = parent.brief() == self.brief()
        return dict(
            **point,
            command_ms=command_ms,
            command_state_sha256=self.boundary["state_sha256"],
            inherited=self.boundary["pending"],
            effective_ms=round(applied["effective_time_s"] * 1000) if applied else None,
            first_motion_difference_ms=changed,
            **({"participants": changes} if changes else {}),
            same_run=same,
            common_until_ms=min(parent.end_ms, self.end_ms),
        )

    def boundary_hash(self, ms):
        key = self.boundary["clock"].get(ms)
        if key is None:
            raise RequestError("这个时刻不能再发出驾驶指令。", 409)
        return key


def simulate(engines, scene, schedule, *, focus_ms=None, range_factory=None, packets=None):
    frames = []
    wheels = []
    hashes = []

    def record(s):
        frames.append(_frame(s))
        wheels.append([_pose(w) for w in s.vehicle["wheels"]])
        hashes.append(bytes.fromhex(digest(state(s))))

    period = scene["period"]
    live = scene.get("history")
    commands, decisions = recording_steps(live) if live else ({}, {})
    controls = replace(
        engines, controller="external" if scene["manual_clock"] else "manual", controller_factory=None
    )
    if not schedule:
        raise RequestError("请给定起始策略。")
    first = schedule[0]["command_ms"]
    if first and (not live or first > live["until_ms"]):
        raise RequestError("缺少起点到分叉时刻的输入。", 409)
    # Sensor-demanding drivers request only causal scans. Visual playback is
    # re-rendered separately from the stored wheel and body poses.
    try:
        session = Session(
            controls,
            scene["scenario"],
            scene["view"],
            synchronous_mode=period == SYNC_TICK_MS,
            sensors=False,
            on_physics_sample=record,
            editor=scene.get("editor"),
            traffic=scene.get("traffic"),
            maneuver=scene.get("maneuver"),
        )
    except RequestError:
        raise
    except (ValueError, IndexError) as err:
        raise RequestError("没有可用的车辆起点或道路覆盖。请调整场景。", 422) from err
    head = None
    driver = None
    scans = []
    verified = None
    boundary = dict(clock={})
    focus = focus_ms if focus_ms is not None else schedule[-1]["command_ms"]
    try:
        while session.elapsed_ms < scene["duration_ms"] and not session.terminal:
            now = session.elapsed_ms
            if live and (now < first or now == first == live["until_ms"]):
                replay_inputs(session, commands.get(session.tick, ()), decisions.get(session.tick, ()))
                if now == live["until_ms"]:
                    verified = verify_capture(session, live)
            if now >= first:
                before = state(session)
                key = digest(before)
                boundary["clock"][now] = key
                if now == focus:
                    boundary.update(
                        state_sha256=key, pending=before["pending"], queued_before=session.actuation_order
                    )
                action = next(a for a in reversed(schedule) if a["command_ms"] <= now)
                if head is not action:
                    head = action
                    driver = Driver(
                        scene, action, session, scans, range_factory=range_factory, packets=packets
                    )
                control = driver.issue(session)
                if control is not None:
                    replay_inputs(session, [dict(control=control)], [])
            session._tick(None)
        if live and first == live["until_ms"] and not verified:
            raise RequestError("原始输入没有重放到暂停点，不能建立共同过去。", 409)
        if "state_sha256" not in boundary:
            raise RequestError("此分支在发令之前已结束。", 409)
        if session.terminal in ("sensor_failure", "physics_failure", "controller_failure"):
            raise RequestError("物理或观测组件运行失败。", 422)
        trajectory = sha256(
            json.dumps(
                list(session.journal["physics_samples"]), allow_nan=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        events = list(session.journal["events"])
        return Outcome(
            frames,
            np.asarray(wheels, dtype=np.float64),
            hashes,
            list(session.journal["actuation"]),
            events,
            scans,
            verified,
            trajectory,
            session.terminal or "horizon",
            boundary,
            review(scene["traffic"], frames, events) if session.traffic and session.traffic.programs else None,
        )
    finally:
        session.close()
