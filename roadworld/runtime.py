"""Fixed-step ownership of a road simulation, vehicle and delivered observations."""

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import json
import logging
import math
from threading import RLock
from typing import Callable
from uuid import uuid4
import zlib

import numpy as np


PHYSICS_MS = 10
CONTROL_MS = 50
ACTUATOR_DELAY_MS = 30
CAMERA_PERIOD_MS = 100
CAMERA_EXPOSURE_MS = 20
CAMERA_DELAY_MS = 20
LIDAR_PERIOD_MS = 100
LIDAR_DELAY_MS = 30
STEERING_LIMIT_RAD = math.radians(30)
FRONT_VEHICLE_ID = 1
EGO_VEHICLE_ID = 2
FRONT_HALF_EXTENTS = (2.15, 0.88, 0.67)
EGO_HALF_EXTENTS = (2.25, 0.86, 0.46)
BRANCH_TICK = 40
ARCHIVED_TRACES = 8
TRACE_WINDOW_S = 60
SCENARIOS = ("straight", "branch", "collision")
VIEWS = ("chase", "cockpit")
LOG = logging.getLogger(__name__)


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class Retained(deque):
    def __init__(self, capacity):
        super().__init__(maxlen=capacity)
        self.dropped = 0

    def append(self, value):
        if len(self) == self.maxlen:
            self.dropped += 1
        super().append(value)


@dataclass(frozen=True)
class Commands:
    steering_rad: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0

    def as_dict(self):
        return vars(self).copy()


NEUTRAL = Commands()


def number(value, name, minimum, maximum):
    if type(value) not in (float, int) or not minimum <= value <= maximum:
        raise RequestError(f"{name} must be a number in [{minimum}, {maximum}]")
    return float(value)


def choice(value, name, choices):
    if value not in choices:
        raise RequestError(f"{name} must be one of {', '.join(choices)}")
    return value


def fields(payload, allowed):
    if not isinstance(payload, dict):
        raise RequestError("the JSON body must be an object")
    extra = payload.keys() - set(allowed)
    if extra:
        raise RequestError(f"unknown field: {min(extra)}")


def control_request(payload):
    fields(payload, ("steering_rad", "throttle", "brake"))
    return Commands(
        number(payload.get("steering_rad", 0.0), "steering_rad", -STEERING_LIMIT_RAD, STEERING_LIMIT_RAD),
        number(payload.get("throttle", 0.0), "throttle", 0.0, 1.0),
        number(payload.get("brake", 0.0), "brake", 0.0, 1.0),
    )


def pose_matrix(position, orientation):
    x, y, z, w = np.asarray(orientation, dtype=float) / np.linalg.norm(orientation)
    matrix = np.eye(4)
    matrix[:3, :3] = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    matrix[:3, 3] = position
    return matrix


def interpolate_pose(first, second, ratio):
    position = np.asarray(first["position"]) * (1 - ratio) + np.asarray(second["position"]) * ratio
    a, b = np.asarray(first["orientation"]), np.asarray(second["orientation"])
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    angle = math.acos(min(dot, 1.0))
    if angle < 1e-4:
        orientation = a * (1 - ratio) + b * ratio
    else:
        orientation = (a * math.sin((1 - ratio) * angle) + b * math.sin(ratio * angle)) / math.sin(angle)
    return pose_matrix(position, orientation)


def chase_camera(ego):
    forward = ego[:3, 0].copy()
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    center = ego[:3, 3]
    up = np.array([0.0, 0.0, 1.0])
    left = np.cross(up, forward)
    eye = center - 8.4 * forward + 1.82 * up + 1.65 * left
    optical_forward = center + 0.8 * forward - 0.30 * up - eye
    optical_forward /= np.linalg.norm(optical_forward)
    right = np.cross(optical_forward, up)
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((right, np.cross(optical_forward, right), optical_forward))
    matrix[:3, 3] = eye
    return matrix


@dataclass
class Engines:
    physics_factory: Callable
    height_at: Callable
    render_camera: Callable
    render_lidar: Callable
    status: dict
    spawn: tuple
    front_spawn: tuple
    yaw: float = 0.0
    recorded_time_origin_s: float = 0.0


class Session:
    def __init__(self, engines, scenario="straight", view="chase"):
        self.engines = engines
        self.session_id = uuid4().hex
        self.lock = RLock()
        self.previous_traces = {}
        self.closed = False
        self.physics = engines.physics_factory()
        try:
            self._start(scenario, view)
        except Exception:
            self.physics.close()
            raise

    def close(self):
        with self.lock:
            self.physics.close()
            self.closed = True

    def _start(self, scenario, view, state=None):
        self.run_id = uuid4().hex
        self.scenario = scenario
        self.initial_view = self.view = view
        self.tick = self.elapsed_ms = 0
        self.camera_sequence = self.lidar_sequence = 0
        self.error = self.terminal = None
        self.requested = self.applied = NEUTRAL
        self.actor_speed_mps = 0.0 if scenario == "collision" else 2.0
        self.actor_lateral_offset_m = 0.0
        self.actor_goal_y = self.engines.front_spawn[1]
        self.manual = False
        self.actuation_queue = []
        self.actuation_order = 0
        self.requested_key = (-1.0, 0)
        self.applied_key = (-1.0, 0)
        self.pending_observations = deque()
        self.delivered = {"camera": deque(maxlen=8), "lidar": deque(maxlen=8)}
        frame_limit = 1000 * TRACE_WINDOW_S // CONTROL_MS
        sample_limit = 1000 * TRACE_WINDOW_S // PHYSICS_MS + 1
        self.events = Retained(256)
        self.active_contacts = set()
        self.commands = Retained(frame_limit)
        self.actuation_log = Retained(frame_limit + 3)
        self.observation_log = Retained(frame_limit + 2)
        self.skipped_observations = Retained(frame_limit)
        self.history = Retained(frame_limit)
        self.physics_samples = Retained(sample_limit)
        self.pose_stamps = deque(maxlen=64)
        self.initial_snapshot = self._read_physics(state)

    def _require_run(self, run_id):
        if self.closed:
            raise RequestError("session is closed", 404)
        if run_id is not None and run_id != self.run_id:
            raise RequestError("run_id no longer matches this session", 409)

    def reset(self, payload):
        fields(payload, ("scenario", "view", "run_id"))
        with self.lock:
            self._require_run(payload.get("run_id"))
            scenario = choice(payload.get("scenario", self.scenario), "scenario", SCENARIOS)
            view = choice(payload.get("view", self.view), "view", VIEWS)
            previous = self.trace()
            archive = zlib.compress(json.dumps(previous, allow_nan=False, separators=(",", ":")).encode(), level=1)
            replacement = self.engines.physics_factory()
            try:
                state = replacement.state()
            except Exception:
                replacement.close()
                raise
            old = self.physics
            self.physics = replacement
            self._start(scenario, view, state)
            old.close()
            self.previous_traces[previous["run_id"]] = archive
            if len(self.previous_traces) > ARCHIVED_TRACES:
                self.previous_traces.pop(next(iter(self.previous_traces)))
            return self.snapshot()

    def _read_physics(self, vehicle=None):
        vehicle = self.physics.state() if vehicle is None else vehicle
        obstacles = vehicle.pop("obstacles")
        old_actor = self.pose_stamps[-1][2] if self.pose_stamps else None
        speed = 0.0
        if old_actor is not None:
            previous = old_actor["position"]
            current = obstacles[0]["position"]
            speed = math.hypot(current[0] - previous[0], current[1] - previous[1]) * 1000 / PHYSICS_MS
        self.vehicle = vehicle
        self.actor = {
            "id": FRONT_VEHICLE_ID,
            **obstacles[0],
            "speed_mps": speed,
            "target_speed_mps": self.actor_speed_mps,
        }
        self.pose_stamps.append((self.elapsed_ms, self.vehicle, self.actor))
        self.physics_samples.append({
            "time_s": self.elapsed_ms / 1000, "vehicle": {key: vehicle[key] for key in ("position", "orientation")},
            "actor": {key: self.actor[key] for key in ("position", "orientation")},
        })
        return {"vehicle": self.vehicle, "actor": self.actor}

    def _pose_at(self, time_s, actor=False):
        milliseconds = time_s * 1000
        stamps = tuple(self.pose_stamps)
        index = bisect_right(stamps, milliseconds + 1e-6, key=lambda stamp: stamp[0])
        if index == 0 or milliseconds > stamps[-1][0] + 1e-6:
            raise RuntimeError(f"missing pose for sample timestamp {time_s:.6f}s")
        previous = stamps[index - 1]
        pose_index = 2 if actor else 1
        if index == len(stamps) or abs(previous[0] - milliseconds) <= 1e-6:
            pose = previous[pose_index]
            return pose_matrix(pose["position"], pose["orientation"])
        following = stamps[index]
        return interpolate_pose(
            previous[pose_index], following[pose_index], (milliseconds - previous[0]) / (following[0] - previous[0])
        )

    def _wheels_at_camera_midpoint(self, midpoint_ms):
        # Exposure settings put the current midpoint on the native integration grid.
        for stamp_ms, vehicle, _ in reversed(self.pose_stamps):
            if stamp_ms == midpoint_ms:
                return np.stack([pose_matrix(wheel["position"], wheel["orientation"]) for wheel in vehicle["wheels"]])
        raise RuntimeError(f"missing wheel poses at camera midpoint {midpoint_ms}ms")

    def _enqueue(self, control, generated_s, available_s, source):
        due_ms = math.ceil((available_s * 1000 + ACTUATOR_DELAY_MS - 1e-8) / PHYSICS_MS) * PHYSICS_MS
        self.actuation_order += 1
        request = {
            "sequence": self.actuation_order,
            "source": source,
            "generated_time_s": generated_s,
            "available_time_s": available_s,
            "scheduled_effective_time_s": due_ms / 1000,
            "effective_time_s": None,
            "result": "queued",
            "value": control.as_dict(),
        }
        self.actuation_log.append(request)
        self.actuation_queue.append((due_ms, self.actuation_order, control, request))
        self.actuation_queue.sort(key=lambda item: (item[0], item[1]))
        key = self._request_key(request)
        if key > self.requested_key:
            self.requested_key, self.requested = key, control

    @staticmethod
    def _request_key(request):
        return request["generated_time_s"], request["sequence"]

    def _apply_queued_control(self):
        current = []
        while self.actuation_queue and self.actuation_queue[0][0] <= self.elapsed_ms:
            current.append(self.actuation_queue.pop(0))
        if not current:
            return
        _, _, control, latest = max(current, key=lambda item: self._request_key(item[3]))
        winner = self._request_key(latest)
        for _, _, _, request in current:
            if self._request_key(request) <= self.applied_key:
                request["result"] = "discarded_stale"
            elif request is latest:
                request["result"] = "applied"
                request["effective_time_s"] = self.elapsed_ms / 1000
            else:
                request["result"] = "superseded_same_step"
            request["processed_time_s"] = self.elapsed_ms / 1000
        if winner > self.applied_key:
            self.applied_key, self.applied = winner, control

    def _drive_actor(self):
        x, y, _ = self.actor["position"]
        forward_x, forward_y = math.cos(self.engines.yaw), math.sin(self.engines.yaw)
        current_lateral = y - (x - self.engines.front_spawn[0]) * math.tan(self.engines.yaw)
        lateral_delta = self.actor_goal_y - current_lateral
        lateral_delta = float(np.clip(lateral_delta, -0.02, 0.02))
        if self.actor_speed_mps == 0 and abs(lateral_delta) < 1e-7:
            return
        x += self.actor_speed_mps * PHYSICS_MS / 1000 * forward_x
        y += self.actor_speed_mps * PHYSICS_MS / 1000 * forward_y + lateral_delta
        height = self.engines.height_at(x, y)
        if height is None:
            self.actor_speed_mps = 0.0
            self.actor_goal_y = current_lateral
            self.events.append({"type": "actor_outside_contact_domain", "time_s": self.elapsed_ms / 1000})
            return
        self.physics.set_obstacle_target(0, (x, y, height + FRONT_HALF_EXTENTS[2]), self.engines.yaw)

    def _record_contacts(self):
        groups = {}
        for contact in self.vehicle["chassis_contacts"]:
            pair = (contact["other"], contact.get("obstacle_index"))
            groups.setdefault(pair, []).append(contact)
        active = self.active_contacts.intersection(groups)
        for pair, contacts in groups.items():
            contact = max(contacts, key=lambda item: math.hypot(*item["impulse"]))
            if pair not in active and math.hypot(*contact["impulse"]) > 1e-6:
                active.add(pair)
                event = {
                    "type": "chassis_collision",
                    "time_s": self.elapsed_ms / 1000,
                    "other": contact["other"],
                    "actor_id": FRONT_VEHICLE_ID if contact["other"] == "obstacle" else None,
                    "contact": contact,
                    "contacts": contacts,
                }
                self.events.append(event)
        self.active_contacts = active

    def _observe(self, kind, start_ms, end_ms, delay_ms, data, **metadata):
        counter = f"{kind}_sequence"
        sequence = getattr(self, counter) + 1
        setattr(self, counter, sequence)
        delivery_ms = end_ms + delay_ms
        stamp = {
            "sequence": sequence,
            "sample_start_s": start_ms / 1000,
            "sample_end_s": end_ms / 1000,
            "delivery_time_s": delivery_ms / 1000,
            "url": f"/api/sessions/{self.session_id}/{kind}?sequence={sequence}&run_id={self.run_id}",
            **metadata,
        }
        if kind == "lidar":
            stamp["preview_url"] = stamp["url"] + "&format=png"
        self.pending_observations.append((delivery_ms, kind, stamp, data))
        self.observation_log.append({"device": kind, "delivered": False, **stamp})

    def _run_camera(self):
        end = self.elapsed_ms
        start = end - CAMERA_EXPOSURE_MS
        midpoint_ms = (start + end) // 2
        midpoint_s = midpoint_ms / 1000
        ego_pose = self._pose_at(midpoint_s)
        actor_pose = self._pose_at(midpoint_s, actor=True)
        camera_override = chase_camera(ego_pose) if self.view == "chase" else None
        wheel_poses = self._wheels_at_camera_midpoint(midpoint_ms) if camera_override is not None else None
        picture, metadata = self.engines.render_camera(
            self.engines.recorded_time_origin_s + midpoint_s, ego_pose, actor_pose, camera_override, wheel_poses
        )
        self._observe(
            "camera", start, end, CAMERA_DELAY_MS, picture,
            view=self.view, pose_time_s=midpoint_s, exposure_model="midpoint_global", **metadata,
        )

    def _run_lidar(self):
        end = self.elapsed_ms
        start = end - LIDAR_PERIOD_MS
        scan = self.engines.render_lidar(
            start / 1000, end / 1000, self._pose_at, lambda time_s: self._pose_at(time_s, actor=True)
        )
        self._observe(
            "lidar", start, end, LIDAR_DELAY_MS, scan, device_id=scan.get("device_id"),
            world_from_ego_at_start=self._pose_at(start / 1000).tolist(),
        )

    def _deliver_ready(self):
        pending = deque()
        for delivery_ms, kind, stamp, data in self.pending_observations:
            if delivery_ms <= self.elapsed_ms:
                self.delivered[kind].append((stamp, data))
                for entry in reversed(self.observation_log):
                    if entry["device"] == kind and entry["sequence"] == stamp["sequence"]:
                        entry["delivered"] = True
                        break
            else:
                pending.append((delivery_ms, kind, stamp, data))
        self.pending_observations = pending

    def _substep(self, batch_horizon_ms):
        self._apply_queued_control()
        self._drive_actor()
        state = self.physics.step(
            throttle=self.applied.throttle,
            brake=self.applied.brake,
            steer=self.applied.steering_rad / STEERING_LIMIT_RAD,
            dt=PHYSICS_MS / 1000,
        )
        self.elapsed_ms += PHYSICS_MS
        self._read_physics(state)
        self._record_contacts()
        self._deliver_ready()
        if self.elapsed_ms % CAMERA_PERIOD_MS == CAMERA_EXPOSURE_MS:
            self._call_sensor("camera", self._run_camera, CAMERA_EXPOSURE_MS, CAMERA_PERIOD_MS, CAMERA_DELAY_MS, batch_horizon_ms)
        if self.terminal is None and self.elapsed_ms % LIDAR_PERIOD_MS == 0:
            self._call_sensor("lidar", self._run_lidar, LIDAR_PERIOD_MS, LIDAR_PERIOD_MS, LIDAR_DELAY_MS, batch_horizon_ms)

    def _call_sensor(self, name, render, exposure, period, delay, batch_horizon_ms):
        if batch_horizon_ms is not None and self.elapsed_ms + period + delay <= batch_horizon_ms:
            self.skipped_observations.append({
                "device": name, "sample_start_s": (self.elapsed_ms - exposure) / 1000,
                "sample_end_s": self.elapsed_ms / 1000, "reason": "intermediate_bulk_observation",
            })
            return
        try:
            render()
        except Exception as error:
            LOG.exception("Sensor %s failed in session %s at %.3fs", name, self.session_id, self.elapsed_ms / 1000)
            self.error = f"{name}: {error}"
            self.terminal = "sensor_failure"
            self.events.append({"type": self.terminal, "device": name, "time_s": self.elapsed_ms / 1000, "error": str(error)})

    def advance(self, payload):
        fields(payload, ("steps", "control", "actor", "view", "expected_tick", "run_id", "generated_time_s",
                         "available_time_s", "observations"))
        steps = payload.get("steps", 1)
        if type(steps) is not int or not 1 <= steps <= 40:
            raise RequestError("steps must be an integer in [1, 40]")
        with self.lock:
            self._require_run(payload.get("run_id"))
            expected = payload.get("expected_tick")
            if expected is not None and (type(expected) is not int or expected != self.tick):
                raise RequestError(f"tick no longer matches, current tick is {self.tick}", 409)
            if self.terminal:
                raise RequestError(f"run is stopped: {self.terminal}", 409)
            view = choice(payload.get("view", self.view), "view", VIEWS)
            observations = choice(payload.get("observations", "all"), "observations", ("all", "latest"))
            batch_horizon_ms = self.elapsed_ms + steps * CONTROL_MS if observations == "latest" else None
            now = self.elapsed_ms / 1000
            control = control_request(payload["control"]) if "control" in payload else None
            if control is None and ({"generated_time_s", "available_time_s"} & payload.keys()):
                raise RequestError("control timestamps require a control request")
            generated = number(payload.get("generated_time_s", now), "generated_time_s", 0.0, now)
            available = number(payload.get("available_time_s", now), "available_time_s", now, now + 1.0)
            actor_payload = payload.get("actor", {})
            fields(actor_payload, ("speed_mps", "lateral_offset_m"))
            speed = number(actor_payload.get("speed_mps", self.actor_speed_mps), "speed_mps", 0.0, 20.0)
            lateral = number(
                actor_payload.get("lateral_offset_m", self.actor_lateral_offset_m), "lateral_offset_m", -3.5, 3.5
            )
            self.commands.append(
                {"tick": self.tick, "time_s": now, "input": {k: v for k, v in payload.items() if k != "run_id"}}
            )
            self.view = view
            self.actor_speed_mps = speed
            self.actor_lateral_offset_m = lateral
            if "lateral_offset_m" in actor_payload:
                self.actor_goal_y = self.engines.front_spawn[1] + lateral
            if control is not None:
                self.manual = True
                self._enqueue(control, generated, available, "external")
            for _ in range(steps):
                if not self.manual:
                    preset = Commands(-0.08 if self.scenario == "branch" and self.tick >= BRANCH_TICK else 0.0, 0.50)
                    if preset != self.requested:
                        tick_s = self.elapsed_ms / 1000
                        self._enqueue(preset, tick_s, tick_s, "preset")
                try:
                    for _ in range(CONTROL_MS // PHYSICS_MS):
                        self._substep(batch_horizon_ms)
                        if self.terminal:
                            break
                    if self.terminal is None and self.engines.height_at(*self.vehicle["position"][:2]) is None:
                        self.terminal = "outside_contact_domain"
                        self.events.append({"type": self.terminal, "time_s": self.elapsed_ms / 1000})
                except Exception as error:
                    LOG.exception("Physics failed in session %s at %.3fs", self.session_id, self.elapsed_ms / 1000)
                    self.error = str(error)
                    self.terminal = "physics_failure"
                    self.events.append({"type": self.terminal, "time_s": self.elapsed_ms / 1000, "error": self.error})
                self.tick += 1
                self.history.append(
                    {"tick": self.tick, "time_s": self.elapsed_ms / 1000, "vehicle": self.vehicle,
                     "actor": self.actor, "control": self._control_snapshot()}
                )
                if self.terminal:
                    break
            return self.snapshot()

    def _control_snapshot(self):
        return {"requested": self.requested.as_dict(), "applied": self.applied.as_dict(), "feedback": self.vehicle["bus"]}

    def snapshot(self):
        with self.lock:
            self._require_run(None)
            return {
                "session_id": self.session_id, "run_id": self.run_id, "scenario": self.scenario,
                "view": self.view, "tick": self.tick, "time_s": self.elapsed_ms / 1000,
                "vehicle": self.vehicle, "actor": self.actor, "control": self._control_snapshot(),
                "observations": {kind: queue[-1][0] if queue else None for kind, queue in self.delivered.items()},
                "events": list(self.events), "trace_retention": self._trace_retention(), "status": {
                    "ready": self.terminal is None, "terminal": self.terminal, "error": self.error,
                    "contact_domain": "outside_valid_domain" if self.terminal == "outside_contact_domain" else "available",
                },
            }

    def observation(self, kind, sequence=None, run_id=None):
        with self.lock:
            self._require_run(run_id)
            for stamp, data in reversed(self.delivered[kind]):
                if sequence is None or sequence == stamp["sequence"]:
                    if kind == "lidar":
                        data = {**data, **stamp}
                    return data
            raise RequestError(f"no delivered {kind} observation at this sequence", 404)

    def trace(self, run_id=None):
        with self.lock:
            self._require_run(None)
            if run_id is not None and run_id != self.run_id:
                if run_id not in self.previous_traces:
                    raise RequestError("unknown run_id", 404)
                return json.loads(zlib.decompress(self.previous_traces[run_id]))
            return {
                "schema": "roadworld.trace.v1", "session_id": self.session_id, "run_id": self.run_id,
                "engines": self.engines.status, "world_frame": "+X forward, +Y left, +Z up",
                "physics_step_s": PHYSICS_MS / 1000, "control_step_s": CONTROL_MS / 1000,
                "actuator_delay_s": ACTUATOR_DELAY_MS / 1000,
                "create": {"scenario": self.scenario, "view": self.initial_view}, "initial": self.initial_snapshot,
                "commands": list(self.commands), "actuation": [item.copy() for item in self.actuation_log],
                "frames": list(self.history), "observations": [item.copy() for item in self.observation_log],
                "physics_samples": list(self.physics_samples), "skipped_observations": list(self.skipped_observations),
                "events": list(self.events), "status": self.snapshot()["status"], "retention": self._trace_retention(),
            }

    def _trace_retention(self):
        dropped = {
            "commands": self.commands.dropped, "actuation": self.actuation_log.dropped,
            "frames": self.history.dropped, "physics_samples": self.physics_samples.dropped,
            "observations": self.observation_log.dropped, "skipped_observations": self.skipped_observations.dropped,
            "events": self.events.dropped,
        }
        return {
            "window_s": TRACE_WINDOW_S,
            "complete": not any(dropped.values()), "replay_complete": not self.commands.dropped,
            "earliest_retained_tick": self.history[0]["tick"] if self.history.dropped else 0,
            "earliest_command_tick": self.commands[0]["tick"] if self.commands else 0,
            "earliest_physics_time_s": self.physics_samples[0]["time_s"],
            "dropped": dropped,
        }
