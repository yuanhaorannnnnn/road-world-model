"""Fixed-step ownership of a road simulation, vehicle and delivered observations."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import json
import logging
import math
from threading import Event, RLock, Thread
from time import monotonic
from typing import Callable
from uuid import uuid4
import zlib

import numpy as np

from .protocol import (NEUTRAL, ROAD_AXES, RequestError, VehicleControl,
                       choice, control_request, fields, number, sensor_header, simulation_header)
from .recording import CameraRecording
from .scenarios import SCENARIOS, scenario_actors
from .scenario_editor import covered_height, lead_actor


PHYSICS_MS = 10
CONTROL_MS = 50
SYNC_TICK_MS = 100
ACTUATOR_DELAY_MS = 30
CAMERA_PERIOD_MS = 100
CAMERA_EXPOSURE_MS = 20
CAMERA_DELAY_MS = 20
LIDAR_PERIOD_MS = 100
LIDAR_DELAY_MS = 30
SENSOR_TIMING_MS = {
    # period, acquisition duration, delivery delay
    "camera": (CAMERA_PERIOD_MS, CAMERA_EXPOSURE_MS, CAMERA_DELAY_MS),
    "lidar": (LIDAR_PERIOD_MS, LIDAR_PERIOD_MS, LIDAR_DELAY_MS),
}
EGO_VEHICLE_ID = 2
EGO_HALF_EXTENTS = (2.25, 0.86, 0.46)
BRANCH_TICK = 40
ARCHIVED_TRACES = 8
TRACE_WINDOW_S = 60
POSE_WINDOW_STEPS = 64
VIEWS = ("chase", "cockpit")
LOG = logging.getLogger(__name__)


class Retained(deque):
    def __init__(self, capacity):
        super().__init__(maxlen=capacity)
        self.dropped = 0

    def append(self, value):
        if len(self) == self.maxlen:
            self.dropped += 1
        super().append(value)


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
    front_spawn: tuple | None
    yaw: float = 0.0
    recorded_time_origin_s: float = 0.0
    controller: str = "manual"
    controller_factory: Callable | None = None


class Session:
    def __init__(self, engines, scenario="straight", view="chase", *, synchronous_mode=False, asynchronous_mode=False,
                 recording_root=None, editor=None):
        self.engines = engines
        self.synchronous_mode = synchronous_mode
        self.asynchronous_mode = asynchronous_mode
        self.async_paused = False
        self.tick_ms = SYNC_TICK_MS if synchronous_mode else CONTROL_MS
        self.session_id = uuid4().hex
        self.lock = RLock()
        self.previous_traces = {}
        self.closed = False
        self.recording_root = recording_root
        self.recording = None
        self.editor = editor
        self.physics, actors = self._new_physics(scenario)
        try:
            state = self._scenario_state(self.physics.state(), actors)
            self._start(scenario, view, state, actors, controller=self._new_controller())
        except Exception:
            self.physics.close()
            raise
        self._stop_background = Event()
        self._worker = None
        if asynchronous_mode:
            self._worker = Thread(target=self._run_background, name=f"roadworld-{self.session_id}", daemon=True)
            self._worker.start()

    def _new_physics(self, scenario):
        if scenario == "editor":
            if self.editor is None:
                raise RequestError("no editable scenario in this session")
            ego = self.editor["ego"]
            clearance = self.engines.spawn[2] - self.engines.height_at(*self.engines.spawn[:2])
            z = covered_height(self.engines.height_at, ego) + clearance
            actor = lead_actor(self.editor, self.engines.height_at)
            if math.dist(actor.position[:2], (ego["x_m"], ego["y_m"])) < 4.5:
                raise RequestError("vehicle spawn separation must be at least 4.5 m")
            return self.engines.physics_factory(
                (actor,), ego_pose=((ego["x_m"], ego["y_m"], z), ego["yaw_rad"])
            ), (actor,)
        actors = scenario_actors(scenario, self.engines.front_spawn, self.engines.yaw)
        return self.engines.physics_factory(actors), actors

    def close(self):
        self._stop_background.set()
        if self._worker is not None:
            self._worker.join()
        with self.lock:
            if self.closed:
                return
            self._finish_recording("session_closed")
            self.physics.close()
            self.closed = True
            recording = self.recording
        if recording:
            recording.wait()

    def _run_background(self):
        interval = self.tick_ms / 1000
        delay = interval
        while not self._stop_background.wait(delay):
            started = monotonic()
            with self.lock:
                if self._stop_background.is_set():
                    return
                if not self.async_paused and self.terminal is None:
                    self._tick(None)
            delay = max(0.001, interval - (monotonic() - started))

    def _new_controller(self):
        if self.engines.controller_factory is None:
            return None
        controller = self.engines.controller_factory()
        if not callable(controller):
            raise TypeError("control source factory must return a callable")
        return controller

    @staticmethod
    def _scenario_state(state, actors):
        state.validate()
        if any(actor.id not in state.actors for actor in actors):
            raise ValueError("simulator did not initialize the scenario actors")
        return state

    def _start(self, scenario, view, state, actors, *, controller=None):
        self.run_id = uuid4().hex
        self.scenario = scenario
        self.initial_view = self.view = view
        self.tick = self.elapsed_ms = 0
        self.error = self.terminal = None
        self.requested = self.applied = NEUTRAL
        self.scenario_actors = actors
        self.front_actor = actors[0] if actors else None
        self.scenario_result = ({"brake_time_s": None, "stop_position_m": None, "min_center_distance_m": None,
                                 "collision": False} if scenario == "editor" else None)
        self.actor_speed_mps = self.front_actor.speed_mps if self.front_actor else 0.0
        self.actor_lateral_offset_m = 0.0
        self.actor_goal_y = self.front_actor.position[1] if self.front_actor else 0.0
        self.manual = self.asynchronous_mode or self.engines.controller != "manual"
        self.controller = controller
        self.controller_sequence = 0
        self.actuation_queue = []
        self.actuation_order = 0
        self.requested_key = (-1.0, 0)
        self.applied_key = (-1.0, 0)
        self.pending_observations = deque()
        self.sequence = dict.fromkeys(SENSOR_TIMING_MS, 0)
        self.delivered = {kind: deque(maxlen=8) for kind in SENSOR_TIMING_MS}
        frame_limit = 1000 * TRACE_WINDOW_S // self.tick_ms
        sample_limit = 1000 * TRACE_WINDOW_S // PHYSICS_MS + 1
        self.active_contacts = set()
        self.journal = {key: Retained(limit) for key, limit in (
            ("commands", frame_limit), ("actuation", frame_limit + 3), ("frames", frame_limit),
            ("observations", 1000 * TRACE_WINDOW_S // CAMERA_PERIOD_MS * 2 + 2), ("physics_samples", sample_limit),
            ("skipped_observations", frame_limit), ("events", 256),
        )}
        self.wheel_stamps = deque(maxlen=POSE_WINDOW_STEPS)
        self.initial_snapshot = self._read_physics(state)

    def _require_run(self, run_id):
        if self.closed:
            raise RequestError("session is closed", 404)
        if run_id is not None and run_id != self.run_id:
            raise RequestError("run_id no longer matches this session", 409)

    def start_recording(self, payload):
        fields(payload, ("view", "run_id"))
        with self.lock:
            self._require_run(payload.get("run_id"))
            if self.terminal:
                raise RequestError(f"run is stopped: {self.terminal}", 409)
            if self.recording_root is None:
                raise RequestError("camera recording is unavailable", 503)
            view = choice(payload.get("view", self.view), "view", VIEWS)
            if self.recording and self.recording.active:
                if view != self.recording.view:
                    raise RequestError("the recording camera is fixed for this run", 409)
                return self.snapshot()
            if self.recording and self.recording.snapshot()["status"] == "saving":
                raise RequestError("the previous recording is still being saved", 409)
            try:
                self.recording = CameraRecording(
                    self.recording_root, session_id=self.session_id, run_id=self.run_id,
                    scenario=self.scenario, view=view, start_time_s=self.elapsed_ms / 1000,
                    road_id=self.engines.status.get("road", {}).get("id"))
            except OSError as error:
                LOG.exception("Unable to start camera recording")
                raise RequestError("could not open camera recording directory", 503) from error
            self.view = view
            return self.snapshot()

    def _finish_recording(self, reason):
        if self.recording:
            self.recording.finish(self.elapsed_ms / 1000, reason)

    def finish(self, payload):
        fields(payload, ("run_id",))
        with self.lock:
            self._require_run(payload.get("run_id"))
            if not self.terminal:
                self.terminal = "task_finished"
                self.journal["events"].append({"type": self.terminal, "time_s": self.elapsed_ms / 1000})
            self._finish_recording(self.terminal)
            return self.snapshot()

    def reset(self, payload):
        fields(payload, ("scenario", "view", "run_id"))
        with self.lock:
            self._require_run(payload.get("run_id"))
            scenario = choice(payload.get("scenario", self.scenario), "scenario", (*SCENARIOS, "editor"))
            view = choice(payload.get("view", self.view), "view", VIEWS)
            previous = self.trace()
            archive = zlib.compress(json.dumps(previous, allow_nan=False, separators=(",", ":")).encode(), level=1)
            replacement, actors = self._new_physics(scenario)
            try:
                state = self._scenario_state(replacement.state(), actors)
                controller = self._new_controller()
            except Exception:
                replacement.close()
                raise
            self._finish_recording("reset")
            old = self.physics
            self.physics = replacement
            self._start(scenario, view, state, actors, controller=controller)
            old.close()
            self.previous_traces[previous["run_id"]] = archive
            if len(self.previous_traces) > ARCHIVED_TRACES:
                self.previous_traces.pop(next(iter(self.previous_traces)))
            return self.snapshot()

    def _read_physics(self, state):
        vehicle = state.vehicle
        samples = self.journal["physics_samples"]
        self.vehicle = {"speed": vehicle["bus"]["speed_mps"], **vehicle}
        self.actor = None
        if self.front_actor:
            front = state.actors[self.front_actor.id]
            speed = 0.0
            if samples:
                previous = samples[-1]["actor"]["position"]
                speed = math.hypot(*(new - old for new, old in zip(front["position"][:2], previous[:2])))
                speed *= 1000 / PHYSICS_MS
            self.actor = {**front, "id": self.front_actor.id, "speed_mps": speed,
                          "target_speed_mps": self.actor_speed_mps}
        self.wheel_stamps.append((self.elapsed_ms, vehicle))
        samples.append({
            "time_s": self.elapsed_ms / 1000, "vehicle": {key: vehicle[key] for key in ("position", "orientation")},
            "actor": {key: self.actor[key] for key in ("position", "orientation")} if self.actor else None,
        })
        return {"vehicle": self.vehicle, "actor": self.actor}

    def _pose_at(self, time_s, actor=False):
        milliseconds = time_s * 1000
        sample_ms = math.floor((milliseconds + 1e-6) / PHYSICS_MS) * PHYSICS_MS
        stamps = self.journal["physics_samples"]
        index = (sample_ms - self.elapsed_ms) // PHYSICS_MS - 1
        if index < -min(POSE_WINDOW_STEPS, len(stamps)) or milliseconds > self.elapsed_ms + 1e-6:
            raise RuntimeError(f"missing pose for sample timestamp {time_s:.6f}s")
        entity = "actor" if actor else "vehicle"
        pose = stamps[index][entity]
        if index == -1 or abs(sample_ms - milliseconds) <= 1e-6:
            return pose_matrix(pose["position"], pose["orientation"])
        return interpolate_pose(pose, stamps[index + 1][entity], (milliseconds - sample_ms) / PHYSICS_MS)

    def _wheels_at_camera_midpoint(self, midpoint_ms):
        # Exposure settings put the current midpoint on the native integration grid.
        for stamp_ms, vehicle in reversed(self.wheel_stamps):
            if stamp_ms == midpoint_ms:
                wheels = vehicle["wheels"]
                return np.asarray([pose_matrix(wheel["position"], wheel["orientation"]) for wheel in wheels]).reshape(-1, 4, 4)
        raise RuntimeError(f"missing wheel poses at camera midpoint {midpoint_ms}ms")

    def _enqueue(self, control, generated_s, available_s, source):
        due_ms = math.ceil((available_s * 1000 + ACTUATOR_DELAY_MS - 1e-8) / PHYSICS_MS) * PHYSICS_MS
        self.actuation_order += 1
        request = {
            "sequence": self.actuation_order,
            "source": source,
            "request_tick": self.tick,
            "generated_time_s": generated_s,
            "available_time_s": available_s,
            "scheduled_effective_time_s": due_ms / 1000,
            "effective_time_s": None,
            "result": "queued",
            "value": control.as_dict(),
        }
        self.journal["actuation"].append(request)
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
        if self.front_actor is None:
            return
        x, y, _ = self.actor["position"]
        yaw = self.front_actor.yaw
        forward_x, forward_y = math.cos(yaw), math.sin(yaw)
        current_lateral = (y if self.scenario == "editor" else
                           y - (x - self.front_actor.position[0]) * math.tan(yaw))
        lateral_delta = 0 if self.scenario == "editor" else self.actor_goal_y - current_lateral
        lateral_delta = float(np.clip(lateral_delta, -0.02, 0.02))
        if self.actor_speed_mps == 0 and abs(lateral_delta) < 1e-7:
            return
        distance = self.actor_speed_mps * PHYSICS_MS / 1000
        if self.scenario == "editor" and self.elapsed_ms > self.editor["brake"]["time_s"] * 1000 + 1e-7:
            if self.scenario_result["brake_time_s"] is None:
                self.scenario_result["brake_time_s"] = self.elapsed_ms / 1000
                self.journal["events"].append({"type": "lead_brake", "time_s": self.elapsed_ms / 1000})
            acceleration = self.editor["brake"]["deceleration_mps2"]
            braking_dt = min(PHYSICS_MS / 1000, self.actor_speed_mps / acceleration)
            speed = max(0.0, self.actor_speed_mps - acceleration * braking_dt)
            distance = (self.actor_speed_mps + speed) * braking_dt / 2
            self.actor_speed_mps = speed if speed > 1e-9 else 0.0
        x += distance * forward_x
        y += distance * forward_y + lateral_delta
        height = self.engines.height_at(x, y)
        if height is None:
            self.actor_speed_mps = 0.0
            self.actor_goal_y = current_lateral
            self.journal["events"].append({"type": "actor_outside_contact_domain", "time_s": self.elapsed_ms / 1000})
            if self.scenario == "editor":
                self.terminal = "lead_outside_contact_domain"
            return
        self.physics.set_actor_target(self.front_actor.id, (x, y, height + self.front_actor.half_extents[2]), yaw)

    def _record_contacts(self):
        groups = {}
        for contact in self.vehicle["chassis_contacts"]:
            pair = (contact["other"], contact["actor_id"])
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
                    "actor_id": contact["actor_id"],
                    "contact": contact,
                    "contacts": contacts,
                }
                self.journal["events"].append(event)
        self.active_contacts = active

    def _observe(self, kind, start_ms, end_ms, delay_ms, data, **metadata):
        self.sequence[kind] += 1
        sequence = self.sequence[kind]
        delivery_ms = end_ms + delay_ms
        stamp = {
            **metadata,
            **sensor_header(self.session_id, self.run_id, kind, sequence, start_ms, end_ms, delivery_ms),
            "url": f"/api/sessions/{self.session_id}/{kind}?sequence={sequence}&run_id={self.run_id}",
        }
        device = metadata.get("device_id") or kind
        stamp["sensor_id"] = f'{device}:{metadata["view"]}' if kind == "camera" else device
        if kind == "camera" and self.recording:
            self.recording.append(stamp, data)
        if kind == "lidar":
            stamp["preview_url"] = stamp["url"] + "&format=png"
        entry = {"device": kind, "delivered": False, **stamp}
        self.pending_observations.append((delivery_ms, kind, stamp, data, entry))
        self.journal["observations"].append(entry)

    def _run_camera(self, start, end):
        midpoint_ms = (start + end) // 2
        midpoint_s = midpoint_ms / 1000
        ego_pose = self._pose_at(midpoint_s)
        actor_pose = self._pose_at(midpoint_s, actor=True) if self.front_actor else None
        camera_override = chase_camera(ego_pose) if self.view == "chase" else None
        wheel_poses = self._wheels_at_camera_midpoint(midpoint_ms) if camera_override is not None else None
        picture, metadata = self.engines.render_camera(
            self.engines.recorded_time_origin_s + midpoint_s, ego_pose, actor_pose, camera_override, wheel_poses
        )
        return picture, dict(view=self.view, pose_time_s=midpoint_s, exposure_model="midpoint_global", **metadata)

    def _front_pose_at(self, time_s):
        return self._pose_at(time_s, actor=True)

    def _run_lidar(self, start, end):
        scan = self.engines.render_lidar(
            start / 1000, end / 1000, self._pose_at,
            self._front_pose_at if self.front_actor else None
        )
        return scan, {
            "device_id": scan.get("device_id"), "world_from_ego_at_start": self._pose_at(start / 1000).tolist(),
        }

    def _deliver_ready(self):
        pending = deque()
        for observation in self.pending_observations:
            delivery_ms, kind, stamp, data, entry = observation
            if delivery_ms <= self.elapsed_ms:
                self.delivered[kind].append((stamp, data))
                entry["delivered"] = True
            else:
                pending.append(observation)
        self.pending_observations = pending

    def _substep(self, batch_horizon_ms):
        self._apply_queued_control()
        self._drive_actor()
        state = self.physics.step(self.applied, PHYSICS_MS / 1000)
        self.elapsed_ms += PHYSICS_MS
        state.validate()
        self._read_physics(state)
        self._record_contacts()
        if self.scenario_result is not None:
            self._measure_editor()
        self._deliver_ready()
        for kind, render in (("camera", self._run_camera), ("lidar", self._run_lidar)):
            period, exposure, delay = SENSOR_TIMING_MS[kind]
            if not self.terminal and (self.elapsed_ms - exposure) % period == 0:
                self._sample(kind, render, self.elapsed_ms - exposure, period, delay, batch_horizon_ms)

    def _measure_editor(self):
        result = self.scenario_result
        distance = math.dist(self.vehicle["position"][:2], self.actor["position"][:2])
        previous = result["min_center_distance_m"]
        result["min_center_distance_m"] = distance if previous is None else min(previous, distance)
        result["collision"] |= any(item["actor_id"] == self.front_actor.id
                                   for item in self.vehicle["chassis_contacts"])
        if (self.terminal is None and result["brake_time_s"] is not None
                and result["stop_position_m"] is None and self.actor["speed_mps"] < 1e-8):
            result["stop_position_m"] = list(self.actor["position"])
        if self.terminal is None and self.elapsed_ms > self.editor["duration_s"] * 1000 + 1e-7:
            self.terminal = "scenario_complete"

    def _sample(self, kind, render, start, period, delay, batch_horizon_ms):
        end = self.elapsed_ms
        recording_camera = kind == "camera" and self.recording and self.recording.active
        if (self.controller is None and not recording_camera and batch_horizon_ms is not None
                and end + period + delay <= batch_horizon_ms):
            self.journal["skipped_observations"].append({
                "device": kind, "sample_start_s": start / 1000,
                "sample_end_s": end / 1000, "reason": "intermediate_bulk_observation",
            })
            return
        try:
            data, metadata = render(start, end)
            self._observe(kind, start, end, delay, data, **metadata)
        except Exception as error:
            LOG.exception("Sensor %s failed in session %s at %.3fs", kind, self.session_id, end / 1000)
            self.error = f"{kind}: {error}"
            self.terminal = "sensor_failure"
            self.journal["events"].append({"type": self.terminal, "device": kind, "time_s": end / 1000, "error": str(error)})

    def advance(self, payload):
        if self.asynchronous_mode:
            raise RequestError("asynchronous sessions advance on the server; use /control", 409)
        return self._process_command(payload, asynchronous=False)

    def update_async(self, payload):
        if not self.asynchronous_mode:
            raise RequestError("the /control endpoint requires an asynchronous session", 409)
        return self._process_command(payload, asynchronous=True)

    def _process_command(self, payload, *, asynchronous):
        common = ("control", "actor", "view", "run_id", "generated_time_s", "available_time_s")
        fields(payload, common + (("paused",) if asynchronous else ("steps", "expected_tick", "observations")))
        steps = 0 if asynchronous else payload.get("steps", 1)
        if not asynchronous and (type(steps) is not int or not 1 <= steps <= 40):
            raise RequestError("steps must be an integer in [1, 40]")
        with self.lock:
            self._require_run(payload.get("run_id"))
            expected = payload.get("expected_tick")
            if expected is not None and (type(expected) is not int or expected != self.tick):
                raise RequestError(f"tick no longer matches, current tick is {self.tick}", 409)
            if self.terminal:
                raise RequestError(f"run is stopped: {self.terminal}", 409)
            paused = payload.get("paused", self.async_paused)
            if type(paused) is not bool:
                raise RequestError("paused must be a boolean")
            view = choice(payload.get("view", self.view), "view", VIEWS)
            if self.recording and self.recording.active and view != self.recording.view:
                raise RequestError("the recording camera is fixed for this run", 409)
            observations = choice(payload.get("observations", "all"), "observations", ("all", "latest"))
            if self.synchronous_mode and (steps != 1 or observations != "all"):
                raise RequestError("synchronous mode requires one step and all observations")
            batch_horizon_ms = self.elapsed_ms + steps * self.tick_ms if observations == "latest" else None
            now = self.elapsed_ms / 1000
            control = control_request(payload["control"]) if "control" in payload else None
            if control is not None and self.controller is not None:
                raise RequestError("this session uses a configured controller", 409)
            if control and control.gear == "reverse" and not getattr(self.physics, "supports_reverse", False):
                raise RequestError("the active simulator does not support reverse", 503)
            if control is None and ({"generated_time_s", "available_time_s"} & payload.keys()):
                raise RequestError("control timestamps require a control request")
            generated = number(payload.get("generated_time_s", now), "generated_time_s", 0.0, now)
            available = number(payload.get("available_time_s", now), "available_time_s", now, now + 1.0)
            actor_payload = payload.get("actor", {})
            fields(actor_payload, ("speed_mps", "lateral_offset_m"))
            if actor_payload and self.scenario == "editor":
                raise RequestError("the scenario controls the lead vehicle")
            if actor_payload and self.front_actor is None:
                raise RequestError("this scenario has no front actor to control")
            speed = number(actor_payload.get("speed_mps", self.actor_speed_mps), "speed_mps", 0.0, 20.0)
            lateral = number(
                actor_payload.get("lateral_offset_m", self.actor_lateral_offset_m), "lateral_offset_m", -3.5, 3.5
            )
            self.journal["commands"].append(
                {"tick": self.tick, "time_s": now, "input": {k: v for k, v in payload.items() if k != "run_id"}}
            )
            self.view = view
            self.async_paused = paused
            self.actor_speed_mps = speed
            self.actor_lateral_offset_m = lateral
            if "lateral_offset_m" in actor_payload:
                self.actor_goal_y = self.front_actor.position[1] + lateral
            if control is not None:
                self.manual = True
                self._enqueue(control, generated, available, "external")
            for _ in range(steps):
                self._tick(batch_horizon_ms)
                if self.terminal:
                    break
            return self.snapshot()

    def _plan_from_observations(self):
        camera = self.delivered["camera"]
        if not camera or camera[-1][0]["sequence"] == self.controller_sequence:
            return
        camera_stamp, jpeg = camera[-1]
        lidar = self.delivered["lidar"]
        tick_s = self.elapsed_ms / 1000
        try:
            decision = self.controller({
                **simulation_header(self.session_id, self.run_id), "tick": self.tick, "time_s": tick_s,
                "vehicle": deepcopy(self.vehicle),
                "camera": {"stamp": deepcopy(camera_stamp), "jpeg": jpeg},
                "lidar": deepcopy({**lidar[-1][1], **lidar[-1][0]}) if lidar else None,
            })
            control = control_request(decision.as_dict() if isinstance(decision, VehicleControl) else decision)
            if control.gear == "reverse" and not getattr(self.physics, "supports_reverse", False):
                raise ValueError("the active simulator does not support reverse")
        except Exception as error:
            LOG.exception("Configured controller failed in session %s", self.session_id)
            self.error = str(error)
            self.terminal = "controller_failure"
            self.journal["events"].append({"type": self.terminal, "time_s": tick_s, "error": self.error})
            return
        self.controller_sequence = camera_stamp["sequence"]
        self._enqueue(control, tick_s, tick_s, "controller")

    def _tick(self, batch_horizon_ms):
        if self.controller is not None:
            self._plan_from_observations()
            if self.terminal:
                self._finish_recording(self.terminal)
                return
        if not self.manual:
            turning = self.scenario == "branch" and self.elapsed_ms >= BRANCH_TICK * CONTROL_MS
            preset = VehicleControl(-0.08 if turning else 0.0, 0.50)
            if preset != self.requested:
                tick_s = self.elapsed_ms / 1000
                self._enqueue(preset, tick_s, tick_s, "preset")
        try:
            for _ in range(self.tick_ms // PHYSICS_MS):
                self._substep(batch_horizon_ms)
                if self.terminal:
                    break
            if self.terminal is None and self.engines.height_at(*self.vehicle["position"][:2]) is None:
                self.terminal = "outside_contact_domain"
                self.journal["events"].append({"type": self.terminal, "time_s": self.elapsed_ms / 1000})
        except Exception as error:
            LOG.exception("Physics failed in session %s at %.3fs", self.session_id, self.elapsed_ms / 1000)
            self.error = str(error)
            self.terminal = "physics_failure"
            self.journal["events"].append({"type": self.terminal, "time_s": self.elapsed_ms / 1000, "error": self.error})
        self.tick += 1
        self.journal["frames"].append(self._frame())
        if self.terminal:
            self._finish_recording(self.terminal)

    def _control_snapshot(self):
        return {"requested": self.requested.as_dict(), "applied": self.applied.as_dict(), "feedback": self.vehicle["bus"]}

    def _frame(self):
        return {"tick": self.tick, "time_s": self.elapsed_ms / 1000, "vehicle": self.vehicle,
                "actor": self.actor, "control": self._control_snapshot()}

    def _status(self):
        return {
            "ready": self.terminal is None, "terminal": self.terminal, "error": self.error,
            "contact_domain": "outside_valid_domain" if self.terminal == "outside_contact_domain" else "available",
        }

    def snapshot(self):
        with self.lock:
            self._require_run(None)
            return {
                **simulation_header(self.session_id, self.run_id), "scenario": self.scenario,
                "view": self.view, "control_source": self.engines.controller, **self._frame(),
                "capabilities": {"recording": self.recording_root is not None,
                                 "manual_control": self.engines.controller == "manual",
                                 "reverse": getattr(self.physics, "supports_reverse", False)},
                "synchronous_mode": self.synchronous_mode, "fixed_delta_seconds": self.tick_ms / 1000,
                "asynchronous_mode": self.asynchronous_mode, "paused": self.async_paused,
                "observations": {kind: queue[-1][0] if queue else None for kind, queue in self.delivered.items()},
                **({"scenario_result": self.scenario_result.copy()} if self.scenario_result is not None else {}),
                "events": list(self.journal["events"]), "trace_retention": self._trace_retention(), "status": self._status(),
                **({"recording": self.recording.snapshot()} if self.recording else {}),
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
            history = {key: list(entries) for key, entries in self.journal.items()}
            # Pending delivery and actuation can update these entries after the read lock is released.
            for key in ("actuation", "observations"):
                history[key] = [entry.copy() for entry in history[key]]
            return {
                "schema": "roadworld.trace.v1", **simulation_header(self.session_id, self.run_id),
                "engines": self.engines.status, "world_frame": ROAD_AXES,
                "physics_step_s": PHYSICS_MS / 1000, "control_step_s": self.tick_ms / 1000,
                "actuator_delay_s": ACTUATOR_DELAY_MS / 1000,
                "create": {"scenario": self.scenario, "view": self.initial_view,
                           "synchronous_mode": self.synchronous_mode, "asynchronous_mode": self.asynchronous_mode,
                           **({"editor": self.editor} if self.scenario_result is not None else {})},
                **({"scenario_result": self.scenario_result.copy()} if self.scenario_result is not None else {}),
                "initial": self.initial_snapshot,
                **history, "status": self._status(), "retention": self._trace_retention(),
            }

    def _trace_retention(self):
        dropped = {key: entries.dropped for key, entries in self.journal.items()}
        commands = self.journal["commands"]
        return {
            "window_s": TRACE_WINDOW_S,
            "complete": not any(dropped.values()), "replay_complete": not dropped["commands"],
            "earliest_retained_tick": self.journal["frames"][0]["tick"] if dropped["frames"] else 0,
            "earliest_command_tick": commands[0]["tick"] if commands else 0,
            "earliest_physics_time_s": self.journal["physics_samples"][0]["time_s"],
            "dropped": dropped,
        }
