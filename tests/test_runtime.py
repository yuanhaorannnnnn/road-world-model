import concurrent.futures
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

from roadworld.api import Application, accepts_lidar_image
from roadworld.engines import open_engines
from roadworld.protocol import STEERING_LIMIT_RAD, WorldState
from roadworld.scenarios import FRONT_VEHICLE_ID
from roadworld.recording import CameraRecording
from roadworld.runtime import BRANCH_TICK, Engines, RequestError, Session


class RecordingPhysics:
    def __init__(self, actors):
        self.actors = actors
        self.ego_x = 0.0
        self.actor = [9.0, 0.0, 0.67]
        self.closed = False
        self.steps = []

    def state(self):
        vehicle = {
            "position": [self.ego_x, 0.0, 0.6], "orientation": [0.0, 0.0, 0.0, 1.0],
            "wheels": [{"position": [self.ego_x, 0.0, 0.2], "orientation": [0.0, 0.0, 0.0, 1.0]}] * 4,
            "bus": {"speed_mps": 0.0, "longitudinal_speed_mps": 0.0, "yaw_rate_rad_s": 0.0,
                    "front_steer_rad": 0.0, "gear": "forward",
                    "throttle": self.steps[-1][0] if self.steps else 0.0},
            "chassis_contacts": [],
        }
        front = {"position": self.actor, "orientation": [0.0, 0.0, 0.0, 1.0],
                 "half_extents": [2.15, 0.88, 0.67], "yaw": 0.0}
        return WorldState(vehicle, {actor.id: front for actor in self.actors})

    def step(self, control, dt):
        assert not self.closed
        self.steps.append((control.throttle, control.brake, control.steering_rad / STEERING_LIMIT_RAD, dt))
        self.ego_x += control.throttle * dt
        return self.state()

    def set_actor_target(self, actor_id, position, yaw):
        assert actor_id == FRONT_VEHICLE_ID
        self.actor = list(position)

    def close(self):
        self.closed = True


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.beam_positions = []
        self.camera_samples = []

        def camera(sample_time, ego, actor, override, wheels):
            self.camera_samples.append((sample_time, ego, actor, override, wheels))
            return b"camera", {}

        def lidar(start, end, ego_at, actor_at):
            time = start * 0.8 + end * 0.2
            self.beam_positions.append((time, ego_at(time)[0, 3], actor_at(time)[0, 3] if actor_at else None))
            return {"device_id": "test"}

        self.engines = Engines(
            RecordingPhysics, lambda x, y: 0, camera, lidar, {"ready": True}, (0, 0, .6), (9, 0, .67)
        )
        self.session = Session(self.engines, "collision")
        self.addCleanup(self.session.close)

    def test_solo_has_no_front_actor_and_no_wheel_count_requirement(self):
        session = Session(self.engines, "solo")
        self.addCleanup(session.close)
        reading = session.physics.state

        def wheel_less_state():
            world = reading()
            return WorldState({**world.vehicle, "wheels": []}, world.actors)

        with patch.object(session.physics, "state", side_effect=wheel_less_state):
            snap = session.advance({"steps": 3, "control": {}})
        self.assertTrue(snap["status"]["ready"])
        self.assertIsNone(snap["actor"])
        self.assertIsNone(self.camera_samples[-1][2])
        self.assertEqual((0, 4, 4), self.camera_samples[-1][-1].shape)
        self.assertIsNone(self.beam_positions[-1][-1])
        with self.assertRaises(RequestError):
            session.advance({"actor": {"speed_mps": 2}})
        self.assertIsNotNone(session.reset({"scenario": "straight"})["actor"])

    def test_delayed_control_and_observations(self):
        state = self.session.advance({"control": {"throttle": 0.8}, "available_time_s": 0.07})
        self.assertEqual(0.05, state["time_s"])
        self.assertEqual(0.8, state["control"]["requested"]["throttle"])
        self.assertEqual(0.0, state["control"]["applied"]["throttle"])
        self.assertEqual(0.04, state["observations"]["camera"]["delivery_time_s"])
        self.assertEqual(0.01, self.camera_samples[0][0])
        self.assertEqual((4, 4, 4), self.camera_samples[0][-1].shape)
        self.assertIsNone(state["observations"]["lidar"])
        self.assertEqual(b"camera", self.session.observation("camera", 1, state["run_id"]))
        state = self.session.advance({})
        self.assertIsNone(state["observations"]["lidar"])
        self.assertEqual([(0.020000000000000004, 0.0, 9.0)], self.beam_positions)
        self.assertEqual(0.0, state["control"]["applied"]["throttle"])
        state = self.session.advance({})
        self.assertEqual(0.8, state["control"]["feedback"]["throttle"])
        self.assertEqual((0.1, 0.13), tuple(state["observations"]["lidar"][key] for key in ("sample_end_s", "delivery_time_s")))
        self.assertEqual(10, sum(throttle == 0 for throttle, _, _, _ in self.session.physics.steps))
        self.assertEqual({0.01}, {dt for _, _, _, dt in self.session.physics.steps})

    def test_recording_keeps_bulk_camera_frames_and_finishes_on_reset(self):
        with TemporaryDirectory() as directory:
            session = Session(self.engines, recording_root=Path(directory))
            self.addCleanup(session.close)
            initial = session.snapshot()
            run_id = initial["run_id"]
            active = session.start_recording({"run_id": run_id, "view": "cockpit"})["recording"]
            self.assertEqual(active["id"], session.start_recording({"run_id": run_id})["recording"]["id"])
            with self.assertRaises(RequestError):
                session.advance({"view": "chase"})
            session.advance({"steps": 40, "observations": "latest"})
            reset = session.reset({"run_id": run_id})
            session.recording.wait()
            recording = session.snapshot()["recording"]
            self.assertEqual(("saved", "reset", 20), (recording["status"], recording["reason"], recording["frame_count"]))
            data = Path(recording["directory"])
            frames = [json.loads(line) for line in (data / "frames.jsonl").read_text().splitlines()]
            self.assertEqual(list(range(1, 21)), [frame["sequence"] for frame in frames])
            self.assertEqual({("road_world", 1, run_id, "camera:cockpit", "jpeg")},
                             {(frame["frame_id"], frame["protocol_version"], frame["run_id"],
                               frame["sensor_id"], frame["encoding"]) for frame in frames})
            self.assertTrue(all(frame["view"] == "cockpit" and (data / frame["file"]).read_bytes() == b"camera"
                                for frame in frames))
            second = session.start_recording({"run_id": reset["run_id"]})["recording"]
            self.assertNotEqual(active["id"], second["id"])
            finished = session.finish({"run_id": reset["run_id"]})
            self.assertEqual("task_finished", finished["status"]["terminal"])
            session.recording.wait()
            saved = session.snapshot()
            self.assertEqual("saved", saved["recording"]["status"])
            self.assertEqual(saved, session.finish({"run_id": reset["run_id"]}))
            with self.assertRaises(RequestError):
                session.advance({})

    def test_recording_does_not_wait_for_slow_disk_and_drains_before_download(self):
        writing = Event()
        release = Event()
        write_frame = CameraRecording._write_frame

        def delayed_write(recording, stamp, jpeg):
            writing.set()
            if not release.wait(5):
                raise OSError("test writer was never released")
            write_frame(recording, stamp, jpeg)

        with TemporaryDirectory() as directory, patch.object(CameraRecording, "_write_frame", delayed_write):
            session = Session(self.engines, recording_root=Path(directory))
            try:
                session.start_recording({})
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as worker:
                    batch = worker.submit(session.advance, {"steps": 20, "observations": "latest"})
                    try:
                        self.assertTrue(writing.wait(1))
                        self.assertEqual(20, batch.result(timeout=1)["tick"])
                        saving = session.finish({})["recording"]
                        self.assertEqual("saving", saving["status"])
                        self.assertNotIn("download_url", saving)
                    finally:
                        release.set()
                session.recording.wait()
                saved = session.snapshot()["recording"]
                self.assertEqual(("saved", 10), (saved["status"], saved["frame_count"]))
                self.assertIn("download_url", saved)
            finally:
                release.set()
                session.close()

    def test_stale_revision_and_parallel_control(self):
        run = self.session.snapshot()["run_id"]
        request = {"expected_tick": 0, "run_id": run}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(self.session.advance, request) for _ in range(2)]
            failures = [future.exception() for future in futures if future.exception()]
        self.assertEqual([409], [error.status for error in failures])
        state = self.session.reset({"run_id": run, "view": "cockpit"})
        self.assertTrue(all(item is None for item in state["observations"].values()))
        self.assertEqual(1, len(self.session.trace(run)["commands"]))
        with self.assertRaises(RequestError) as failure:
            self.session.observation("camera", 1, run)
        self.assertEqual(409, failure.exception.status)

    def test_synchronous_ticks_deliver_one_camera_frame_per_advance(self):
        app = Application(self.engines, self.engines.status)
        self.addCleanup(app.close)
        initial = app.create_session({"synchronous_mode": True, "scenario": "collision"})
        self.assertIs(initial["synchronous_mode"], True)
        self.assertEqual(0.1, initial["fixed_delta_seconds"])
        with app.session(initial["session_id"]) as session:
            for invalid in ({"steps": 2}, {"observations": "latest"}):
                with self.assertRaises(RequestError):
                    session.advance(invalid)
            self.assertEqual(0, session.snapshot()["tick"])
            self.assertEqual([], self.camera_samples)
            for tick in (1, 2, 3):
                state = session.advance({"expected_tick": tick - 1})
                self.assertEqual(tick, state["tick"])
                self.assertAlmostEqual(tick * 0.1, state["time_s"])
                self.assertEqual(tick * 10, len(session.physics.steps))
                camera = state["observations"]["camera"]
                self.assertEqual(tick, camera["sequence"])
                self.assertLessEqual(camera["delivery_time_s"], state["time_s"])
                self.assertEqual(b"camera", session.observation("camera", tick, state["run_id"]))
            self.assertEqual([0.01, 0.11, 0.21], [sample[0] for sample in self.camera_samples])
            self.assertEqual([], session.trace()["skipped_observations"])
            self.assertEqual(0.1, session.trace()["control_step_s"])
            self.assertIs(session.reset({})["synchronous_mode"], True)

    def test_asynchronous_session_advances_without_client_ticks(self):
        app = Application(self.engines, self.engines.status)
        self.addCleanup(app.close)
        with self.assertRaises(RequestError):
            app.create_session({"synchronous_mode": True, "asynchronous_mode": True})
        initial = app.create_session({"asynchronous_mode": True, "scenario": "collision"})
        self.assertIs(initial["asynchronous_mode"], True)
        self.assertEqual(0.05, initial["fixed_delta_seconds"])
        with app.session(initial["session_id"]) as session:
            with self.assertRaises(RequestError) as failure:
                session.advance({})
            self.assertEqual(409, failure.exception.status)
            deadline = monotonic() + 2
            while session.snapshot()["tick"] < 3 and monotonic() < deadline:
                sleep(0.01)
            paused = session.update_async({"paused": True})
            self.assertGreaterEqual(paused["tick"], 3)
            self.assertGreaterEqual(paused["observations"]["camera"]["sequence"], 2)
            self.assertEqual([], session.trace()["skipped_observations"])
            session.update_async({"control": {"throttle": 0.5}})
            sleep(0.12)
            self.assertEqual(paused["tick"], session.snapshot()["tick"])
            session.update_async({"paused": False})
            deadline = monotonic() + 2
            while session.snapshot()["control"]["applied"]["throttle"] == 0 and monotonic() < deadline:
                sleep(0.01)
            self.assertEqual(0.5, session.snapshot()["control"]["applied"]["throttle"])
        app.delete_session(initial["session_id"])
        self.assertFalse(session._worker.is_alive())
        self.assertTrue(session.physics.closed)

    def test_stale_generated_requests_cannot_overwrite_newer_control(self):
        self.session.advance({"control": {"throttle": .25}, "available_time_s": .15})
        self.session.advance({"control": {"throttle": .7}})
        state = self.session.advance({"steps": 3})
        self.assertEqual(.7, state["control"]["applied"]["throttle"])
        stale, latest = self.session.trace()["actuation"]
        self.assertEqual("discarded_stale", stale["result"])
        self.assertIsNone(stale["effective_time_s"])
        self.assertEqual(.18, stale["processed_time_s"])
        self.assertEqual(.08, latest["effective_time_s"])

    def test_preset_branch_same_prefix_and_bulk_sampling(self):
        states = []
        for scenario in ("straight", "branch"):
            session = Session(self.engines, scenario)
            self.addCleanup(session.close)
            session.advance({"steps": BRANCH_TICK, "observations": "latest"})
            session.advance({"steps": 2, "observations": "latest"})
            states.append(session.trace())
        straight, branch = states
        self.assertEqual(straight["frames"][:BRANCH_TICK], branch["frames"][:BRANCH_TICK])
        self.assertEqual(-0.08, branch["frames"][BRANCH_TICK]["control"]["applied"]["steering_rad"])
        self.assertEqual(0.0, straight["frames"][BRANCH_TICK]["control"]["applied"]["steering_rad"])
        self.assertGreater(len(branch["skipped_observations"]), 20)
        self.assertTrue(all(obs["delivered"] for obs in branch["observations"] if obs["delivery_time_s"] <= 2.1))

    def test_failed_renderer_terminates_with_explicit_status(self):
        def fail(*args):
            raise RuntimeError("missing trained scene")

        self.engines.render_camera = fail
        with self.assertLogs("roadworld.runtime", "ERROR"):
            state = self.session.advance({})
        self.assertEqual("sensor_failure", state["status"]["terminal"])
        self.assertIn("missing trained scene", state["status"]["error"])
        self.assertIsNone(state["observations"]["camera"])
        self.assertEqual(0.02, state["time_s"])

    @patch("roadworld.api.MAX_SESSIONS", 2)
    @patch("roadworld.api.RECENT_SESSION_S", 0)
    def test_session_eviction_protects_inflight_requests(self):
        app = Application(self.engines, self.engines.status)
        self.addCleanup(app.close)
        first = app.create_session({})["session_id"]
        second = app.create_session({})["session_id"]
        with app.session(first) as pinned:
            third = app.create_session({})["session_id"]
            self.assertEqual(0, pinned.snapshot()["tick"])
            with self.assertRaises(RequestError) as failure:
                with app.session(second):
                    self.fail("idle session should have been evicted")
            self.assertEqual(404, failure.exception.status)
        app.delete_session(third)
        self.assertIn(first, app.sessions)

    @patch("roadworld.api.MAX_SESSIONS", 1)
    @patch("roadworld.api.RECENT_SESSION_S", 0)
    def test_failed_replacement_keeps_idle_session(self):
        app = Application(self.engines, self.engines.status)
        self.addCleanup(app.close)
        first = app.create_session({})["session_id"]
        with patch.object(self.engines, "physics_factory", side_effect=RuntimeError("failed to load PhysX")):
            with self.assertRaises(RequestError) as failure:
                app.create_session({})
            self.assertEqual(503, failure.exception.status)
        with app.session(first) as prior:
            self.assertEqual(0, prior.snapshot()["tick"])

    @patch("roadworld.api.MAX_SESSIONS", 1)
    def test_recent_session_has_a_grace_period(self):
        app = Application(self.engines, self.engines.status)
        self.addCleanup(app.close)
        first = app.create_session({})["session_id"]
        with self.assertRaises(RequestError) as failure:
            app.create_session({})
        self.assertEqual(503, failure.exception.status)
        self.assertIn("recently", str(failure.exception))
        self.assertIn(first, app.sessions)

    @patch("roadworld.runtime.TRACE_WINDOW_S", 1)
    def test_rolling_trace_discloses_truncation_and_keeps_running(self):
        session = Session(self.engines, "collision")
        self.addCleanup(session.close)
        for _ in range(25):
            session.advance({"control": {"throttle": .4}})
        trace = session.trace()
        self.assertEqual(6, trace["retention"]["earliest_retained_tick"])
        self.assertEqual({"commands": 5, "frames": 5, "physics_samples": 25},
                         {key: trace["retention"]["dropped"][key] for key in ("commands", "frames", "physics_samples")})
        self.assertFalse(trace["retention"]["complete"])
        self.assertFalse(trace["retention"]["replay_complete"])
        self.assertEqual(1.3, session.advance({})["time_s"])
        session.reset({})
        self.assertEqual(6, session.trace(trace["run_id"])["retention"]["dropped"]["frames"])
        self.assertTrue(session.trace()["retention"]["complete"])

    def test_lidar_content_negotiation_keeps_json_default(self):
        self.assertTrue(accepts_lidar_image("image/avif,image/*;q=0.8,*/*;q=0.5"))
        self.assertFalse(accepts_lidar_image("image/*;q=0.0,*/*"))
        self.assertFalse(accepts_lidar_image("image/png, application/json"))
        self.assertFalse(accepts_lidar_image("*/*"))
        self.assertFalse(accepts_lidar_image(""))

    def test_lidar_pose_interpolates_native_substeps(self):
        self.session.advance({"steps": 4, "control": {"throttle": 1.0}, "actor": {"speed_mps": 1.0}})
        self.assertEqual(2, len(self.beam_positions))
        _, ego_x, actor_x = self.beam_positions[1]
        np.testing.assert_allclose([ego_x, actor_x], [0.09, 9.12])

    def test_corrupted_road_asset_is_rejected_before_engines_load(self):
        with TemporaryDirectory() as directory:
            package = Path(directory)
            filenames = ("calibration.json", "contact.npz", "coverage.npz", "surface.npz")
            intact = b"road bundle test contents"
            for name in filenames:
                (package / name).write_bytes(intact)
            manifest = {
                "schema_version": 1, "calibration": filenames[0],
                "contact": {"mesh": filenames[1], "coverage": filenames[2]},
                "lidar": {"surface": filenames[3]},
                "derived_sha256": {name: sha256(intact).hexdigest() for name in filenames},
            }
            (package / "manifest.json").write_text(json.dumps(manifest))
            (package / filenames[2]).write_bytes(intact + b"corruption")
            with self.assertLogs("roadworld.engines", "ERROR"):
                engines, status = open_engines(package, None, None, 480, 60)
            self.assertIsNone(engines)
            self.assertFalse(status["road"]["ready"])
            self.assertEqual("road: derived asset SHA-256 mismatch: coverage.npz", status["error"])


if __name__ == "__main__":
    unittest.main()
