#!/usr/bin/env python3
"""Exercise the live road-world service and save compact acceptance evidence."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


class Service:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")

    def request(self, path, *, method="GET", body=None, status=200):
        request = Request(self.base_url + path, method=method)
        if body is not None:
            request.data = json.dumps(body).encode()
            request.add_header("Content-Type", "application/json")
        try:
            response = urlopen(request, timeout=90)
        except HTTPError as error:
            response = error
        with response:
            data = response.read()
            accepted = status if isinstance(status, tuple) else (status,)
            if response.status not in accepted:
                raise AssertionError(f"{method} {path}: expected {accepted}, got {response.status}: {data[:400]!r}")
            return json.loads(data) if data and response.headers.get_content_type() == "application/json" else data


    def delete_session(self, path):
        # A trace response can finish downloading just before its handler releases the session.
        request = Request(self.base_url + path, method="DELETE")
        for attempt in range(5):
            try:
                with urlopen(request, timeout=10) as response:
                    assert response.status == 204
                    return
            except HTTPError as error:
                error.close()
                if error.code == 404:
                    return
                if error.code != 409 or attempt == 4:
                    raise
            sleep(0.1)


class Drive:
    def __init__(self, service, stack, scenario):
        self.service = service
        self.state = service.request("/api/sessions", method="POST", body={"scenario": scenario}, status=201)
        self.path = "/api/sessions/" + self.state["session_id"]
        stack.callback(service.delete_session, self.path)

    def advance(self, steps, **options):
        tick = self.state["tick"]
        self.state = self.service.request(self.path + "/advance", method="POST", body={
            "steps": steps, "run_id": self.state["run_id"], "expected_tick": tick, **options,
        })
        assert self.state["status"]["ready"], self.state["status"]
        assert self.state["tick"] == tick + steps, self.state["tick"]
        return self.state

    def trace(self, run_id=None):
        suffix = "?run_id=" + run_id if run_id is not None else ""
        return self.service.request(self.path + "/trace" + suffix)


def camera(drive, directory, name):
    stamp = drive.state["observations"]["camera"]
    assert stamp["sample_start_s"] <= stamp["pose_time_s"] <= stamp["sample_end_s"]
    assert math.isclose(stamp["sample_end_s"] - stamp["sample_start_s"], 0.02)
    assert math.isclose(stamp["delivery_time_s"] - stamp["sample_end_s"], 0.02)
    assert stamp["delivery_time_s"] <= drive.state["time_s"]
    data = drive.service.request(stamp["url"])
    with Image.open(BytesIO(data)) as image:
        assert image.format == "JPEG" and image.size == (stamp["width"], stamp["height"])
        pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    assert float(pixels.std()) > 8, f"near-uniform image: {name}"
    assert stamp["view"] == drive.state["view"]
    ego_pixels = stamp["actor_visible_pixels"].get("2", 0)
    cam_pose, ego_pose = (np.asarray(stamp[key]) for key in ("world_from_camera", "world_from_ego"))
    offset = cam_pose[:3, 3] - ego_pose[:3, 3]
    if stamp["view"] == "chase":
        assert ego_pixels > 100, (name, ego_pixels)
        assert -15 < offset @ ego_pose[:3, 0] < -3 and offset[2] > 0.8, offset
        assert -offset @ cam_pose[:3, 2] / np.linalg.norm(offset) > 0.90, offset
    else:
        assert ego_pixels == 0, (name, ego_pixels)
        assert np.linalg.norm(offset) < 3, f"cockpit origin too far from ego: {offset}"
    (directory / (name + ".jpg")).write_bytes(data)
    return {**stamp, "sha256": sha256(data).hexdigest()}, pixels


def lidar(drive):
    stamp = drive.state["observations"]["lidar"]
    assert math.isclose(stamp["sample_end_s"] - stamp["sample_start_s"], 0.10)
    assert math.isclose(stamp["delivery_time_s"] - stamp["sample_end_s"], 0.03)
    assert stamp["delivery_time_s"] <= drive.state["time_s"]
    scan = drive.service.request(stamp["url"])
    times = np.asarray(scan["beam_times_s"])
    assert scan["sequence"] == stamp["sequence"]
    assert stamp["sample_start_s"] <= times.min() < times.max() <= stamp["sample_end_s"]
    hit = np.array(scan["status"]) == "hit"
    assert int(hit.sum()) > 30 and all(point is None for point, valid in zip(scan["points_world_m"], hit) if not valid)
    origins = np.asarray(scan["origins_world_m"])[hit]
    directions = np.asarray(scan["directions_world"])[hit]
    ranges = np.asarray(scan["ranges_m"], dtype=float)[hit]
    points = np.array([point for point, valid in zip(scan["points_world_m"], hit) if valid])
    np.testing.assert_allclose(points, origins + directions * ranges[:, None], atol=1e-4)
    return {"sequence": stamp["sequence"], "hits": int(hit.sum()), "beams": len(times),
            "delivery_time_s": stamp["delivery_time_s"], "beam_time_span_s": float(np.ptp(times))}


def check_bus(frame):
    vehicle = frame["vehicle"]
    bus = frame["control"]["feedback"]
    assert bus == vehicle["bus"]
    assert math.isclose(bus["speed_mps"], math.hypot(*vehicle["velocity"]), abs_tol=1e-6)
    np.testing.assert_allclose(bus["wheel_speed_rad_s"], [wheel["rotation_speed"] for wheel in vehicle["wheels"]])
    assert bus["wheel_contact"] == [wheel["contact"] for wheel in vehicle["wheels"]]
    assert math.isclose(bus["throttle"], frame["control"]["applied"]["throttle"], abs_tol=1e-6)
    assert math.isclose(bus["brake"], frame["control"]["applied"]["brake"], abs_tol=1e-6)


def trace_check(drive, last_camera):
    trace = drive.trace()
    assert trace["schema"] == "roadworld.trace.v1"
    assert trace["physics_step_s"] == 0.01 and trace["control_step_s"] == 0.05
    frames = trace["frames"]
    np.testing.assert_allclose([frame["time_s"] for frame in frames], np.arange(1, 1 + len(frames)) * 0.05)
    assert last_camera["url"] in [stamp["url"] for stamp in trace["observations"] if stamp["device"] == "camera"]
    sample = next(stamp for stamp in trace["physics_samples"]
                  if math.isclose(stamp["time_s"], last_camera["pose_time_s"], rel_tol=0, abs_tol=1e-8))
    for actor, transform in (("vehicle", "world_from_ego"), ("actor", "world_from_front_actor")):
        pose = sample[actor]
        matrix = np.asarray(last_camera[transform])
        np.testing.assert_allclose(matrix[:3, 3], pose["position"], rtol=0, atol=1e-5)
        np.testing.assert_allclose(matrix[:3, :3], Rotation.from_quat(pose["orientation"]).as_matrix(),
                                   rtol=0, atol=1e-5)
    for command in trace["actuation"]:
        time = command["effective_time_s"]
        available = command["available_time_s"]
        assert command["generated_time_s"] <= available
        if command["result"] == "applied":
            assert 0.0299 <= time - available <= 0.0401
        else:
            assert command["result"] in {"queued", "discarded_stale", "superseded_same_step"}
            assert time is None
    for frame in frames:
        check_bus(frame)
    return trace


def branch_check(service, directory, summary):
    with ExitStack() as stack:
        straight = Drive(service, stack, "straight")
        branch = Drive(service, stack, "branch")
        for drive in (straight, branch):
            # Move the same physical lead vehicle in both runs so it cannot obstruct the steering comparison.
            drive.advance(40, actor={"speed_mps": 4})
        straight.advance(16)
        branch.advance(16)
        same, straight_pixels = camera(straight, directory, "straight-chase")
        turned, branch_pixels = camera(branch, directory, "branch-chase")
        straight_trace = trace_check(straight, same)
        branch_trace = trace_check(branch, turned)
        assert straight_trace["initial"] == branch_trace["initial"]
        assert straight_trace["frames"][:40] == branch_trace["frames"][:40]
        assert same["pose_time_s"] == turned["pose_time_s"] and same["sha256"] != turned["sha256"]
        y_separation = straight.state["vehicle"]["position"][1] - branch.state["vehicle"]["position"][1]
        assert y_separation > 0.08, f"branch lateral separation is {y_separation} m"
        # Compare the image borders away from the rendered ego mesh.
        edge = straight_pixels.shape[1] // 4
        difference = np.abs(straight_pixels - branch_pixels)[:, np.r_[:edge, -edge:0]]
        border_mean = float(difference.mean())
        assert border_mean > 1, f"same-time novel pose barely changed the background: {border_mean}"
        summary["branch"] = {"identical_prefix_ticks": 40, "comparison_tick": branch.state["tick"],
                             "lateral_separation_m": y_separation, "background_crop_rgb_delta": border_mean,
                             "straight_camera": same, "branch_camera": turned, "lidar": lidar(branch)}

        branch.advance(2, view="cockpit")
        cockpit, _ = camera(branch, directory, "branch-cockpit")
        branch.advance(2, view="chase")
        chase, _ = camera(branch, directory, "branch-chase-restored")
        assert turned["sequence"] < cockpit["sequence"] < chase["sequence"]
        summary["view_toggle"] = {"cockpit": cockpit, "chase": chase}

        old = branch.state["run_id"]
        old_trace = branch.trace()
        stale_tick = {"run_id": old, "expected_tick": branch.state["tick"] - 1, "steps": 1}
        service.request(branch.path + "/advance", method="POST", body=stale_tick, status=409)
        assert branch.trace() == old_trace
        reset = service.request(branch.path + "/reset", method="POST", body={"run_id": old, "scenario": "branch"})
        assert reset["run_id"] != old and reset["tick"] == 0 and not any(reset["observations"].values())
        service.request(branch.path + "/advance", method="POST", body=stale_tick, status=409)
        service.request(branch.path + "/reset", method="POST", body={"run_id": old}, status=409)
        service.request(chase["url"], status=409)
        assert service.request(branch.path) == reset
        assert branch.trace(old) == old_trace
        branch.state = reset
        branch.advance(4, actor={"speed_mps": 4})
        assert branch.trace()["frames"] == old_trace["frames"][:4]
        summary["stale_and_reset"] = {"stale_status": 409, "old_trace_retained": True, "reset_prefix_ticks": 4}


def collision_check(service, directory, summary):
    with ExitStack() as stack:
        impact = Drive(service, stack, "collision")
        brake = Drive(service, stack, "collision")
        for drive in (impact, brake):
            drive.advance(12, control={"throttle": 0.75})
        speed_before_brake = brake.state["vehicle"]["speed"]
        impact.advance(40)
        brake.advance(40, control={"brake": 1})
        collided = [event for event in impact.state["events"] if event["type"] == "chassis_collision"
                    and event["other"] == "obstacle"]
        assert collided, "straight throttle produced no PhysX obstacle contact"
        first = collided[0]
        assert first["actor_id"] == 1 and first["contact"]["obstacle_index"] == 0
        contact = first["contact"]
        assert all(math.isfinite(v) for v in contact["position"] + contact["normal"])
        assert math.hypot(*contact["normal"]) > 0.99
        assert math.hypot(*contact["impulse"]) > 1 and abs(contact["separation"]) < 0.10, contact
        assert not any(event["type"] == "chassis_collision" for event in brake.state["events"]), brake.state["events"]
        final_speed = brake.state["vehicle"]["speed"]
        assert speed_before_brake > 0.5 and final_speed < 0.4 * speed_before_brake
        impact_camera, _ = camera(impact, directory, "collision-chase")
        brake_camera, _ = camera(brake, directory, "brake-chase")
        impact_trace = trace_check(impact, impact_camera)
        brake_trace = trace_check(brake, brake_camera)
        assert impact_trace["frames"][:12] == brake_trace["frames"][:12]
        assert impact_trace["events"] == impact.state["events"]
        before = max((frame for frame in impact_trace["frames"] if frame["time_s"] < first["time_s"]),
                     key=lambda frame: frame["time_s"])
        after = next(frame for frame in impact_trace["frames"] if frame["time_s"] >= first["time_s"])
        before_speed, after_speed = (frame["vehicle"]["speed"] for frame in (before, after))
        assert before_speed - after_speed > 0.2, (before_speed, after_speed)
        relative_speed = math.hypot(*before["vehicle"]["velocity"]) - before["actor"]["speed_mps"]
        assert relative_speed > 0.5
        summary["collision_and_brake"] = {"event": first, "speed_before_contact_mps": before_speed,
                                          "speed_after_contact_mps": after_speed, "speed_before_brake_mps": speed_before_brake,
                                          "relative_speed_before_contact_mps": relative_speed,
                                          "speed_after_brake_mps": final_speed, "braked_collision_events": 0,
                                          "comparison_tick": brake.state["tick"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8927")
    parser.add_argument("--out", type=Path, default=Path(".artifacts/acceptance"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    service = Service(args.url)
    summary = {"url": args.url}
    try:
        summary["status"] = service.request("/api/status")
        assert summary["status"]["ready"], summary["status"]
        camera_status = summary["status"]["camera"]
        assert camera_status["backend"] == "street_gaussian.models.street_gaussian_renderer.StreetGaussianRenderer"
        assert camera_status["recorded_actors"] == "disabled"
        branch_check(service, args.out, summary)
        collision_check(service, args.out, summary)
        summary["passed"] = True
    except Exception as error:
        summary["passed"] = False
        summary["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        target = args.out / "drive-summary.json"
        target.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(target)


if __name__ == "__main__":
    main()
