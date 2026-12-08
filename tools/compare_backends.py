#!/usr/bin/env python3
"""Compare one provider at a time on three services using the same road and controls."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from roadworld.scenarios import FRONT_VEHICLE_ID
from tools.verify_drive import Drive, Service


def identity(service):
    status = service.request("/api/status")
    assert status["ready"], status["error"]
    return {
        "road_manifest": status["road"]["manifest_sha256"],
        "renderer": status["camera"]["provider"],
        "simulator": status["physics"]["provider"],
        "size": [status["camera"]["width"], status["camera"]["height"]],
    }


def sample(drive):
    stamp, image = drive.observation("camera", duration=0.02, delay=0.02)
    lidar_stamp, scan = drive.observation("lidar", duration=0.10, delay=0.03)
    assert image.startswith(b"\xff\xd8") and stamp["run_id"] == scan["run_id"] == drive.state["run_id"]
    assert stamp["frame_id"] == scan["frame_id"] == drive.state["frame_id"]
    return {
        "image_sha256": sha256(image).hexdigest(), "world_from_camera": stamp["world_from_camera"],
        "world_from_ego": stamp["world_from_ego"], "intrinsics": stamp["K"],
        "camera_delivery_s": stamp["delivery_time_s"], "lidar_delivery_s": lidar_stamp["delivery_time_s"],
        "depth_fraction": stamp["coverage"]["background_depth_fraction"],
        "time_s": drive.state["time_s"], "position": drive.state["vehicle"]["position"],
    }, image


def compare_renderers(baseline, candidate, out):
    with ExitStack() as stack:
        runs = [Drive(service, stack, "solo") for service in (baseline, candidate)]
        results = []
        for name, drive in zip(("streetcrafter", "mesh"), runs):
            drive.advance(8, control={"throttle": 0.4}, view="cockpit", observations="latest")
            result, image = sample(drive)
            assert drive.state["actor"] is None
            assert 0 < result["depth_fraction"] <= 1
            (out / f"{name}.jpg").write_bytes(image)
            results.append(result)
        first, second = results
        for key in ("world_from_camera", "world_from_ego", "intrinsics", "position"):
            np.testing.assert_allclose(first[key], second[key], atol=1e-6)
        assert first["camera_delivery_s"] == second["camera_delivery_s"]
        assert first["image_sha256"] != second["image_sha256"]
        return {"baseline": first, "candidate": second}


def compare_simulators(baseline, candidate, out):
    summary = {}
    for label, service in (("physx", baseline), ("chrono", candidate)):
        with ExitStack() as stack:
            drive = Drive(service, stack, "collision")
            start = drive.state["vehicle"]["position"]
            checkpoints = []
            for steps, control in ((10, {}), (30, {"throttle": 0.7}),
                                   (30, {"throttle": 0.7}), (12, {"brake": 0.9})):
                state = drive.advance(steps, control=control, view="chase", observations="latest")
                bus = state["vehicle"]["bus"]
                checkpoints.append({"time_s": state["time_s"], "position_m": state["vehicle"]["position"],
                                    "speed_mps": bus["speed_mps"], "wheel_contact": bus.get("wheel_contact")})
            assert max(point["speed_mps"] for point in checkpoints) > 0.20
            final, frame = sample(drive)
            (out / f"{label}-drive.jpg").write_bytes(frame)
            collision = next((event for event in drive.trace()["events"]
                              if event["type"] == "chassis_collision" and event["actor_id"] == FRONT_VEHICLE_ID), None)
            assert collision, f"{label}: no chassis contact with the configured actor"
            solo = Drive(service, stack, "solo")
            solo.advance(10, control={}, observations="latest")
            solo.advance(16, control={"throttle": 0.65, "steering_rad": 0.08}, observations="latest")
            bus = solo.state["vehicle"]["bus"]
            speed_before, steer = bus["speed_mps"], bus["front_steer_rad"]
            solo.advance(20, control={"brake": 0.9}, observations="latest")
            speed_after = solo.state["vehicle"]["bus"]["speed_mps"]
            assert steer > 0 and speed_before - speed_after > 0.2, (label, steer, speed_before, speed_after)
            summary[label] = {"initial_position_m": start, "states": checkpoints, "final_camera": final,
                              "first_collision": collision,
                              "solo_control": {"steer_rad": steer, "before_brake_mps": speed_before,
                                               "after_brake_mps": speed_after}}
    np.testing.assert_allclose(summary["physx"]["initial_position_m"], summary["chrono"]["initial_position_m"], atol=1e-6)
    assert [x["time_s"] for x in summary["physx"]["states"]] == [x["time_s"] for x in summary["chrono"]["states"]]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--renderer")
    parser.add_argument("--simulator")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.renderer and not args.simulator:
        parser.error("set --renderer, --simulator, or both")
    args.out.mkdir(parents=True, exist_ok=True)
    base = Service(args.baseline)
    base_id = identity(base)
    results = {"baseline": base_id}
    for role, alternate, compare in (("renderer", args.renderer, compare_renderers),
                                     ("simulator", args.simulator, compare_simulators)):
        if alternate is None:
            continue
        alternate = Service(alternate)
        candidate = identity(alternate)
        assert {key for key in base_id if base_id[key] != candidate[key]} == {role}, (base_id, candidate)
        results[role] = {"identity": candidate, "comparison": compare(base, alternate, args.out)}
    target = args.out / "providers.json"
    target.write_text(json.dumps(results, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
