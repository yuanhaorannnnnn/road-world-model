"""Verify that the trained scene responds to novel poses and sampled time."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from roadworld.camera import GaussianCamera
from roadworld.runtime import chase_camera


def compare(first, second):
    delta = np.abs(first.rgb.astype(np.int16) - second.rgb.astype(np.int16))
    return {
        "mean_abs_rgb_difference": float(delta.mean()),
        "changed_pixels_pct": 100 * float((delta.max(axis=2) > 5).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--capture-source", type=Path)
    parser.add_argument("--frame", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    calibration = json.loads((args.scene / "calibration.json").read_text())
    front = next(camera for camera in calibration["cameras"] if camera["name"] == "FRONT")
    width, height = 720, 480
    K = np.diag([width / front["width"], height / front["height"], 1]) @ front["K"]
    camera_config = {
        "width": width,
        "height": height,
        "K": K,
        "ego_from_camera": front["ego_from_camera"],
        "model_from_world": np.linalg.inv(calibration["world_from_gaussian"]),
        "capture_source": args.capture_source,
    }
    camera = GaussianCamera(args.checkpoint, camera_config, include_capture_actors=bool(args.capture_source))
    front_pose = np.array(front["world_from_camera"][args.frame])
    sample_time = front["pose_timestamp_s"][args.frame]
    tilted_pose = front_pose.copy()
    tilted_pose[1, 3] -= 0.8
    tilted_pose[2, 3] += 0.15
    ego_pose = front_pose @ np.linalg.inv(camera_config["ego_from_camera"])
    repeat = camera.draw(None, sample_time, world_from_camera=front_pose)
    args.output.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, pose, tick in (
        ("front", front_pose, sample_time),
        ("right-shift", tilted_pose, sample_time),
        ("chase", chase_camera(ego_pose), sample_time),
        ("later", front_pose, sample_time + 1.5),
    ):
        start = perf_counter()
        result = camera.draw(None, tick, world_from_camera=pose)
        elapsed_ms = (perf_counter() - start) * 1000
        jpeg = result.jpeg()
        (args.output / f"{name}.jpg").write_bytes(jpeg)
        assert np.array_equal(pose, result.world_from_camera)
        assert result.rgb.shape == (height, width, 3) and result.rgb.dtype == np.uint8
        assert result.alpha.shape == result.depth_z_m.shape == (height, width)
        assert np.all((result.alpha >= 0) & (result.alpha <= 1.0001))
        assert np.all(result.depth_z_m[np.isfinite(result.depth_z_m)] > 0)
        assert 0.5 < np.isfinite(result.depth_z_m).mean() <= 1
        assert result.rgb.std() > 10
        frames[name] = (result, {
            "sample_time_s": tick,
            "world_from_camera": result.world_from_camera.tolist(),
            "depth_valid_pct": 100 * float(np.isfinite(result.depth_z_m).mean()),
            "render_ms": elapsed_ms,
            "jpeg_sha256": sha256(jpeg).hexdigest(),
            "captured_actor_ids": result.captured_actor_ids,
        })

    first, shifted, later = (frames[name][0] for name in ("front", "right-shift", "later"))
    pose_delta = compare(first, shifted)
    time_delta = compare(first, later)
    assert np.array_equal(first.rgb, repeat.rgb), "the same pose and time must repeat"
    assert pose_delta["changed_pixels_pct"] > 5, "rebasing the viewpoint must alter the observation"
    if args.capture_source:
        assert first.captured_actor_ids, "check captured traffic time and frame"
        assert time_delta["changed_pixels_pct"] > 0.5, "captured actors must respond to time"
    else:
        assert time_delta["changed_pixels_pct"] == 0, "closed loop does not replay captured traffic"
    stats = {
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "gpu": camera.torch.cuda.get_device_name(),
        "renderer": camera.renderer_name,
        "width": width,
        "height": height,
        "gaussians_background": camera.background_count,
        "front_vs_right_shift": pose_delta,
        "front_vs_later": time_delta,
        "frames": {name: data for name, (_, data) in frames.items()},
    }
    (args.output / "camera-smoke.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
