#!/usr/bin/env python3
"""Exercise LiDAR against the built Waymo road and held-back same-drive XYZ."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.lidar import LidarActor, LidarConfig, LidarRenderer, VisibleGeometry


def translated(transform, xyz):
    result = transform.copy()
    result[:3, 3] += xyz
    return result


def preview_check(scene, pose, azimuth_steps):
    config = LidarConfig.preview(azimuth_steps=azimuth_steps)
    renderer = LidarRenderer(scene, config)

    def fixed_pose(_):
        return pose

    begin = perf_counter()
    fixed = renderer.render(0, 0.1, fixed_pose)
    cold_s = perf_counter() - begin
    replayed = renderer.render(0, 0.1, fixed_pose)
    assert fixed.as_dict() == replayed.as_dict(), "fixed-pose replay changed"

    moved = renderer.render(0, 0.1, lambda time: translated(pose, [8 * time, 0.5, 0]))
    joint_hits = (fixed.status == "hit") & (moved.status == "hit")
    changed = np.count_nonzero(joint_hits & (np.abs(fixed.ranges_m - moved.ranges_m) > 1e-3))
    assert changed, "pose changes did not change any common valid range"

    # Insert one opaque marker into a real scene ray with proven background.
    candidates = np.where((fixed.ranges_m > 8) & (fixed.ranges_m < config.max_range_m - 4))[0]
    if not len(candidates):
        raise RuntimeError("no real preview beam with enough range for the occlusion check")
    index = int(candidates[0])
    origin = fixed.origins_world_m[index]
    ray = fixed.directions_world[index]
    side = np.cross([0.0, 0.0, 1.0], ray)
    side /= np.linalg.norm(side)
    up = np.cross(ray, side)
    vertices = np.array([-side - up, side - up, side + up, -side + up])
    faces = [[0, 1, 2], [0, 2, 3]]
    background = float(fixed.ranges_m[index])

    def insert(distance, velocity):
        def pose_at(time):
            transform = np.eye(4)
            transform[:3, 3] = origin + (distance + velocity * time) * ray
            return transform

        return LidarActor("occlusion-test", vertices, faces, pose_at)

    near_actor = insert(background / 2, 1.0)
    near = renderer.render(0, 0.1, fixed_pose, [near_actor])
    far = renderer.render(0, 0.1, fixed_pose, [insert(background + 3, 1.0)])
    assert near.hit_actor_ids[index] == "occlusion-test"
    np.testing.assert_allclose(near.ranges_m[index], background / 2 + fixed.beam_times_s[index])
    assert far.hit_actor_ids[index] is None
    np.testing.assert_allclose(far.ranges_m[index], background)
    assert not np.isfinite(fixed.intensities).any(), "002 bundle should not claim intensities"

    timings_s = []
    for _ in range(40):
        begin = perf_counter()
        renderer.render(0, 0.1, fixed_pose, [near_actor])
        timings_s.append(perf_counter() - begin)
    percentiles = np.quantile(timings_s, [0.5, 0.95]).tolist()

    return {
        "device_profile": fixed.device_profile,
        "beams": len(fixed.ring),
        "fixed_status_counts": dict(Counter(fixed.status.tolist())),
        "moved_status_counts": dict(Counter(moved.status.tolist())),
        "common_hits": int(joint_hits.sum()),
        "common_ranges_changed_gt_1mm": int(changed),
        "replay_exact": True,
        "scan_wall_time_s": {
            "first_without_actor": cold_s,
            "warm_with_actor_samples": len(timings_s),
            "warm_with_actor_p50": percentiles[0],
            "warm_with_actor_p95": percentiles[1],
        },
        "occlusion": {
            "beam_index": index, "beam_time_s": float(fixed.beam_times_s[index]),
            "background_m": background, "foreground_near_m": float(near.ranges_m[index]),
            "foreground_far_resolved_m": float(far.ranges_m[index]),
        },
    }


def heldback_check(scene, archive_path):
    rows = []
    signed_errors = []
    sensor = LidarConfig.preview().T_body_sensor
    with np.load(archive_path, allow_pickle=False) as archive:
        points = archive["points"]
        frame_index = archive["frame_index"]
        for frame, pose in zip(archive["frames"], archive["world_from_ego"]):
            points_frame = points[frame_index == frame]
            sensor_pose = pose @ sensor
            local = (points_frame - sensor_pose[:3, 3]) @ sensor_pose[:3, :3]
            ranges = np.linalg.norm(local, axis=1)
            indices = np.flatnonzero((ranges > 2) & (ranges <= 50))
            indices = indices[np.linspace(0, len(indices) - 1, min(len(indices), 640), dtype=int)]
            if not len(indices):
                continue
            x, y, z = local[indices].T
            config = LidarConfig(
                np.zeros(len(indices)), np.zeros(len(indices), dtype=int),
                np.arctan2(y, x), np.arctan2(z, np.hypot(x, y)), T_body_sensor=sensor,
            )
            scan = LidarRenderer(scene, config).render(0, 0.1, lambda _: pose)
            predicted = scan.ranges_m
            absolute = np.abs(predicted - ranges[indices])
            signed_errors.append((predicted - ranges[indices])[np.isfinite(predicted)])
            rows.append({
                "frame": int(frame), "queries": len(indices),
                "any_geometry_hit": int(np.count_nonzero(np.isfinite(predicted))),
                "hits_within_0_20m": int(np.count_nonzero(absolute <= 0.20)),
            })
    all_errors = np.concatenate(signed_errors) if signed_errors else np.array([])
    return {
        "method": "pseudo-rays from a declared simulator mount to held-back same-drive positive XYZ",
        "limits": [
            "unknown original laser origin, beam time, channel, misses and intensity",
            "nearest hit can precede reference point when the constructed ray differs from the acquisition ray",
            "same-drive interleaved frames; no independent lateral pass",
        ],
        "frames": rows,
        "total_queries": sum(row["queries"] for row in rows),
        "any_geometry_hit": sum(row["any_geometry_hit"] for row in rows),
        "hits_within_0_20m": sum(row["hits_within_0_20m"] for row in rows),
        "absolute_radial_discrepancy_m": (
            dict(zip(("p50", "p90"), np.quantile(np.abs(all_errors), [0.5, 0.9]).tolist()))
            if len(all_errors) else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="directory containing the built Waymo road package")
    parser.add_argument("--azimuth-steps", type=int, default=120)
    args = parser.parse_args()
    path = args.scene
    surface_path = path / "visible_surface.npz"
    reference_path = path / "same_drive_returns.npz"

    build_start = perf_counter()
    geometry = VisibleGeometry.from_npz(surface_path)
    build_s = perf_counter() - build_start
    with np.load(reference_path, allow_pickle=False) as returns:
        pose = returns["world_from_ego"][len(returns["world_from_ego"]) // 2]
    evidence = {
        "scene": str(path.resolve()),
        "asset_sha256": {
            asset.name: hashlib.sha256(asset.read_bytes()).hexdigest()
            for asset in (surface_path, reference_path)
        },
        "geometry_clip_bounds_world_m": geometry.bounds.tolist() if np.isfinite(geometry.bounds).all()
        else None,
        "surface_index_wall_time_s": build_s,
        "preview": preview_check(geometry, pose, args.azimuth_steps),
        "heldback_xyz_proximity": heldback_check(geometry, reference_path),
    }
    print(json.dumps(evidence, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
