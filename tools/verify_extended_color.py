"""Compare the optional additional colour donors on reserved camera exposures.

Use the exact same optical rays, geometry, static masks and camera calibration.
Pixel counts and absolute RGB sums are retained, including the common portion
of a deliberately displaced donor lookup. Never score masked reference RGB.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.appearance import ProjectiveCamera, STATIC, SKY
from roadworld.camera import _rigid_transform
from roadworld.engines import _check_road_files
from roadworld.extended_color import extended_frame
from roadworld.scene import RoadSurface, file_sha256
from tools.build_appearance import read_view, rectify
from tools.verify_appearance import GROUND_BAND_M, held_out_frames, near_ground


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def compare_view(camera, pose, reference, layers, surface, shift):
    before = camera.draw(None, 0, world_from_camera=pose)
    z_digest = digest(before.depth_z_m)
    occlusion = digest(before.actor_depth())
    after = extended_frame(camera, before)
    control = extended_frame(camera, before, shift_left_m=shift)
    added = after.extra_ids != 0
    if (
        not np.isin(before.ray_source[added], [1, 4, 6]).all()
        or np.any(before.contributors[added])
        or not np.array_equal(before.rgb[~added], after.rgb[~added])
        or not np.array_equal(after.ray_source, before.ray_source + added)
        or not np.array_equal(after.contributors, before.contributors)
        or z_digest != digest(after.depth_z_m)
        or occlusion != digest(after.actor_depth())
    ):
        raise ValueError("existing appearance or geometry changed")
    raw = camera.base.draw(None, 0, world_from_camera=pose)
    valid = layers == STATIC
    common = valid & np.isfinite(raw.depth_z_m) & np.isfinite(before.depth_z_m)
    ground = near_ground(raw.depth_z_m, common, pose, camera.K, surface)
    masks = {
        "static": common,
        "ground": ground,
        "additional": added & valid,
        "surface": added & valid & (before.ray_source == 1),
        "mesh": added & valid & (before.ray_source == 4),
        "context": added & valid & (before.ray_source == 6),
        "shift_vs_unshifted": valid & added & (control.extra_ids != 0),
    }

    def difference(frame):
        return np.abs(frame.rgb.astype(np.int16) - reference)

    old, new, offset = map(difference, (before, after, control))
    return dict(
        pixels=int(added.size),
        added=int(added.sum()),
        added_sky=int((added & (layers == SKY)).sum()),
        added_invalid=int((added & (layers == 0)).sum()),
        rgb_before=digest(before.rgb),
        rgb_after=digest(after.rgb),
        donor=digest(after.extra_ids.astype("<u2", copy=False)),
        z=z_digest,
        occlusion=occlusion,
        metrics={
            name: [
                int(mask.sum()),
                int((offset if name == "shift_vs_unshifted" else old)[mask].sum()),
                int(new[mask].sum()),
            ]
            for name, mask in masks.items()
        },
    )


def verify(world, appearance_dir, source, frames, *, rig_path=None, shift=1.0):
    if not np.isfinite(shift) or shift == 0:
        raise ValueError("provide a nonzero displacement")
    version = file_sha256(world / "manifest.json")
    manifest = json.loads((world / "manifest.json").read_text(encoding="utf-8"))
    _check_road_files(world, manifest)
    package = appearance_dir / version
    inputs = json.loads((package / "index.json").read_text(encoding="utf-8"))
    rig = None
    calibration = {}
    if rig_path:
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        if rig["schema"] != "roadworld.rig.v1" or rig["world"] != manifest["id"] or rig["version"] != version:
            raise ValueError("calibration does not match this world")
        calibration["rig"] = file_sha256(rig_path)
    split = held_out_frames(frames, inputs, manifest.get("source"), rig)
    surface = RoadSurface(world / manifest["contact"]["coverage"])
    seen = {v["source_sha256"]["image"] for v in inputs["views"]}
    exposures = set()
    camera = None
    data = {}
    cv2.setNumThreads(1)
    for frame in frames:
        paths, info = read_view(source, manifest, frame, calibration, rig)
        hashes = {
            label: file_sha256(path) for label, path in zip(("image", "dynamic_mask", "sky_mask"), paths)
        }
        key = (info["camera_id"], info["capture_id"])
        if hashes["image"] in seen or key in exposures:
            raise ValueError("exposure reused in fit or check")
        seen.add(hashes["image"])
        exposures.add(key)
        ref, layers, k = rectify(paths, info, inputs["width"])
        pose = _rigid_transform(info["world_from_camera"], "reserved camera")
        h, w = layers.shape
        if camera is None or not np.array_equal(camera.K, k) or camera.height != h:
            camera = ProjectiveCamera(
                world, manifest, dict(width=w, height=h, K=k, ego_from_camera=np.eye(4)), package
            )
        data[frame] = dict(source_sha256=hashes, **compare_view(camera, pose, ref, layers, surface, shift))
    totals = {}
    for metric in data[frames[0]]["metrics"]:
        n, ref_sum, test_sum = map(sum, zip(*(row["metrics"][metric] for row in data.values())))
        totals[metric] = dict(
            pixels=n,
            baseline_abs=ref_sum,
            extended_abs=test_sum,
            baseline_mae=ref_sum / (3 * n) if n else None,
            extended_mae=test_sum / (3 * n) if n else None,
        )
    paths = (
        "tools/verify_extended_color.py",
        "roadworld/extended_color.py",
        "roadworld/appearance.py",
        "roadworld/point_camera.py",
        "roadworld/parallax.py",
        "tools/verify_appearance.py",
        "tools/build_appearance.py",
    )
    return dict(
        schema="roadworld.extended-color-check.v1",
        world=manifest["id"],
        version=version,
        appearance_sha256=file_sha256(package / "index.json"),
        calibration=calibration,
        code_sha256={p: file_sha256(ROOT / p) for p in paths},
        ground_band_m=GROUND_BAND_M,
        shift_left_m=shift,
        geometry_holdout=split,
        frames=data,
        summary=totals,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--appearance-dir", type=Path, required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shift-left-m", type=float, default=1.0)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rig", type=Path)
    group.add_argument("--converted", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    report = verify(
        args.world.resolve(),
        args.appearance_dir,
        args.rig.parent if args.rig else args.converted,
        args.frames.split(","),
        rig_path=args.rig,
        shift=args.shift_left_m,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as dst:
        json.dump(report, dst, allow_nan=False, indent=2)
    print(json.dumps(report["summary"], allow_nan=False))


if __name__ == "__main__":
    main()
