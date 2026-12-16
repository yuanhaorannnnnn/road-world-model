"""Evaluate a baked projective camera at disjoint, calibrated camera poses.

Report pooled RGB MAE over common finite, static rays, plus the near-ground
subset in a fixed vertical band. Neither a model selection loop nor a test of
free-space camera accuracy. Provide local input files, never raw HTTP uploads.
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

from roadworld.appearance import ProjectiveCamera, STATIC
from roadworld.camera import _rigid_transform
from roadworld.engines import _check_road_files
from roadworld.scene import RoadSurface, file_sha256
from roadworld.photo_checks import check_split
from roadworld import pose_checks
from tools.build_appearance import read_view, rectify, local_file

GROUND_BAND_M = 0.25


def held_out_frames(frames, inputs, source, rig=None):
    if not frames or any(not f for f in frames) or len(frames) != len(set(frames)):
        raise ValueError("supply unique, nonempty check frame IDs")
    samples = (
        {str(rig["frames"][f].get("capture_id", f)) for f in frames}
        if rig
        else {str(int(f.split("@")[0])) for f in frames}
    )
    return check_split(samples, inputs, source)


def near_ground(depth, valid, pose, k, surface):
    y, x = np.nonzero(valid)
    pixel = np.stack((x + 0.5, y + 0.5, np.ones(len(x))), axis=1)
    points = (pixel @ np.linalg.inv(k).T * depth[valid, None]) @ pose[:3, :3].T + pose[:3, 3]
    z = surface.heights(points[:, :2])[0]
    result = valid.copy()
    result[valid] = abs(z - points[:, 2]) <= GROUND_BAND_M
    return result


def metrics(reference, layers, before, after, k, surface, totals):
    old = np.isfinite(before.depth_z_m)
    new = np.isfinite(after.depth_z_m)
    static = layers == STATIC
    common = static & old & new
    ground = near_ground(before.depth_z_m, common, before.world_from_camera, k, surface)
    row = dict(
        pixels=old.size,
        static=int(static.sum()),
        common=int(common.sum()),
        ground=int(ground.sum()),
        old_visible=int(old.sum()),
        new_visible=int(new.sum()),
        missing=int((~new).sum()),
        new_depth_from_mesh=int((~old & np.isin(after.ray_source, [4, 5])).sum()),
        new_depth_from_context=int((~old & np.isin(after.ray_source, [6, 7])).sum()),
        lost=int((old & ~new).sum()),
        depth_sha256=sha256(after.depth_z_m.astype("<f4", copy=False).tobytes()).hexdigest(),
        static_mask_sha256=sha256(np.packbits(common).tobytes()).hexdigest(),
        reprojection=after.reprojection,
    )
    for field, image in (("before", before.rgb), ("after", after.rgb)):
        diff = np.abs(image.astype(np.int16) - reference)
        for label, mask in (("ground", ground), ("static", common)):
            key = label + "_" + field
            count = int(mask.sum())
            error = int(diff[mask].sum(dtype=np.int64))
            total = totals.setdefault(key, dict(pixels=0, absolute_error=0))
            total["pixels"] += count
            total["absolute_error"] += error
            row[key] = error / (count * 3) if count else None
    return row, common, ground


def parallax_control(camera, pose, ref, layers, after, row, totals):
    plain = camera.draw(pose, 0, color_only="off")
    rotated = camera.draw(pose, 0, color_only="rotation")
    keep = plain.ray_source != 0
    added = after.ray_source == 8
    if (
        np.any(added & keep)
        or not np.array_equal(plain.rgb[keep], after.rgb[keep])
        or not np.array_equal(plain.depth_z_m, after.depth_z_m, equal_nan=True)
        or not np.array_equal(plain.depth_z_m, rotated.depth_z_m, equal_nan=True)
    ):
        raise ValueError("additional colour changed prior supported pixels or depth")
    valid = layers == STATIC
    common = valid & added & (rotated.ray_source == 8)
    row.update(
        vacant=int((valid & ~keep).sum()),
        extra_static=int((valid & added).sum()),
        extra_sky=int(((layers == 2) & added).sum()),
        extra_invalid=int(((layers == 0) & added).sum()),
        shared_extra=int(common.sum()),
    )
    for key, image, mask in (
        ("unchanged", plain.rgb, common),
        ("rotation", rotated.rgb, common),
        ("calibrated", after.rgb, common),
        ("all_extra", after.rgb, added & valid),
    ):
        count = int(mask.sum())
        error = int(np.abs(image[mask].astype(np.int16) - ref[mask]).sum(dtype=np.int64))
        total = totals.setdefault(key, dict(pixels=0, absolute_error=0))
        total["pixels"] += count
        total["absolute_error"] += error
        row[key] = error / (count * 3) if count else None

    return plain, rotated, common


def write_grid(directory, reference, layers, before, after, common, ground, controls, shift=None):
    """A lossless, opt-in local audit sheet. Never embed paths or raw dynamic pixels.

    Two columns, row-major: rectified reference and reconstruction, point
    baseline and RGB mask, then (if present) unfilled and rotation controls.
    Mask channels = evaluation bits, reconstruction source, reference layer.
    """
    flags = common.astype(np.uint8) | (ground.astype(np.uint8) << 1)
    pairs = [(reference, after.rgb)]
    if controls:
        plain, rotated, shared = controls
        flags |= shared.astype(np.uint8) << 2
        flags |= ((layers == STATIC) & (after.ray_source == 8)).astype(np.uint8) << 3
    if shift:
        flags |= shift[1].astype(np.uint8) << 4
    mask = np.stack([flags, after.ray_source, layers], axis=2)
    pairs.append((before.rgb, mask))
    if controls:
        pairs.append((plain.rgb, rotated.rgb))
    if shift:
        # The last tile is a visual aid only. It encodes clamped relative
        # errors in R/G. The NPZ retains the actual optical depths.
        rgb, shared, samples = shift
        z_map = np.zeros_like(rgb)
        z_map[shared, :2] = np.round(
            255 * np.minimum(1.0, abs(samples[:, 2:4] - samples[:, 1:2]) / samples[:, 1:2])
        )
        z_map[shared, 2] = 255
        pairs.append((rgb, z_map))
    grid = np.vstack([np.hstack(pair) for pair in pairs])
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("could not encode comparison")
    digest = sha256(buffer).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (digest + ".png")
    if target.exists():
        if file_sha256(target) != digest:
            raise ValueError("comparison image digest mismatch")
    else:
        with target.open("xb") as stream:
            stream.write(buffer)
    return dict(
        schema="roadworld.photo-grid.v1", sha256=digest, width=layers.shape[1], height=layers.shape[0]
    )


def shift_control(camera, pose, ref, layers, after, root, view, row, totals, shift_m):
    check_pose = pose.copy()
    check_pose[:3, 3] -= shift_m * pose[:3, 0]
    displaced = camera.draw(check_pose, 0)
    path = local_file(root, view["reference_z"])
    z = np.load(path, allow_pickle=False)
    data, shared, n = pose_checks.pair(ref, z, layers == STATIC, after, displaced)
    stats = pose_checks.summarize(data)
    row.update(
        visible_pair=len(data),
        reference_pixels=n,
        camera_group=str(view.get("group", "all")),
        pose_errors=stats,
    )
    row["source_sha256"]["reference_z"] = file_sha256(path)
    for i, (key, name) in enumerate([("registered_rgb", "original"), ("shifted_rgb", "displaced")]):
        row[key] = stats[name]["rgb_mae"]
        total = totals.setdefault(key, dict(pixels=0, absolute_error=0))
        total["pixels"] += len(data)
        total["absolute_error"] += int(data[:, 4 + i].sum(dtype=np.int64))
    return displaced.rgb, shared, data


def verify(
    world,
    appearance_dir,
    source,
    frames,
    *,
    rig_path=None,
    view_dir=None,
    shift_m=None,
    sample_path=None,
    progress=None,
):
    world = world.resolve()
    version = file_sha256(world / "manifest.json")
    m = json.loads((world / "manifest.json").read_text(encoding="utf-8"))
    _check_road_files(world, m)
    folder = appearance_dir / version
    inputs = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    evaluated = {v["source_sha256"]["image"] for v in inputs["views"]}
    calibration = {}
    rig = None
    if rig_path:
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        if rig["schema"] != "roadworld.rig.v1" or rig["version"] != version or rig["world"] != m["id"]:
            raise ValueError("check rig and road package differ")
        calibration["rig"] = file_sha256(rig_path)
    exposures = set()
    samples = []
    if shift_m is not None:
        if not rig or not sample_path or not np.isfinite(shift_m) or not shift_m:
            raise ValueError(
                "the displacement test requires a rig, optical references and a finite nonzero offset"
            )
        if sample_path.exists():
            raise FileExistsError(sample_path)
    geometry = held_out_frames(frames, inputs, m.get("source"), rig)
    surface = RoadSurface(world / m["contact"]["coverage"])
    rows = []
    totals = {}
    cv2.setNumThreads(1)
    camera = None
    for frame in frames:
        paths, info = read_view(source, m, frame, calibration, rig)
        hashes = {key: file_sha256(path) for key, path in zip(("image", "dynamic_mask", "sky_mask"), paths)}
        exposure = (info["capture_id"], info["camera_id"])
        if exposure in exposures:
            raise ValueError("duplicate camera and capture in check frames")
        exposures.add(exposure)
        if hashes["image"] in evaluated:
            raise ValueError("check image duplicated or also used as an appearance source")
        evaluated.add(hashes["image"])
        ref, layers, k = rectify(paths, info, inputs["width"])
        pose = _rigid_transform(info["world_from_camera"], "check pose")
        height, width = layers.shape
        if camera is None or camera.height != height or not np.array_equal(camera.K, k):
            config = dict(width=width, height=height, K=k, ego_from_camera=np.eye(4))
            camera = ProjectiveCamera(world, m, config, folder)
        before = camera.base.draw(pose, 0)
        after = camera.draw(pose, 0)
        measurements, common, ground = metrics(ref, layers, before, after, k, surface, totals)
        row = dict(
            frame=frame,
            capture_id=info["capture_id"],
            camera_id=info["camera_id"],
            source_sha256=hashes,
            **measurements,
        )
        controls = None
        if camera.parallax is not None:
            controls = parallax_control(camera, pose, ref, layers, after, row, totals)
        shift = None
        if shift_m is not None:
            shift = shift_control(
                camera, pose, ref, layers, after, source, rig["frames"][frame], row, totals, shift_m
            )
            samples.append(shift[2])
        if view_dir:
            row["atlas"] = write_grid(view_dir, ref, layers, before, after, common, ground, controls, shift)
        rows.append(row)
        if progress:
            progress(len(rows))
    for value in totals.values():
        count = value["pixels"]
        value["mae"] = value["absolute_error"] / (count * 3) if count else None
    doc = dict(
        schema="roadworld.appearance-check.v1",
        world=m["id"],
        version=version,
        appearance_sha256=file_sha256(folder / "index.json"),
        calibration_sha256=calibration,
        code_sha256={
            p: file_sha256(ROOT / p)
            for p in (
                "tools/build_appearance.py",
                "tools/verify_appearance.py",
                "roadworld/appearance.py",
                "roadworld/parallax.py",
                "roadworld/point_camera.py",
            )
        },
        ground_band_m=GROUND_BAND_M,
        geometry_holdout=geometry,
        pose_scope="synthetic cameras only"
        if isinstance(m.get("source"), dict) and m["source"].get("synthetic")
        else "recorded cameras only",
        rgb_range=[0, 255],
        rows=rows,
        totals=totals,
    )
    if samples:
        sample_path.parent.mkdir(exist_ok=True, parents=True)
        with sample_path.open("xb") as stream:
            np.savez_compressed(stream, **{f"view_{i}": data for i, data in enumerate(samples)})
        doc["camera_shift"] = dict(
            left_m=shift_m,
            columns=pose_checks.COLUMNS,
            stats=pose_checks.summary(rows, samples),
            samples_sha256=file_sha256(sample_path),
        )
        doc["code_sha256"]["roadworld/pose_checks.py"] = file_sha256(ROOT / "roadworld/pose_checks.py")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--appearance-dir", type=Path, default=Path("assets/generated/appearance"))
    parser.add_argument("--frames", required=True, help="comma-separated withheld frame IDs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rig", type=Path)
    group.add_argument("--converted-front", "--converted", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new JSON result file")
    parser.add_argument(
        "--shift-left-m", type=float, help="test an intentionally displaced pose with rig reference_z"
    )
    parser.add_argument(
        "--include-views",
        action="store_true",
        help="also save masked PNG comparison grids next to the report for local visual review",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path")
    result = verify(
        args.world,
        args.appearance_dir,
        args.rig.parent if args.rig else args.converted_front,
        args.frames.split(","),
        rig_path=args.rig,
        shift_m=args.shift_left_m,
        sample_path=args.out.with_suffix(".pose.npz"),
        view_dir=args.out.with_suffix(".views") if args.include_views else None,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["totals"], allow_nan=False))


if __name__ == "__main__":
    main()
