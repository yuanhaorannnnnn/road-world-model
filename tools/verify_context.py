"""Test ONLY new context depth against held-out measurements at recorded poses.

Use --sequence with a matching body-frame PLY world, or give each --rig frame
a check_points file (NPZ with world-space points). The latter has no automatic
proof of scan independence. Output JSON and the exact paired pixels in NPZ.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.appearance import ProjectiveCamera, STATIC, with_contact
from roadworld.camera import _rigid_transform
from roadworld.depth_checks import COLUMNS, RADIUS_CHECK, context_sensitivity, depth_stats
from roadworld.engines import _check_road_files
from roadworld.scene import file_sha256
from tools.build_appearance import local_file, read_view, rectify
from tools.verify_appearance import held_out_frames


def scan_points(sequence, metadata, capture):
    from plyfile import PlyData

    if metadata.get("dataset") != "Body-frame PLY sequence" or not capture.isdigit():
        raise ValueError("expected a static scan and numeric capture ID")
    stem = f"{int(capture):06d}"
    scan = f"lidar/background/{stem}.ply"
    pose = f"ego_pose/{stem}.txt"
    if scan in metadata["inputs_sha256"] and int(capture) not in metadata["check_indices"]:
        raise ValueError("a fitted scan cannot serve as a measurement")
    digests = [file_sha256(sequence / name) for name in (scan, pose)]
    for name, digest in zip((scan, pose), digests):
        if name in metadata["inputs_sha256"] and digest != metadata["inputs_sha256"][name]:
            raise ValueError("reserved measurement or pose differs from the road package")
    if any(
        n.startswith("lidar/") and value == digests[0] and n != scan
        for n, value in metadata["inputs_sha256"].items()
    ):
        raise ValueError("duplicate input scan")
    points = PlyData.read(sequence / scan)["vertex"].data
    if "mask" in points.dtype.names:
        points = points[points["mask"] != 0]
    xyz = np.column_stack([points[k] for k in "xyz"])
    transform = _rigid_transform(
        np.asarray(metadata["world_from_source"]) @ np.loadtxt(sequence / pose), stem
    )
    return xyz @ transform[:3, :3].T + transform[:3, 3], *digests


def paired_pixels(points, pose, k, layers, previous, new, index):
    """Nearest positive optical Z per pixel. Never fill absent reference data."""
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("invalid independent points")
    v = (points - pose[:3, 3]) @ pose[:3, :3]
    v = v[v[:, 2] > 0.1]
    h, w = layers.shape
    uv = v @ k.T
    x, y = np.floor(uv[:, :2] / v[:, 2, None]).astype(np.int64).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    depth = np.full((h, w), np.inf, np.float64)
    np.minimum.at(depth, (y[inside], x[inside]), v[inside, 2])
    prior = np.isfinite(previous)
    if not np.array_equal(previous[prior], new[prior]):
        raise ValueError("the extension changed a previously finite depth")
    added = ~prior & np.isfinite(new)
    mask = (layers == STATIC) & added & np.isfinite(depth)
    if not mask.any() or not prior.any():
        return np.empty((0, len(COLUMNS) - 1)), int(added.sum()), int(mask.sum())
    distance, indices = distance_transform_edt(~prior, return_indices=True)
    nearest = previous[tuple(indices[:, mask])]
    y, x = np.nonzero(mask)
    return (
        np.column_stack([np.full_like(x, index), x, y, depth[mask], new[mask], nearest, distance[mask]]),
        int(added.sum()),
        len(x),
    )


def verify(world, appearance_dir, source, frames, *, sequence=None, rig_path=None):
    world = world.resolve()
    version = file_sha256(world / "manifest.json")
    m = json.loads((world / "manifest.json").read_text(encoding="utf-8"))
    _check_road_files(world, m)
    folder = appearance_dir / version
    cfg = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    rig = None
    provenance = {}
    if rig_path:
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        if rig["schema"] != "roadworld.rig.v1" or rig["version"] != version or rig["world"] != m["id"]:
            raise ValueError("check rig and road package differ")
        provenance["rig"] = file_sha256(rig_path)
    geometry = held_out_frames(frames, cfg, m["source"], rig)
    if not sequence and (not rig or geometry != "unknown"):
        raise ValueError("use the original --sequence directory with a sequence world")
    if sequence:
        anchor = "ego_pose/000000.txt"
        if geometry == "unknown" or file_sha256(sequence / anchor) != m["source"]["inputs_sha256"][anchor]:
            raise ValueError("scan origin differs from this world")
    seen = {v["source_sha256"]["image"] for v in cfg["views"]}
    exposures = set()
    rows = []
    paired = []
    sensors = {}
    cv2.setNumThreads(1)
    for i, frame in enumerate(frames):
        paths, info = read_view(source, m, frame, provenance, rig)
        hashes = {k: file_sha256(p) for k, p in zip(("image", "dynamic_mask", "sky_mask"), paths)}
        capture, cam = info["capture_id"], info["camera_id"]
        if (capture, cam) in exposures or hashes["image"] in seen:
            raise ValueError("duplicate capture or reference image")
        seen.add(hashes["image"])
        exposures.add((capture, cam))
        if sequence:
            points, hashes["check_points"], hashes["scan_pose"] = scan_points(sequence, m["source"], capture)
        else:
            path = local_file(source, rig["frames"][frame]["check_points"])
            hashes["check_points"] = file_sha256(path)
            if isinstance(m["source"], dict) and hashes["check_points"] == m["source"].get("sha256"):
                raise ValueError("world input cannot serve as a check scan")
            with np.load(path, allow_pickle=False) as archive:
                points = archive["points"]
        _, layers, k = rectify(paths, info, cfg["width"])
        pose = _rigid_transform(info["world_from_camera"], "check pose")
        h, w = layers.shape
        signature = (w, h, k.tobytes())
        if signature not in sensors:
            if len(sensors) >= 4:
                sensors.pop(next(iter(sensors)))
            config = dict(width=w, height=h, K=k, ego_from_camera=np.eye(4))
            sensors[signature] = ProjectiveCamera(world, m, config, folder)
        camera = sensors[signature]
        if camera.context is None:
            raise ValueError("appearance has no visual context")
        old, _ = with_contact(camera.base.draw(pose, 0), camera.mesh, k)
        new = camera.draw(pose, 0, color_only="off")
        if not np.array_equal(new.actor_depth(), old, equal_nan=True):
            raise ValueError("visual context affected actor occlusion")
        values, total, supported = paired_pixels(points, pose, k, layers, old, new.depth_z_m, i)
        u, v = values[:, 1:3].T.astype(int)
        sensitivity = context_sensitivity(camera.context, new)
        paired.append(np.column_stack((values, sensitivity[v, u])))
        rows.append(
            dict(
                frame=frame,
                camera_id=cam,
                capture_id=capture,
                width=w,
                height=h,
                source_sha256=hashes,
                extended=total,
                supported=supported,
                paired=len(values),
                camera_minus_frame_s=info.get("camera_minus_frame_s"),
            )
        )
    samples = np.vstack(paired)
    report = dict(
        schema="roadworld.context-check.v1",
        world=m["id"],
        version=version,
        appearance_sha256=file_sha256(folder / "index.json"),
        calibration_sha256=provenance,
        geometry_holdout=geometry,
        rows=rows,
        columns=list(COLUMNS),
        perturbation=RADIUS_CHECK,
        stats=depth_stats(samples),
        code_sha256={
            n: file_sha256(ROOT / n)
            for n in (
                "tools/verify_context.py",
                "roadworld/depth_checks.py",
                "roadworld/appearance.py",
                "tools/build_appearance.py",
                "roadworld/point_camera.py",
            )
        },
    )
    return report, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--appearance-dir", type=Path, default=Path("assets/generated/appearance"))
    parser.add_argument("--sequence", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rig", type=Path)
    group.add_argument("--converted", type=Path)
    parser.add_argument("--frames", required=True, help="comma-separated check frame IDs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive = args.out.with_suffix(".npz")
    if args.out.suffix != ".json" or archive.exists() or args.out.exists():
        parser.error("choose an unused .json output name and matching .npz")
    report, samples = verify(
        args.world,
        args.appearance_dir,
        args.rig.parent if args.rig else args.converted,
        args.frames.split(","),
        sequence=args.sequence,
        rig_path=args.rig,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with archive.open("xb") as stream:
        np.savez_compressed(stream, samples=samples)
    report["sample_sha256"] = file_sha256(archive)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["stats"], allow_nan=False))


if __name__ == "__main__":
    main()
