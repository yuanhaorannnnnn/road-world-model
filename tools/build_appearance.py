"""Bake local masked RGB and depth support for the projective CPU camera.

A calibrated rig may supply arbitrary cameras and masks. Raw images are read
offline only. Local output stays outside the web root.
"""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.appearance import (
    CONTEXT,
    PARALLAX,
    FILES,
    SKY,
    STATIC,
    ProjectiveCamera,
    extend_depth,
    load_mesh,
    with_contact,
)
from roadworld.camera import _rigid_transform
from roadworld.engines import _check_road_files
from roadworld.point_camera import PointCamera
from roadworld.runtime import pose_matrix
from roadworld.scene import file_sha256
from tools.measure_lanes import converted_camera
from tools.build_point_world import read_sequence, xyz
from tools.build_scene import visible_surface


def local_file(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("input outside rig directory")
    return path


def read_view(root, manifest, frame, provenance, rig=None):
    if rig is None:
        sample, _, sensor = frame.partition("@")
        camera_id = int(sensor or "0")
        if not sample.isdigit() or (sensor and not sensor.isdigit()):
            raise ValueError("expected a frame ID optionally followed by @camera")
        image, camera = converted_camera(root, manifest, sample, provenance, camera_id)
        camera.update(camera_id=str(camera_id), capture_id=str(int(sample)))
        mask = root / "dynamic_mask" / image.name
        sky = root / "sky_mask" / image.name
    else:
        view = rig["frames"][frame]
        image, mask, sky = [local_file(root, view[k]) for k in ("image", "dynamic_mask", "sky_mask")]
        camera = {k: view[k] for k in ("world_from_camera", "size", "K", "distortion_k1_k2_p1_p2_k3")}
        camera.update(
            camera_id=str(view.get("camera_id", "0")), capture_id=str(view.get("capture_id", frame))
        )
    return (image, mask, sky), camera


def rectify(paths, camera, width):
    rgb, dynamic, sky = paths
    cols, rows = camera["size"]
    if type(cols) != int or type(rows) != int or min(cols, rows) <= 0:
        raise ValueError("image dimensions must be positive integers")
    height = round(rows * width / cols)
    pinhole = np.asarray(camera["K"], float)
    distortion = np.asarray(camera["distortion_k1_k2_p1_p2_k3"], float)
    if (
        pinhole.shape != (3, 3)
        or not np.isfinite(pinhole).all()
        or pinhole[0, 1] != 0
        or pinhole[1, 0] != 0
        or distortion.shape != (5,)
        or not np.isfinite(distortion).all()
    ):
        raise ValueError("invalid camera intrinsics or distortion")
    if min(pinhole[0, 0], pinhole[1, 1]) <= 0 or not np.allclose(pinhole[2], [0.0, 0.0, 1.0]):
        raise ValueError("expected positive pinhole focal lengths")
    k = np.diag([width / cols, height / rows, 1.0]) @ pinhole
    # Simulator rays use half-integer centres, OpenCV's destination grid uses integers.
    cv_k = k.copy()
    cv_k[:2, 2] -= 0.5
    u, v = cv2.initUndistortRectifyMap(pinhole, distortion, None, cv_k, (width, height), cv2.CV_32FC1)

    def read(path, mode):
        with Image.open(path) as im:
            if im.size != (cols, rows):
                raise ValueError("RGB/mask size differs from calibration")
            return np.asarray(im.convert(mode))

    colors = cv2.remap(read(rgb, "RGB"), u, v, cv2.INTER_LINEAR)
    # A masked-out pixel must not leak via a bilinear filter at the border.
    invalid = cv2.remap(
        (read(dynamic, "L") > 0).astype(np.uint8) * 255,
        u,
        v,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    sky = cv2.remap((read(sky, "L") > 0).astype(np.uint8) * 255, u, v, cv2.INTER_LINEAR)
    layers = np.zeros((height, width), np.uint8)
    layers[(invalid == 0) & (sky == 255)] = SKY
    layers[(invalid == 0) & (sky == 0)] = STATIC
    colors[layers == 0] = 0
    return colors, layers, k


def build_context(path, manifest, work):
    """Reconstruct a coarser field from the same input, with no check points."""
    metadata = manifest["source"]
    if path.is_dir():
        points, route, colors, _, desc = read_sequence(path, metadata["frames"], metadata["stride"])
        if desc["inputs_sha256"] != metadata["inputs_sha256"]:
            raise ValueError("context and world source scans differ")
    else:
        if metadata.get("sha256") != file_sha256(path):
            raise ValueError("context and world input differ")
        with np.load(path, allow_pickle=False) as data:
            points, route, colors = (
                xyz(data["points"], "points"),
                xyz(data["route"], "route"),
                data.get("rgb"),
            )
    bounds = np.array([route.min(0) - 60.0, route.max(0) + 60.0])
    keep = ((points >= bounds[0]) & (points < bounds[1])).all(1)
    if not np.isfinite(points).all():
        raise ValueError("expected finite context points")
    info = visible_surface(
        points[keep],
        work,
        bounds=bounds,
        colors=colors[keep] if colors is not None else None,
        spacing=0.35,
        canonical_normals=metadata.get("synthetic") is True,
    )
    (work / "visible_surface.npz").rename(work / CONTEXT)
    return info


def bake_parallax(work, doc, inputs, depths):
    from roadworld.parallax import INV_Z, MAX_COST, plane_samples, reduced_image, witnesses

    views = doc["views"]
    poses = np.array([v["world_from_camera"] for v in views])
    groups = [v["camera_id"] for v in views]
    data = np.lib.format.open_memmap(work / PARALLAX, mode="w+", dtype=np.uint8, shape=(*depths.shape, 4))

    def load(i):
        paths, info = inputs[i]
        digests = views[i]["source_sha256"]
        if any(
            file_sha256(path) != digests[key]
            for key, path in zip(("image", "dynamic_mask", "sky_mask"), paths)
        ):
            raise ValueError("input changed during parallax bake")
        return rectify(paths, info, doc["width"])

    @lru_cache(maxsize=6)
    def reference(i):
        return (*reduced_image(*load(i)), poses[i])

    support = 0
    for i, entry in enumerate(views):
        ids = witnesses(poses[:, :3, 3], poses[:, :3, 2], groups, i)
        rgb, layers, _ = load(i)
        height = layers.shape[0]
        sample = plane_samples(rgb, layers, depths[i, :height], reference(i), [reference(j) for j in ids])
        entry["witnesses"] = [views[j]["frame"] for j in ids]
        entry["color_samples"] = int(np.count_nonzero(sample[:, :, 3]))
        support += entry["color_samples"]
        data[i, :height] = sample
        data[i, height:] = 0
    reference.cache_clear()
    if not support:
        raise ValueError(
            "no valid colour matches, supply distinct poses of the same camera or omit --parallax"
        )
    data.flush()
    doc["sha256"][PARALLAX] = file_sha256(work / PARALLAX)
    doc["parallax"] = dict(
        schema="roadworld.parallax.v1",
        hypotheses_inverse_m=INV_Z.tolist(),
        max_patch_mae=MAX_COST,
        colour_only=True,
    )


def build(
    package,
    output,
    source,
    frames,
    width=960,
    *,
    rig_path=None,
    context_path=None,
    parallax=False,
    progress=None,
):
    if not 96 <= width <= 1920 or not frames or len(frames) != len(set(frames)):
        raise ValueError("supply unique frames and a width in [96,1920]")
    package = package.resolve()
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    _check_road_files(package, manifest)
    if manifest["rgb"].get("renderer") != "points":
        raise ValueError("provide a point world for projective appearance")
    version = file_sha256(package / "manifest.json")
    directory = output / version
    if directory.exists():
        raise FileExistsError(f"appearance exists: {directory}")
    doc = dict(
        schema="roadworld.appearance.v1",
        world=manifest["id"],
        version=version,
        views=[],
        calibration_sha256={},
        sha256={},
        width=width,
        mask_convention="nonzero dynamic or resampling boundary excluded, nonzero sky at infinity",
    )
    rig = None
    if rig_path:
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        if rig["schema"] != "roadworld.rig.v1" or rig["version"] != version or rig["world"] != manifest["id"]:
            raise ValueError("rig and road package differ")
        doc["calibration_sha256"]["rig"] = file_sha256(rig_path)
    mesh = load_mesh(package, manifest)
    camera = None
    context = None
    output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=output, prefix=".bake-") as tmp:
        work = Path(tmp) / "appearance"
        work.mkdir()
        if context_path:
            doc["visual_context"] = build_context(context_path, manifest, work)
        inputs = [read_view(source, manifest, frame, doc["calibration_sha256"], rig) for frame in frames]
        # Pad only storage, never scale or stretch a source view to a different aspect ratio.
        max_height = max(round(info["size"][1] * width / info["size"][0]) for _, info in inputs)
        if max_height < 1 or max_height > 4 * width:
            raise ValueError("invalid sensor aspect ratio")
        if len(set((d["camera_id"], d["capture_id"]) for _, d in inputs)) != len(inputs):
            raise ValueError("duplicate capture for the same camera")
        for i, (frame, (paths, info)) in enumerate(zip(frames, inputs)):
            rgb, layers, k = rectify(paths, info, width)
            height = layers.shape[0]
            pose = _rigid_transform(info["world_from_camera"], "source pose")
            if camera is None:

                def mapped(name, dtype, shape):
                    return np.lib.format.open_memmap(work / name, mode="w+", dtype=dtype, shape=shape)

                shape = (len(frames), max_height, width)
                images = mapped(FILES[0], np.uint8, (*shape, 3))
                masks = mapped(FILES[1], np.uint8, shape)
                depths = mapped(FILES[2], np.float32, shape)
                config = dict(width=width, height=height, ego_from_camera=np.eye(4), K=k)
                camera = PointCamera(package / manifest["lidar"]["surface"], config)
                if context_path:
                    context = PointCamera(work / CONTEXT, config)
            camera.height = height
            camera.K = k
            raw = camera.draw(np.eye(4), 0, world_from_camera=pose)
            depth, _ = with_contact(raw, mesh, k)
            if context:
                context.K = k
                context.height = height
                extend_depth(raw, depth, context)
            # Store only useful static samples. Unknown color and depth stay missing.
            layers[(layers == STATIC) & ~np.isfinite(depth)] = 0
            rgb[layers == 0] = 0
            images[i, :height] = rgb
            masks[i, :height] = layers
            depths[i, :height] = depth
            if height < max_height:
                images[i, height:] = 0
                masks[i, height:] = 0
                depths[i, height:] = np.nan
            doc["views"].append(
                dict(
                    frame=frame,
                    camera_id=info["camera_id"],
                    capture_id=info["capture_id"],
                    height=height,
                    world_from_camera=pose.tolist(),
                    K=k.tolist(),
                    source_sha256={
                        name: file_sha256(path)
                        for name, path in zip(("image", "dynamic_mask", "sky_mask"), paths)
                    },
                    static_fraction=float(np.mean(layers == STATIC)),
                    sky_fraction=float(np.mean(layers == SKY)),
                )
            )
            if progress:
                progress(i + 1)
        for array in (images, masks, depths):
            array.flush()
        doc["sha256"] = {name: file_sha256(work / name) for name in FILES}
        if context_path:
            doc["sha256"][CONTEXT] = file_sha256(work / CONTEXT)
        if parallax:
            bake_parallax(work, doc, inputs, depths)
        (work / "index.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if "spawn" in manifest:
            # Render a calibrated preview on the supported road. Never pin a
            # raw RGB input to a world card or load a simulator for thumbnails.
            spawn = manifest["spawn"]
            half = spawn["yaw_rad"] * 0.5
            center = [spawn["x_m"], spawn["y_m"], spawn["road_z_m"] + 0.59]
            base = pose_matrix(center, [0.0, 0.0, np.sin(half), np.cos(half)])
            from roadworld.engines import _camera_calibration

            calibration, _ = _camera_calibration(
                manifest,
                package,
                None,
                width,
                center[2] - spawn["recorded_ego_origin_z_m"],
            )
            # The first input exposure can have a different FOV, aspect
            # ratio or rig. Preview the actual virtual driving camera.
            camera = ProjectiveCamera(package, manifest, calibration, work)
            frame = camera.draw(base, 0.0)
            (work / "cover.jpg").write_bytes(frame.jpeg(94))
            doc["sha256"]["cover.jpg"] = file_sha256(work / "cover.jpg")
            (work / "index.json").write_text(
                json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        os.rename(work, directory)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("assets/generated/appearance"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument(
        "--context", type=Path, help="optional original NPZ or sequence, for a visual-only coarse layer"
    )
    parser.add_argument(
        "--parallax", action="store_true", help="match static colour for uncovered rays, without adding depth"
    )
    parser.add_argument("--frames", required=True, help="comma-separated frame IDs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--converted-front",
        "--converted",
        type=Path,
        help="converted source root. Frame IDs may include @camera",
    )
    group.add_argument("--rig", type=Path)
    args = parser.parse_args()
    directory = build(
        args.world,
        args.out,
        args.rig.parent if args.rig else args.converted_front,
        args.frames.split(","),
        args.width,
        rig_path=args.rig,
        context_path=args.context,
        parallax=args.parallax,
    )
    print(directory)


if __name__ == "__main__":
    main()
