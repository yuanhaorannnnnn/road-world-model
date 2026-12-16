"""Check manually marked native-camera lane pixels against a v1 contact mesh.

Pass --rig for any calibrated pinhole sequence, or --converted-front for an
existing converted Waymo sequence. No raw image or workstation path is served.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.alignment import assess, intersect
from roadworld.camera import _rigid_transform
from roadworld.engines import _check_road_files
from roadworld.scene import file_sha256


def converted_camera(source, manifest, frame, provenance, sensor=0):
    """Read the selected recorded camera at its exposure, never the virtual renderer."""
    cameras = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")
    if not 0 <= sensor < len(cameras):
        raise ValueError("unknown converted camera")
    metadata = manifest["source"]
    origin = _rigid_transform(metadata["world_from_source"], "world_from_source")
    anchor = source / "ego_pose/000000.txt"
    if file_sha256(anchor) != metadata["inputs_sha256"]["ego_pose/000000.txt"]:
        raise ValueError("capture origin differs from the world package")
    initial = origin @ np.loadtxt(anchor)
    if not np.allclose(initial[:3, 3], 0, atol=1e-5):
        raise ValueError("coordinate origin mismatch")
    stem = f"{int(frame):06d}"

    def path(name):
        target = source / name
        if name not in provenance:
            provenance[name] = file_sha256(target)
        return target

    pose = path(f"ego_pose/{stem}_{sensor}.txt")
    rgb = source / f"images/{stem}_{sensor}.png"
    intrinsic = np.loadtxt(path(f"intrinsics/{sensor}.txt"))
    extrinsic = np.loadtxt(path(f"extrinsics/{sensor}.txt"))
    timestamps = json.loads(path("timestamps.json").read_text(encoding="utf-8"))
    with Image.open(rgb) as im:
        size = list(im.size)
    return rgb, dict(
        K=[
            [float(intrinsic[0]), 0.0, float(intrinsic[2])],
            [0.0, float(intrinsic[1]), float(intrinsic[3])],
            [0.0, 0.0, 1.0],
        ],
        distortion_k1_k2_p1_p2_k3=intrinsic[4:].tolist(),
        world_from_camera=(origin @ np.loadtxt(pose) @ extrinsic).tolist(),
        size=size,
        camera_minus_frame_s=timestamps[cameras[sensor]][stem] - timestamps["FRAME"][stem],
    )


def original_frame(manifest, frame, inputs, rig_path, rig, converted):
    """The annotation kit and the evidence calculator use the same native exposure."""
    if rig_path:
        info = rig["frames"][frame]
        root = rig_path.resolve().parent
        path = (root / info["image"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("rig image outside the local input directory")
        camera = {
            k: info[k]
            for k in (
                "world_from_camera",
                "K",
                "distortion_k1_k2_p1_p2_k3",
                "size",
            )
        }
    else:
        if not frame.isdecimal() or frame != str(int(frame)):
            raise ValueError("converted frame IDs must be canonical integers")
        path, camera = converted_camera(converted, manifest, frame, inputs)
    return path, camera


def check_camera_marks(package, marks_path, *, rig_path=None, converted=None, shift=1.0):
    package = package.resolve()
    raw = (package / "manifest.json").read_bytes()
    version = sha256(raw).hexdigest()
    manifest = json.loads(raw)
    _check_road_files(package, manifest)
    marks = json.loads(marks_path.read_text(encoding="utf-8"))
    identity = dict(world=manifest["id"], version=version)

    def check(doc, kind):
        if doc.get("schema") != "roadworld." + kind + ".v1" or any(
            doc.get(k) != v for k, v in identity.items()
        ):
            raise ValueError(f"{kind} belongs to another world or version")

    check(marks, "marks")
    if (rig_path is None) == (converted is None):
        raise ValueError("choose one camera source")
    inputs = {}
    rig = None
    if rig_path:
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        check(rig, "rig")
        inputs["rig"] = file_sha256(rig_path)
        if inputs["rig"] != marks["rig_sha256"]:
            raise ValueError("changed camera rig")
    with np.load(package / manifest["contact"]["mesh"], allow_pickle=False) as mesh:
        vertices, triangles = mesh["vertices"], mesh["triangles"]
    samples = []
    digest_groups = {}
    cameras = {}
    for group in ("fit", "check"):
        for frame, edges in marks[group].items():
            if not isinstance(edges, dict) or frame in cameras:
                raise ValueError("duplicate frame or missing boundary names")
            path, camera = original_frame(manifest, frame, inputs, rig_path, rig, converted)
            digest = file_sha256(path)
            if marks["frames_sha256"][frame] != digest:
                raise ValueError(f"changed image in frame {frame}")
            if digest_groups.setdefault(digest, group) != group:
                raise ValueError("image reused across fit and check groups")
            with Image.open(path) as im:
                if list(im.size) != camera["size"]:
                    raise ValueError("camera size differs from source image")
            cameras[frame] = {**camera, "image_sha256": digest, "group": group}
            seen = set()
            for edge, pixels in edges.items():
                for pixel in pixels:
                    if tuple(pixel) in seen:
                        raise ValueError("duplicate mark in one frame")
                    seen.add(tuple(pixel))
                    position = intersect(vertices, triangles, camera, pixel)
                    samples.append(
                        dict(
                            group=group,
                            frame=frame,
                            edge=edge,
                            uv=pixel,
                            xyz_m=position,
                        )
                    )
    if "camera_sha256" in marks:
        from roadworld.marking import frame_digest

        if frame_digest(cameras) != marks["camera_sha256"]:
            raise ValueError("the native cameras or fit/check assignment changed")
    result = assess(samples, manifest["spawn"], shift)
    result.update(
        schema="roadworld.alignment.v1",
        **identity,
        frames=cameras,
        marks_sha256=file_sha256(marks_path),
        calibration_sha256=inputs,
        method="parallel lines in the spawn frame; first positive ray hit; same-edge in-span checks",
        independent_survey=False,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--marks", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("assets/generated/evidence"))
    parser.add_argument("--shift-m", type=float, default=1.0)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rig", type=Path)
    group.add_argument("--converted-front", type=Path)
    args = parser.parse_args()
    result = check_camera_marks(
        args.world,
        args.marks,
        rig_path=args.rig,
        converted=args.converted_front,
        shift=args.shift_m,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / (result["version"] + ".alignment.json")
    serialized = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if dest.exists():
        if dest.read_text(encoding="utf-8") != serialized:
            raise FileExistsError("different alignment already exists; choose a new output directory")
    else:
        with dest.open("x", encoding="utf-8") as out:
            out.write(serialized)
    print(dest)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "world",
                    "fitted_points",
                    "unsupported_points",
                    "outside_fit_span",
                    "insufficient_fit",
                    "reference",
                    "left",
                    "right",
                    "relative_control",
                    "boundaries",
                )
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
