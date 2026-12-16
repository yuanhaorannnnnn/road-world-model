"""Verify a trained background against untouched exposures with the real driving camera."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.appearance import ProjectiveCamera
from roadworld.camera import _rigid_transform
from roadworld.gaussian import fit_camera_factory
from roadworld.engines import _check_road_files
from roadworld.image_evaluation import check_files, compare, pool
from roadworld.layered_camera import blend_rgb
from roadworld.scene import file_sha256
from roadworld.splat_fit import DIRECT_METHOD, save_json
from tools.build_appearance import local_file, read_view, rectify
from tools.verify_appearance import held_out_frames


def verify(
    world,
    appearance,
    fit,
    source,
    out,
    frames=None,
    rig_path=None,
    shift_m=1.0,
    notify=lambda *args: None,
    *,
    gsplat=False,
):
    if not np.isfinite(shift_m) or shift_m == 0:
        raise ValueError("choose a finite nonzero camera offset")
    cv2.setNumThreads(1)
    version = file_sha256(world / "manifest.json")
    manifest = json.loads((world / "manifest.json").read_bytes())
    _check_road_files(world, manifest)
    directory = appearance / version
    inputs = json.loads((directory / "index.json").read_bytes())
    index_hash = file_sha256(directory / "index.json")
    training = json.loads((fit / "fit.json").read_bytes())
    checkpoint = fit / "background.pt"
    if (
        training.get("schema") != "roadworld.fit.v1"
        or training["source"]["world"] != manifest["id"]
        or training["source"]["version"] != version
        or training["source"]["appearance"] != index_hash
        or file_sha256(checkpoint) != training["checkpoint_sha256"]
    ):
        raise ValueError("training inputs, checkpoint and road differ")
    rig = None
    provenance = {}
    if rig_path:
        rig = json.loads(rig_path.read_bytes())
        if rig["schema"] != "roadworld.rig.v1" or rig["version"] != version or rig["world"] != manifest["id"]:
            raise ValueError("check rig and road differ")
        provenance["rig"] = file_sha256(rig_path)
        if frames is None:
            frames = list(rig["frames"])
    split = held_out_frames(frames, inputs, manifest.get("source"), rig)
    evaluated = {view["source_sha256"]["image"] for view in inputs["views"]}
    exposed = set()
    out.mkdir(parents=True, exist_ok=False)
    direct = gsplat or training.get("method") == DIRECT_METHOD
    camera = fit_camera_factory(checkpoint, direct=direct)
    views = []
    photo = gs = None
    previous = None
    for i, frame in enumerate(frames):
        notify("check", i, len(frames))
        paths, info = read_view(source, manifest, frame, provenance, rig)
        hashes = {key: file_sha256(path) for key, path in zip(("image", "dynamic", "sky"), paths)}
        exposure = (info["capture_id"], info["camera_id"])
        if hashes["image"] in evaluated or exposure in exposed:
            raise ValueError("repeated image or training exposure")
        evaluated.add(hashes["image"])
        exposed.add(exposure)
        pose = _rigid_transform(info["world_from_camera"], "check pose")
        rgb, layers, k = rectify(paths, info, inputs["width"])
        if hashes != {key: file_sha256(path) for key, path in zip(("image", "dynamic", "sky"), paths)}:
            raise ValueError("reference changed during loading")
        h, w = layers.shape
        calibration = (w, h, k.tobytes())
        if calibration != previous:
            config = dict(width=w, height=h, K=k, ego_from_camera=np.eye(4))
            photo = ProjectiveCamera(world, manifest, config, directory)
            gs = camera(config)
            previous = calibration
        before = photo.base.draw(pose, 0)
        texture = photo.draw(pose, 0)
        trained = gs.draw(pose, 0)
        displaced = pose.copy()
        displaced[:3, 3] -= shift_m * pose[:3, 0]
        shifted = gs.draw(displaced, 0)
        data = dict(
            reference=rgb,
            mask=layers,
            pose=pose,
            shifted_pose=displaced,
            K=k,
            alpha=trained.alpha,
            texture_source=texture.ray_source,
        )
        for key, obs in (
            ("points", before),
            ("texture", texture),
            ("gaussian", trained),
            ("shifted", shifted),
        ):
            data[key] = obs.rgb
            data[key + "_z"] = obs.depth_z_m.astype(np.float32)
        extra = rig["frames"][frame] if rig else {}
        if "reference_z" in extra:
            path = local_file(source, extra["reference_z"])
            hashes["reference_z"] = file_sha256(path)
            data["reference_z"] = np.load(path, allow_pickle=False)
        data["layered"], data["blend"], data["fill"] = blend_rgb(
            texture.rgb, texture.ray_source, trained.rgb, trained.alpha
        )
        data["layered_z"] = data["texture_z"]
        archive = out / f"{i:04d}.npz"
        np.savez_compressed(archive, **data)
        row = dict(
            frame=frame,
            capture=info["capture_id"],
            camera=info["camera_id"],
            group=extra.get("group", info["camera_id"]),
            size=[w, h],
            source_sha256=hashes,
            archive_sha256=file_sha256(archive),
            **compare(data),
        )
        views.append(row)
    if (
        file_sha256(checkpoint) != training["checkpoint_sha256"]
        or file_sha256(directory / "index.json") != index_hash
        or file_sha256(world / "manifest.json") != version
    ):
        raise ValueError("source changed during verification")
    report = dict(
        schema="roadworld.reconstruction-check.v1",
        world=manifest["id"],
        version=version,
        appearance=index_hash,
        fit_sha256=file_sha256(fit / "fit.json"),
        visual_runtime="gsplat" if direct else "streetcrafter",
        checkpoint_sha256=training["checkpoint_sha256"],
        calibration_sha256=provenance,
        geometry_split=split,
        shift_left_m=shift_m,
        total=pool(views),
        views=views,
    )
    check_files(out, report)
    save_json(out / "report.json", report)
    notify("check", len(frames), len(frames))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "fit", "source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rig", type=Path, dest="rig_path")
    parser.add_argument("--frames", nargs="+")
    parser.add_argument("--appearance", type=Path, default=Path("assets/generated/appearance"))
    parser.add_argument("--shift-m", type=float, default=1.0)
    parser.add_argument(
        "--gsplat", action="store_true", help="verify the portable PLY and LDR sky via gsplat"
    )
    args = parser.parse_args()
    report = verify(**vars(args), notify=lambda *s: print(*s, flush=True))
    print(json.dumps(report["total"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
