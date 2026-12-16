"""Bind a local fitted PLY to a versioned guide for CPU and WebGL playback.

Use only the explicit operator-supplied training directory. Torch runs on the
CPU during conversion. The resulting world keeps no checkpoint or executable.
Optionally attach private, lossless holdout views for local visual review.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from roadworld.cpu_gaussian import BACKEND
from roadworld.engines import _camera_calibration, _check_road_files, REFERENCE_CHASSIS_CLEARANCE_M
from roadworld.review_plates import review
from roadworld.layered_camera import open_camera
from roadworld.reconstruction import write_splats
from roadworld.runtime import pose_matrix, chase_camera
from roadworld.scene import file_sha256
from roadworld.splat_fit import save_json
from tools.bind_gaussian import bind


def poster(out, manifest, appearance):
    spawn = manifest["spawn"]
    offset = spawn["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M - spawn["recorded_ego_origin_z_m"]
    config, _ = _camera_calibration(manifest, out, None, 960, offset)
    camera, _ = open_camera(out, manifest, config, root=appearance)
    half = spawn["yaw_rad"] * 0.5
    pose = pose_matrix(
        [spawn["x_m"], spawn["y_m"], spawn["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M],
        [0, 0, np.sin(half), np.cos(half)],
    )
    image = camera.draw(pose, 0.0, world_from_camera=chase_camera(pose))
    (out / "poster.jpg").write_bytes(image.jpeg(94))
    manifest["derived_sha256"]["poster.jpg"] = file_sha256(out / "poster.jpg")


def export(world, appearance, fit, dest, key, title=None, *, checks=None):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("select a new output directory")
    if dest.resolve().is_relative_to(world.resolve()) or not 1 <= len(key) <= 64:
        raise ValueError("select a distinct world outside the source")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".portable-") as tmp:
        out = Path(tmp) / "staged"
        model = fit / "background.pt"
        manifest = bind(world, model, fit / "binding.json", out, key, title, fit=fit / "fit.json")
        manifest["rgb"].pop("checkpoint")
        manifest["rgb"]["runtime"] = "portable"
        write_splats(model, manifest, out)
        poster(out, manifest, appearance)
        if checks is not None:
            review(out, manifest, checks)
        save_json(out / "manifest.json", manifest)
        _check_road_files(out, manifest)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        out.rename(dest)
    return dict(
        world=key,
        version=file_sha256(dest / "manifest.json"),
        backend=BACKEND,
        checks=manifest.get("fit_review", {}).get("views", 0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("world", "appearance", "fit", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title")
    parser.add_argument(
        "--checks", type=Path, help="attach LOCAL held-out RGB evidence; do not redistribute private captures"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            export(args.world, args.appearance, args.fit, args.out, args.id, args.title, checks=args.checks),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
