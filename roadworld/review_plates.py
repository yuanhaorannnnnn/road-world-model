"""Lossless, local-only visual comparisons bound to a calibrated world.

The CLI can re-render a new portable CPU result. Studio retains the original
GPU measurements only when the operator asks to attach the held-out images.
"""

import json

import numpy as np
from PIL import Image

from .camera import _rigid_transform
from .cpu_gaussian import BACKEND, PortableCamera, load_model
from .image_evaluation import check_files, compare, pool
from .layered_camera import blend_rgb
from .scene import file_sha256
from .splat_fit import save_json

PLATES = ("reference", "points", "texture", "gaussian", "layered", "shifted")


def _record(out, manifest, filename):
    manifest["derived_sha256"][filename] = file_sha256(out / filename)


def review(out, manifest, checks, *, replay_cpu=True):
    report = json.loads((checks / "report.json").read_bytes())
    origin = manifest["gaussian_binding"]
    guide = manifest["rgb"]["guide"]
    if (
        origin["parent"] != report["world"]
        or origin["parent_version"] != report["version"]
        or guide["appearance"] != report["appearance"]
        or guide["fit_sha256"] != report["fit_sha256"]
        or manifest["rgb"]["checkpoint_sha256"] != report["checkpoint_sha256"]
        or not 0 < abs(report["shift_left_m"]) <= 500
    ):
        raise ValueError("holdout evidence and fit do not match")
    check_files(checks, report)
    if replay_cpu:
        backend = BACKEND
        model = load_model(out, manifest)
    else:
        from .gsplat_camera import BACKEND as direct_backend

        backend = {"gsplat": direct_backend, "streetcrafter": "streetcrafter"}[report["visual_runtime"]]
    rows = []
    for i, item in enumerate(report["views"]):
        path = checks / f"{i:04d}.npz"
        if file_sha256(path) != item["archive_sha256"]:
            raise ValueError("holdout inputs changed during export")
        with np.load(path, allow_pickle=False) as z:
            data = dict(z)
        w, h = item["size"]
        pose = _rigid_transform(data["pose"], "holdout")
        negative = pose.copy()
        negative[:3, 3] -= report["shift_left_m"] * pose[:3, 0]
        if not np.allclose(data["shifted_pose"], negative, atol=1e-8, rtol=0):
            raise ValueError("negative control is not a lateral shift")
        if replay_cpu:
            camera = PortableCamera(model, dict(width=w, height=h, K=data["K"], ego_from_camera=np.eye(4)))
            frame = camera.draw(pose, 0.0)
            wrong = camera.draw(negative, 0.0)
            data.update(
                gaussian=frame.rgb,
                gaussian_z=frame.depth_z_m,
                alpha=frame.alpha,
                shifted=wrong.rgb,
                shifted_z=wrong.depth_z_m,
            )
            data["layered"], data["blend"], data["fill"] = blend_rgb(
                data["texture"], data["texture_source"], frame.rgb, frame.alpha
            )
        metrics = compare(data)
        # Keep RGB pixels lossless. Last panel is data, never display it as a photograph.
        pair = (data["mask"] == 1) & np.isfinite(data["gaussian_z"]) & np.isfinite(data["shifted_z"])
        common = (
            (data["mask"] == 1)
            & np.isfinite(data["gaussian_z"])
            & np.isfinite(data["points_z"])
            & np.isfinite(data["texture_z"])
        )
        if int(pair.sum()) != metrics["pair"] or int(common.sum()) != metrics["common"]:
            raise ValueError("support mask mismatch")
        channel = np.stack([data["mask"], data["blend"], data["fill"]], axis=-1)
        coverage = np.stack([common, pair, np.isfinite(data["texture_z"])], axis=-1).astype(np.uint8) * 255
        plate = np.vstack(
            [np.hstack([data[PLATES[j]], data[PLATES[j + 1]]]) for j in range(0, 6, 2)]
            + [np.hstack([channel, coverage])]
        )
        filename = f"fit-{i:04d}.png"
        Image.fromarray(plate).save(out / filename, compress_level=2)
        _record(out, manifest, filename)
        rows.append(
            dict(
                **{k: item[k] for k in ("frame", "capture", "camera", "group", "size", "archive_sha256")},
                **metrics,
                plate_sha256=manifest["derived_sha256"][filename],
                K=data["K"].tolist(),
                pose=pose.tolist(),
            )
        )
    index = dict(
        schema="roadworld.fit-review.v1",
        backend=backend,
        source=origin["parent"],
        source_version=origin["parent_version"],
        fit_sha256=guide["fit_sha256"],
        checkpoint_sha256=manifest["rgb"]["checkpoint_sha256"],
        evidence_sha256=file_sha256(checks / "report.json"),
        geometry_split=report["geometry_split"],
        shift_left_m=report["shift_left_m"],
        total=pool(rows),
        views=rows,
    )
    save_json(out / "fit-review.json", index)
    _record(out, manifest, "fit-review.json")
    manifest["fit_review"] = dict(views=len(rows), reference="private_held_out_views")
