"""Repair a known mask using disjoint calibrated views. Offline RGB study only."""

# ruff: noqa: E402 (direct CLI bootstraps the checkout before package imports)

import argparse
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Local entry point, run directly without installing the package.
from roadworld.appearance import ProjectiveCamera, SKY, STATIC
from roadworld.camera import _rigid_transform
from roadworld.engines import _check_road_files, _check_world_metadata
from roadworld.photo_checks import check_split
from roadworld.photographs import verify_source
from roadworld.scene import file_sha256
from roadworld.static_repair import (
    MAX_COST,
    REASONS,
    RISKS,
    check_native,
    probe_mask,
    repair_static,
    source_context,
)
from tools.build_appearance import read_view, rectify


def read_mask(path, shape):
    if path is None:
        return probe_mask(*shape)
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode not in ("1", "L") or image.size != shape[::-1]:
            raise ValueError("mask must be a rectified-size single-channel PNG")
        data = np.asarray(image.convert("L"))
    if ((data != 0) & (data != 255)).any() or not data.any():
        raise ValueError("mask must be binary 0/255 and nonempty")
    return data == 255


def _score(n, absolute):
    return dict(pixels=n, absolute_error=absolute, mae=absolute / (3 * n) if n else None)


def summarize(reference, target_layers, normal, shifted, context_bits):
    """Only score hidden static observations, separately on each paired domain."""
    static = target_layers == STATIC
    risk = normal.risk != 0
    visible = static & normal.supported
    common = visible & shifted.supported
    context = context_bits != 0
    counts = dict(
        requested=len(static),
        static=int(static.sum()),
        sky=int((target_layers == SKY).sum()),
        excluded=int((target_layers == 0).sum()),
        supported=int(normal.supported.sum()),
        unsupported=int((~normal.supported).sum()),
        static_missing=int((static & ~normal.supported).sum()),
        unscored_support=int((~static & normal.supported).sum()),
        sky_support=int(((target_layers == SKY) & normal.supported).sum()),
        excluded_support=int(((target_layers == 0) & normal.supported).sum()),
        source_context_pixels=int(context.sum()),
        source_context_static=int((visible & context).sum()),
        interpolated=int((normal.interpolated != 0).sum()),
        risk_pixels=int(risk.sum()),
        changed_static=int((visible & (normal.rgb != normal.projected).any(axis=1)).sum()),
    )
    counts.update({name: int((normal.reason == code).sum()) for code, name in REASONS.items()})
    counts.update({name: int(((normal.risk & code) != 0).sum()) for code, name in RISKS.items()})
    scores = {}
    for name, rgb, mask in (
        ("repair", normal.rgb, visible),
        ("projected", normal.projected, visible),
        ("nearest", normal.nearest, visible),
        ("shifted", shifted.rgb, static & shifted.supported),
        ("shifted_common", shifted.rgb, common),
        ("repair_vs_shifted", normal.rgb, common),
        ("primary_sources", normal.rgb, visible & ~context),
        ("primary_projected", normal.projected, visible & ~context),
        ("context_sources", normal.rgb, visible & context),
        ("context_projected", normal.projected, visible & context),
        ("risk", normal.rgb, visible & risk),
        ("no_flag", normal.rgb, visible & ~risk),
    ):
        error = abs(rgb[mask].astype(np.int16) - reference[mask])
        scores[name] = _score(int(mask.sum()), int(error.sum()))
    domains = {
        k: sha256(np.packbits(v).tobytes()).hexdigest()
        for k, v in (("visible", visible), ("shifted_common", common))
    }
    return dict(counts=counts, scores=scores, paired_domain_sha256=domains)


def pool(rows):
    counts = {k: sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]}
    scores = {}
    for name in rows[0]["scores"]:
        parts = [r["scores"][name] for r in rows]
        scores[name] = _score(sum(r["pixels"] for r in parts), sum(r["absolute_error"] for r in parts))
    return dict(counts=counts, scores=scores)


def _save(
    directory, reference, layers, mask, normal, shifted, native, primary, context_bits, shifted_context
):
    directory.mkdir()
    original = reference.copy()
    original[mask] = 0
    restored = original.copy()
    restored[mask] = normal.rgb
    projected = original.copy()
    projected[mask] = normal.projected
    support = np.zeros_like(mask)
    support[mask] = normal.supported
    risk = np.zeros_like(mask)
    risk[mask] = normal.risk != 0
    context = np.zeros_like(mask)
    context[mask] = context_bits != 0
    for key, data in (
        ("reference", reference),
        ("input", original),
        ("repaired", restored),
        ("projected", projected),
        ("mask", mask.astype(np.uint8) * 255),
        ("support", support.astype(np.uint8) * 255),
        ("risk", risk.astype(np.uint8) * 255),
        ("source_context", context.astype(np.uint8) * 255),
    ):
        Image.fromarray(data).save(directory / (key + ".png"), compress_level=2)
    sparse = {field.name: getattr(normal, field.name) for field in fields(normal)}
    sparse.update(
        {
            "shifted_" + field.name: getattr(shifted, field.name)
            for field in fields(shifted)
            if field.name not in ("flat", "indices")
        }
    )
    sparse.update(
        source_context=context_bits,
        shifted_source_context=shifted_context,
        target_layer=layers[mask],
        target_z_m=primary[mask],
        native_source=native.ray_source[mask],
    )
    np.savez_compressed(directory / "evidence.npz", **sparse)
    return {p.name: file_sha256(p) for p in sorted(directory.iterdir())}


def _frame(camera, reference, layers, info, image_hash, mask, directory, shift_left_m, cache):
    pose = _rigid_transform(info["world_from_camera"], "target pose")
    native = camera.draw(None, 0.0, world_from_camera=pose, color_only="off")
    # Codes 6/7 are visual context, not primary geometry. Never fill those rays.
    primary = np.where(np.isin(native.ray_source, (1, 2, 4, 5)), native.depth_z_m, np.nan)
    options = dict(
        capture_id=info["capture_id"], image_sha256=image_hash, mesh_mask=np.isin(native.ray_source, (4, 5))
    )
    normal = repair_static(camera, pose, primary, mask, **options)
    check_native(normal, native)
    shifted = repair_static(camera, pose, primary, mask, **options, shift_left_m=shift_left_m)
    context_bits = source_context(camera, normal, cache)
    shifted_context = source_context(camera, shifted, cache)
    summary = summarize(reference[mask], layers[mask], normal, shifted, context_bits)
    artifacts = _save(
        directory, reference, layers, mask, normal, shifted, native, primary, context_bits, shifted_context
    )
    return dict(
        directory=directory.name,
        size=[camera.width, camera.height],
        K=camera.K.tolist(),
        world_from_camera=pose.tolist(),
        donor_indices=normal.indices.tolist(),
        native_verified=True,
        artifacts_sha256=artifacts,
        **summary,
    )


def _sources(paths):
    return {key: file_sha256(path) for key, path in zip(("image", "dynamic_mask", "sky_mask"), paths)}


def run(
    world, appearance_dir, frames, out, *, converted=None, rig_path=None, mask_path=None, shift_left_m=1.0
):
    if (converted is None) == (rig_path is None):
        raise ValueError("supply either a converted sequence or a calibrated rig")
    if not frames or not all(frames) or len(set(frames)) != len(frames):
        raise ValueError("supply unique, nonempty frame IDs")
    if not np.isfinite(shift_left_m) or not shift_left_m:
        raise ValueError("negative control needs a nonzero finite displacement")
    root = converted if converted is not None else rig_path.parent
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if any(out.resolve().is_relative_to(p.resolve()) for p in (world, appearance_dir, root)):
        raise ValueError("choose a new output directory outside all source packages")
    raw = (world / "manifest.json").read_bytes()
    version = sha256(raw).hexdigest()
    manifest = json.loads(raw)
    _check_world_metadata(manifest)
    _check_road_files(world, manifest)
    if manifest["schema_version"] != 1 or manifest["rgb"].get("renderer") != "points":
        raise ValueError("expected a point road with calibrated static views")
    package = appearance_dir / version
    index = (package / "index.json").read_bytes()
    inputs = json.loads(index)
    rig, calibration = None, {}
    if rig_path is not None:
        encoded = rig_path.read_bytes()
        rig = json.loads(encoded)
        if rig["schema"] != "roadworld.rig.v1" or rig["world"] != manifest["id"] or rig["version"] != version:
            raise ValueError("target rig does not match road")
        calibration["rig"] = sha256(encoded).hexdigest()
    mask_hash = file_sha256(mask_path) if mask_path else None
    seen = {v["source_sha256"]["image"] for v in inputs["views"]}
    exposures, targets = set(), []
    source = manifest.get("source", {})
    for frame in frames:
        paths, info = read_view(root, manifest, frame, calibration, rig)
        split = check_split({info["capture_id"]}, inputs, source)
        if split == "unknown" and source.get("synthetic") is not True:
            raise ValueError("recorded target has no verified geometry split")
        hashes = _sources(paths)
        exposure = (info["capture_id"], info["camera_id"])
        if hashes["image"] in seen or exposure in exposures:
            raise ValueError("duplicate exposure or image in fit/check")
        seen.add(hashes["image"])
        exposures.add(exposure)
        targets.append((frame, paths, info, split, hashes))

    code = (
        "roadworld/static_repair.py",
        "tools/repair_view.py",
        "roadworld/appearance.py",
        "roadworld/point_camera.py",
        "roadworld/photo_checks.py",
        "tools/build_appearance.py",
        "tools/measure_lanes.py",
        "roadworld/parallax.py",
    )
    rows = []
    report = dict(
        schema="roadworld.static-repair.v2",
        world=manifest["id"],
        version=version,
        appearance_sha256=sha256(index).hexdigest(),
        synthetic=source.get("synthetic") is True,
        calibration_sha256=calibration,
        code_sha256={k: file_sha256(ROOT / k) for k in code},
        mask_sha256=mask_hash,
        mask="provided" if mask_path else "fixed_two_rectangles_v1",
        shift_left_m=shift_left_m,
        risks=RISKS,
        spread_flag_rgb=MAX_COST,
        reasons=REASONS,
        rgb_range=[0, 255],
        rows=rows,
        donors={},
        scope="offline masked static RGB; no new geometry or sensor output",
    )
    cv2.setNumThreads(1)
    camera = None
    cache = {}
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent, prefix=".repair-") as tmp:
        staging = Path(tmp) / "study"
        staging.mkdir()
        for i, (frame, paths, info, split, hashes) in enumerate(targets):
            reference, layers, k = rectify(paths, info, inputs["width"])
            if (
                camera is None
                or layers.shape != (camera.height, camera.width)
                or not np.array_equal(k, camera.K)
            ):
                config = dict(width=layers.shape[1], height=layers.shape[0], K=k, ego_from_camera=np.eye(4))
                camera = ProjectiveCamera(world, manifest, config, package)
                if camera.appearance_sha256 != report["appearance_sha256"]:
                    raise ValueError("appearance index changed during repair")
            mask = read_mask(mask_path, layers.shape)
            row = _frame(
                camera,
                reference,
                layers,
                info,
                hashes["image"],
                mask,
                staging / f"{i:03d}",
                shift_left_m,
                cache,
            )
            rows.append(
                dict(
                    frame=frame,
                    capture_id=info["capture_id"],
                    camera_id=info["camera_id"],
                    source_sha256=hashes,
                    geometry_holdout=split,
                    **row,
                )
            )
            for j in row["donor_indices"]:
                report["donors"][str(j)] = inputs["views"][j]
        verify_source(world, camera, dict(version=version, appearance=report["appearance_sha256"]))
        if any(_sources(paths) != hashes for _, paths, _, _, hashes in targets):
            raise ValueError("target image or mask changed during repair")
        if mask_path and file_sha256(mask_path) != mask_hash:
            raise ValueError("repair mask changed during repair")
        for name, digest in calibration.items():
            if file_sha256(rig_path if rig is not None else root / name) != digest:
                raise ValueError("target calibration changed during repair")
        report["summary"] = pool(rows)
        # Only numeric aggregates and fixed keys. Never serialize a source or a user-supplied identifier.
        public = dict(
            schema="roadworld.static-repair-summary.v1",
            synthetic=report["synthetic"],
            views=len(rows),
            shift_left_m=shift_left_m,
            **report["summary"],
        )
        compact = json.dumps(public, allow_nan=False, indent=2).encode("utf-8")
        (staging / "summary.json").write_bytes(compact)
        report["summary_sha256"] = sha256(compact).hexdigest()
        (staging / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        staging.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--appearance-dir", type=Path, required=True)
    parser.add_argument("--frames", required=True, help="comma-separated held-out exposure IDs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--converted", type=Path)
    group.add_argument("--rig", type=Path)
    parser.add_argument("--mask", type=Path, help="rectified binary PNG, white = hidden; default fixed probe")
    parser.add_argument("--shift-left-m", type=float, default=1.0, help="negative control only")
    parser.add_argument("--out", type=Path, required=True, help="new local directory")
    args = parser.parse_args()
    try:
        result = run(
            args.world,
            args.appearance_dir,
            args.frames.split(","),
            args.out,
            converted=args.converted,
            rig_path=args.rig,
            mask_path=args.mask,
            shift_left_m=args.shift_left_m,
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
