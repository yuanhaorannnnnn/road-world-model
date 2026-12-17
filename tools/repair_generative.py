"""Offline comparison of provenance-locked RGB completion on frame directories."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roadworld.generative_repair import (  # noqa: E402
    apply_repair,
    evaluate_repair,
    get_backend,
    psnr_from_mse,
)

SCHEMA = "roadworld.generative-repair-eval.v1"
PALETTE = np.array([[0, 0, 0], [140, 145, 150], [54, 163, 224], [242, 174, 55], [211, 80, 170]], np.uint8)


def _rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def _map(path, shape, *, binary=False):
    with Image.open(path) as image:
        data = np.array(image)
    if data.shape != shape or data.dtype not in (np.uint8, np.bool_):
        raise ValueError(f"expected matching single-channel 8-bit map: {path}")
    if binary:
        if not np.isin(data, (0, 1, 255)).all():
            raise ValueError(f"non-binary mask: {path}")
        return data != 0
    return data


def read_frame(directory):
    rgb = _rgb(directory / "input.png")
    target = _rgb(directory / "reference.png")
    shape = rgb.shape[:2]
    mask_path = directory / "mask.png"
    mask = _map(mask_path, shape, binary=True) if mask_path.exists() else None
    prov_path = directory / "provenance.png"
    if prov_path.exists():
        prov = _map(prov_path, shape)
    elif (directory / "source.png").exists():
        # The five-code plane exported by synthesize.provenance.
        prov = _map(directory / "source.png", shape)
    elif (directory / "provenance.npy").exists():
        prov = np.load(directory / "provenance.npy", allow_pickle=False)
    else:
        if mask is None:
            raise ValueError(f"expected provenance or an explicit mask in {directory}")
        prov = np.where(mask, 0, 1).astype(np.uint8)
        support_path = directory / "support.png"
        if support_path.exists():
            # repair44 input is zero throughout the probe. Restore calibrated
            # samples only where the archive explicitly asserts support.
            support = _map(support_path, shape, binary=True) & mask
            projected = directory / "projected.png"
            if projected.exists():
                samples = _rgb(projected)
                if samples.shape != rgb.shape:
                    raise ValueError(f"misregistered projection: {projected}")
                rgb[support] = samples[support]
            prov[support] = 2
    return rgb, target, prov, mask


def conditioning_image(directory, target, control):
    path = directory / "conditioning.png"
    ref = _rgb(path) if path.exists() else target
    if control == "blank_ref":
        ref = np.zeros_like(ref)
    elif control == "shifted_ref":
        shifted = np.zeros_like(ref)
        shifted[:, 32:] = ref[:, :-32]
        ref = shifted
    return ref, "conditioning.png" if path.exists() else "reference.png (oracle)"


def save_panel(path, rgb, result, target):
    diff = np.clip(4 * np.abs(result.rgb.astype(np.int16) - target), 0, 255).astype(np.uint8)
    strip = np.hstack((rgb, result.rgb, target, diff, PALETTE[result.provenance]))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(path)


def _weighted(rows, key, count="pixels", power=1):
    n = sum(row[count] for row in rows)
    if n == 0:
        return None
    return sum(row[key] ** power * row[count] for row in rows if row[count]) / n


def _pool_seams(rows):
    return dict(
        border_pixels=sum(row["border_pixels"] for row in rows),
        **{
            key: _weighted(rows, key, "border_pixels")
            for key in ("before_grad_mean", "after_grad_mean", "reference_grad_mean")
        },
    )


def pool(frames):
    scores = [f["writable"] for f in frames]
    mse = _weighted(scores, "rmse", power=2)
    writable = dict(
        pixels=sum(s["pixels"] for s in scores),
        mae=_weighted(scores, "mae"),
        rmse=mse**0.5 if mse is not None else None,
        psnr=psnr_from_mse(mse) if mse is not None else None,
        ssim=_weighted(scores, "ssim"),
    )
    locked = {k: sum(f["locked"][k] for f in frames) for k in ("pixels", "changed_rgb", "changed_prov")}
    locked["max_abs_diff"] = max(f["locked"]["max_abs_diff"] for f in frames)
    pooled = dict(writable=writable, locked=locked, seam=_pool_seams([f["seam"] for f in frames]))
    actors = [f["actor_boundary"] for f in frames if "actor_boundary" in f]
    if actors:
        pooled["actor_boundary"] = dict(
            pixels=sum(a["pixels"] for a in actors),
            changed_rgb=sum(a["changed_rgb"] for a in actors),
            **_pool_seams(actors),
        )
    return pooled


def stopping_criteria(report, baseline_mae):
    locked = report["pooled"]["locked"]
    intact = locked["changed_rgb"] == locked["changed_prov"] == 0
    mae = report["pooled"]["writable"]["mae"]
    beats = mae < baseline_mae if mae is not None and baseline_mae is not None else None
    regression = any(frame["seam_regression"] for frame in report["frames"])
    return dict(
        locked_intact=intact,
        beats_pushpull_mae=beats,
        seam_regression=regression,
        default_enable_allowed=intact and beats is True and not regression,
    )


def run(args):
    directories = sorted(p.parent for p in args.suite_dir.rglob("input.png"))
    if args.max_frames is not None:
        directories = directories[: args.max_frames]
    if not directories:
        raise ValueError(f"no frames selected in {args.suite_dir}")
    backends = {}
    for name in args.backends.split(","):
        name = name.strip()
        options = (
            dict(model_dir=args.model_dir, device=args.device, max_side=args.max_side)
            if name == "difix_ref"
            else {}
        )
        backends[name] = get_backend(name, **options)
    reports = {name: dict(license_notice=b.license_notice, frames=[]) for name, b in backends.items()}
    for index, directory in enumerate(directories):
        rgb, target, prov, mask = read_frame(directory)
        ref, source = conditioning_image(directory, target, args.negative_control)
        for name, backend in backends.items():
            options = {"seed": index} if name == "difix_ref" else {}
            result = apply_repair(
                rgb, prov, backend, mask=mask, reference_rgb=ref, feather_px=args.feather_px, **options
            )
            metrics = evaluate_repair(rgb, result, target, before_prov=prov)
            seam = metrics["seam"]
            black = not rgb[result.writable_mask].any()
            regression = (
                not black
                and seam["border_pixels"] > 0
                and seam["after_grad_mean"] > 1.15 * seam["before_grad_mean"]
            )
            frame = dict(
                directory=str(directory.relative_to(args.suite_dir)),
                conditioning=source,
                black_void=black,
                seam_regression=regression,
                audit=result.audit,
                **metrics,
            )
            if name == "difix_ref":
                frame["seed"] = index
            if args.save_panels:
                panel = Path(name) / f"{index:04d}.png"
                save_panel(args.out / panel, rgb, result, target)
                frame["panel"] = str(panel)
            reports[name]["frames"].append(frame)
    for report in reports.values():
        report["pooled"] = pool(report["frames"])
    baseline = reports["pushpull"]["pooled"]["writable"]["mae"] if "pushpull" in reports else None
    for report in reports.values():
        report.update(stopping_criteria(report, baseline))
    summary = dict(
        schema=SCHEMA,
        suite_dir=str(args.suite_dir),
        frame_count=len(directories),
        negative_control=args.negative_control,
        feather_px=args.feather_px,
        max_side=args.max_side,
        backends=reports,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", required=True, type=Path)
    parser.add_argument("--backends", default="pushpull,telea,hybrid_pushpull_telea")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-side", type=int)
    parser.add_argument("--feather-px", type=int, default=0)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--save-panels", action="store_true")
    parser.add_argument("--negative-control", choices=("blank_ref", "shifted_ref"))
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    print(run(args))


if __name__ == "__main__":
    main()
