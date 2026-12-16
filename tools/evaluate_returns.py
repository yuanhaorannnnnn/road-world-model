"""Compare two visual depth hypotheses against the *same* reference pixels.

Use --bundle with an independently prepared optical depth array or the
procedural exercise. Otherwise give reserved frames exactly as in
verify_context.py. Depth units are metres. No parameter fitting.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.depth_checks import distribution
from roadworld.returns import THRESHOLD, nearest
from roadworld.scene import file_sha256
from tools.prepare_returns import fitted
from tools.verify_observation import read_view
from tools.verify_returns import decoded, verify

COLUMNS = ["frame", "u", "v", "reference_z_m", "estimated_z_m", "alternative_z_m", "matched", "substituted"]


def stats(data):
    if not len(data):
        return {"count": 0}
    ref, estimate, alternative = data[:, 3:6].T
    if not np.isfinite(data).all() or np.any(data[:, 3:6] <= 0):
        raise ValueError("expected positive finite paired depths")
    before = abs(estimate - ref) / ref
    after = abs(alternative - ref) / ref
    return dict(
        count=len(data),
        matched=int(data[:, 6].sum()),
        estimated=distribution(before),
        alternative=distribution(after),
        improved=int((after < before).sum()),
        worsened=int((after > before).sum()),
        unchanged=int((after == before).sum()),
    )


def summary(data):
    return dict(all=stats(data), substituted=stats(data[data[:, 7] == 1]))


def bridge(view, world):
    # The analytic scene is isolated from all projection and control code.
    from numba import njit
    from tools import arc_scene

    m = json.loads((world / "manifest.json").read_bytes())
    if m["source"].get("synthetic") is not True or m["source"].get("source_id") != "arc-bay-v1":
        raise ValueError("analytic reference is only defined for the generated bridge exercise")

    @njit
    def trace(eye, rays):
        z = np.empty(len(rays))
        for i, r in enumerate(rays):
            d = arc_scene._ray(eye[0], eye[1], eye[2], r[0], r[1], r[2])[0]
            z[i] = d if d > 0.1 else np.nan
        return z

    out = np.full(view.z.shape, np.nan)
    v, u = np.nonzero(np.isin(view.planes["support.u8"], (6, 7)))
    rays = (
        np.column_stack((u + 0.5, v + 0.5, np.ones(len(u)))) @ np.linalg.inv(view.k).T @ view.pose[:3, :3].T
    )
    out[v, u] = trace(view.pose[:3, 3], rays)
    return out, dict(kind="procedural", generator_sha256=file_sha256(Path(arc_scene.__file__)))


def reference_depth(path, view):
    with np.load(path, allow_pickle=False) as reference:
        if reference["view_json_sha256"].item() != view.manifest:
            raise ValueError("reference is assigned to a different observation")
        depth = reference["depth_z_m"]
    if (
        depth.shape != view.z.shape
        or depth.dtype.kind != "f"
        or np.isinf(depth).any()
        or np.any(depth[np.isfinite(depth)] <= 0)
    ):
        raise ValueError("expected reference optical Z with NaN for missing pixels")
    return depth, dict(kind="user_supplied", file_sha256=file_sha256(path), independence="unknown")


def from_bundle(world, source, bundle, reference):
    check = verify(bundle, world=world, source=source)
    _, files = decoded(bundle)
    view = read_view(BytesIO(files["view.zip"]))
    if reference:
        truth, basis = reference_depth(reference, view)
    else:
        truth, basis = bridge(view, world)
    z = view.z
    variant = np.frombuffer(files["alternative.f32"], "<f4").reshape(z.shape)
    v, u = np.nonzero(np.isin(view.planes["support.u8"], (6, 7)) & np.isfinite(truth))
    from plyfile import PlyData

    returns = PlyData.read(BytesIO(files["returns.ply"]), mmap=False)["vertex"].data
    hit = np.zeros(z.shape, bool)
    hit[returns["v"], returns["u"]] = True
    selected = z[v, u] != variant[v, u]
    samples = np.column_stack(
        (np.zeros(len(u)), u, v, truth[v, u], z[v, u], variant[v, u], hit[v, u], selected)
    )
    row = dict(
        frame="view",
        paired=len(samples),
        extended=check["extended"],
        reference_missing=check["extended"] - len(samples),
        stats=summary(samples),
    )
    return samples, dict(
        world=check["world"],
        version=check["version"],
        reference=basis,
        bundle_sha256=file_sha256(bundle),
        projection=check,
        frames=[row],
    )


def from_frames(world, source, appearance, frames, *, rig_path=None, converted=None, sequence=None):
    """Use verify_context's masked reference scan and the same donor / scan split."""
    from tools.verify_context import verify as verify_context
    from tools.build_appearance import read_view as exposure

    folder = rig_path.parent if rig_path else converted
    doc, data = verify_context(world, appearance, folder, frames, sequence=sequence, rig_path=rig_path)
    manifest = json.loads((world / "manifest.json").read_bytes())
    key, version, points, bounds, _ = fitted(world, source)
    if key != doc["world"] or version != doc["version"]:
        raise ValueError("road version changed during comparison")
    rig = json.loads(rig_path.read_bytes()) if rig_path else None
    provenance = {"rig": file_sha256(rig_path)} if rig_path else {}
    rows = []
    blocks = []
    for i, row in enumerate(doc["rows"]):
        _, camera = exposure(folder, manifest, row["frame"], provenance, rig)
        h, w = row["height"], row["width"]
        x, y = camera["size"]
        k = np.diag([w / x, h / y, 1.0]) @ np.asarray(camera["K"], float)
        pose = np.asarray(camera["world_from_camera"], float)
        sample = data[data[:, 0] == i]
        u, v = sample[:, 1:3].astype(int).T
        mask = np.zeros((h, w), bool)
        mask[v, u] = True
        z, _ = nearest(points, np.asarray(bounds), pose, k, mask)
        raw = z[v, u]
        alt = sample[:, 4].astype(np.float32)
        present = np.isfinite(raw)
        changed = present & (abs(raw - alt) > THRESHOLD)
        alt[changed] = raw[changed]
        paired = np.column_stack((sample[:, :5], alt, present, changed))
        rows.append(dict(**row, stats=summary(paired)))
        blocks.append(paired)
    if provenance != doc["calibration_sha256"]:
        raise ValueError("calibration changed during comparison")
    return np.vstack(blocks), dict(
        world=key,
        version=version,
        appearance_sha256=doc["appearance_sha256"],
        reference=dict(
            kind="held_out_pixels",
            geometry_holdout=doc["geometry_holdout"],
            calibration_sha256=provenance,
            reference_code=doc["code_sha256"],
        ),
        frames=rows,
    )


def write(out, samples, info):
    if out.exists():
        raise FileExistsError("use a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        np.savez_compressed(result / "paired.npz", samples=samples)
        doc = dict(
            schema="roadworld.return-evaluation.v1",
            **info,
            columns=COLUMNS,
            stats=summary(samples),
            difference_m=THRESHOLD,
            paired_sha256=file_sha256(result / "paired.npz"),
            code_sha256={
                k: file_sha256(ROOT / k)
                for k in (
                    "tools/evaluate_returns.py",
                    "roadworld/returns.py",
                    "tools/prepare_returns.py",
                    "tools/build_point_world.py",
                    "tools/verify_returns.py",
                )
            },
            limits="Only extended pixels with reference. Shared calibration, time and occlusion may affect comparisons.",
        )
        (result / "summary.json").write_text(
            json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        result.rename(out)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="original fit NPZ or PLY root")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bundle", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--analytic-bridge", action="store_true")
    group.add_argument("--reference-depth", type=Path, help="NPZ with depth_z_m and view_json_sha256")
    group.add_argument("--rig", type=Path)
    group.add_argument("--converted", type=Path)
    p.add_argument("--sequence", type=Path, help="reserved scan root when different from --source")
    p.add_argument("--frames", help="comma-separated holdout identifiers")
    p.add_argument("--appearance-dir", type=Path)
    args = p.parse_args()
    if args.bundle:
        if (
            not (args.analytic_bridge or args.reference_depth)
            or args.sequence
            or args.frames
            or args.appearance_dir
        ):
            p.error("--bundle requires --reference-depth or --analytic-bridge and no frame inputs")
    elif not args.frames or not (args.rig or args.converted) or (args.sequence and not args.converted):
        p.error("provide --bundle, or --frames with --rig or --converted")
    if args.out.exists():
        p.error("use a new output directory")
    try:
        if args.bundle:
            data = from_bundle(args.world, args.source, args.bundle, args.reference_depth)
        else:
            data = from_frames(
                args.world,
                args.source,
                args.appearance_dir or Path("assets/generated/appearance"),
                args.frames.split(","),
                rig_path=args.rig,
                converted=args.converted,
                sequence=(args.sequence or args.source) if args.converted else None,
            )
        doc = write(args.out, *data)
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        AttributeError,
        OverflowError,
        IndexError,
        BadZipFile,
    ) as e:
        raise SystemExit(str(e)) from e
    print(json.dumps(doc["stats"], allow_nan=False))
    if not len(data[0]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
