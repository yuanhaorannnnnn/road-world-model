"""Small, untrained Gaussian fixtures to test rigid registration and sky encodings.

Uses a synthetic road only. The default CPU step needs PyTorch and creates
two valid registrations and one deliberately displaced control outside the
library. --native also exercises the actual StreetCrafter/CUDA adapter and
fixed-input PhysX comparisons in sequence. No training or data download.
"""

import argparse
import gc
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.engines import _check_road_files, open_engines
from roadworld.replay import compare
from roadworld.runtime import pose_matrix, chase_camera
from roadworld.scene import file_sha256
from roadworld.view import capture_pose
from roadworld.worlds import World
from tools.bind_gaussian import bind

REBASED = np.array([[0.0, -1, 0, 8], [1.0, 0, 0, -4], [0.0, 0, 1.0, 2], [0.0, 0, 0, 1]])
SKY = (0.26, 0.54, 0.83)


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def weights(source, transform, encoding, dst):
    """Analytic discs with an axis aligned to each normal and constant SH colour."""
    import torch

    with np.load(source, allow_pickle=False) as arrays:
        points = arrays["points"].astype(float)
        axes = arrays["normals"].astype(float)
        color = arrays["rgb"].astype(float) / 255
        radius = np.broadcast_to(arrays["radius_m"], (len(axes),))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    tangent = np.cross(axes, np.eye(3)[np.argmin(abs(axes), axis=1)])
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    basis = np.stack([tangent, np.cross(axes, tangent), axes], axis=2)
    gaussian = (points - transform[:3, 3]) @ transform[:3, :3]
    rotations = Rotation.from_matrix(transform[:3, :3].T @ basis).as_quat()[:, [3, 0, 1, 2]]
    scales = np.log(radius[:, None] * np.array([[0.56, 0.56, 0.09]]))
    n = len(gaussian)

    def data(a):
        return torch.tensor(a, dtype=torch.float32)

    bg = dict(
        xyz=data(gaussian),
        feature_dc=data(((color - 0.5) / 0.28209479177387814)[:, None, :]),
        feature_rest=torch.empty(n, 0, 3),
        opacity=torch.full((n, 1), 2.25),
        scaling=data(scales),
        rotation=data(rotations),
        semantic=torch.empty(n, 0),
    )
    cube = data(SKY).expand(6, 16, 16, 3).contiguous()
    if encoding == "street_crafter":
        cube = torch.logit(cube)
    torch.save(dict(background=bg, sky_cubemap=dict(params=dict(sky_cube_map=cube))), dst)


def fixtures(world, root):
    world = world.resolve(strict=True)
    m = json.loads((world / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(m["source"], dict) or m["source"].get("synthetic") is not True:
        raise ValueError("use one of the synthetic CPU fixtures")
    _check_road_files(world, m)
    root.mkdir(parents=True, exist_ok=False)
    version = file_sha256(world / "manifest.json")
    shifted = REBASED.copy()
    yaw = m["spawn"]["yaw_rad"]
    shifted[:2, 3] += [-math.sin(yaw), math.cos(yaw)]
    packages = {}
    for case, transform, encoding in [
        ("reference", np.eye(4), "street_gaussians"),
        ("rebased", REBASED, "street_crafter"),
        ("shifted", shifted, "street_crafter"),
    ]:
        checkpoint = root / (encoding + ".pth")
        if case != "shifted":
            weights(world / m["lidar"]["surface"], transform, encoding, checkpoint)
        spec = dict(
            schema="roadworld.gaussian-binding.v1",
            world=m["id"],
            version=version,
            checkpoint_sha256=file_sha256(checkpoint),
            checkpoint_format=encoding,
            world_from_gaussian=transform.tolist(),
            basis="Synthetic untrained surfels. "
            + (
                "Negative control, shifted left by one metre."
                if case == "shifted"
                else "Known transform from the fixture generator."
            ),
        )
        link = root / (case + ".json")
        write(link, spec)
        ident = m["id"] + "-" + case
        package = root / ("controls" if case == "shifted" else "worlds") / ident
        label = {"reference": "原坐标", "rebased": "坐标变换", "shifted": "人为错位"}[case]
        bind(world, checkpoint, link, package, ident, m.get("title", m["id"]) + " · " + label)
        packages[case] = package
    return packages


def observations(package, out):
    engines, status = open_engines(package, None, None, 384, 60)
    if not status["ready"]:
        raise RuntimeError(status["error"])
    w = World(status["road"]["id"], status, engines)
    report = compare(w, dict(maneuver=w.proposed()))
    inspect = engines.inspect_camera
    origin = inspect()
    angle = engines.yaw
    vehicle = pose_matrix(engines.spawn, [0, 0, math.sin(angle / 2), math.cos(angle / 2)])
    poses = [origin, chase_camera(vehicle)]
    for parameters in (
        dict(forward_m=3),
        dict(left_m=1.45, yaw_deg=-10),
        dict(forward_m=6, up_m=1, pitch_deg=-8),
    ):
        poses.append(capture_pose(origin, angle, parameters))
    frames = [inspect(p)[0] for p in poses]
    rgb = np.stack([o.rgb for o in frames])
    z = np.stack([o.depth_z_m for o in frames])
    np.savez_compressed(out, poses=poses, rgb=rgb, depth=z)
    info = dict(
        world=w.key,
        version=w.version,
        format=status["camera"]["checkpoint_format"],
        renderer=status["camera"]["backend"],
        samples_sha256=file_sha256(out),
        trajectories={k: r["trajectory_sha256"] for k, r in report["runs"].items()},
    )
    return info, rgb, z


def verify(packages, root):
    import torch

    results = {}
    rgb = {}
    depth = {}
    for case, p in packages.items():
        results[case], rgb[case], depth[case] = observations(p, root / (case + ".npz"))
        gc.collect()
        torch.cuda.empty_cache()
    common = np.logical_and.reduce([np.isfinite(z) for z in depth.values()])
    if not common.any():
        raise ValueError("no common depth")
    for case, info in results.items():
        delta = abs(rgb[case].astype(np.int16) - rgb["reference"])
        union = np.isfinite(depth[case]) | np.isfinite(depth["reference"])
        shared = np.isfinite(depth[case]) & np.isfinite(depth["reference"])
        info.update(
            rgb_mae=float(delta.mean()),
            depth_mae_m=float(abs(depth[case][common] - depth["reference"][common]).mean(dtype=np.float64)),
            depth_iou=float(shared.sum() / union.sum()),
            paired_rgb_mae=[float(im.mean()) for im in delta],
        )
    matched = all(info["trajectories"] == results["reference"]["trajectories"] for info in results.values())
    closer = all(results["rebased"][k] < results["shifted"][k] for k in ("rgb_mae", "depth_mae_m"))
    doc = dict(cases=results, common_depth_pixels=int(common.sum()), trajectory_match=matched, closer=closer)
    write(root / "summary.json", doc)
    print(json.dumps(doc, allow_nan=False))
    return matched and closer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    packages = fixtures(args.world, args.out)
    print("Built untrained Gaussian fixtures", args.out)
    if args.native and not verify(packages, args.out):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
