"""Construct a local optical test world using the public NPZ and rig paths.

The analytic generator only writes input files. Standard projective rendering,
evidence, simulation and browser paths consume the generated road package.
"""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.scene import file_sha256
from tools import arc_scene as scene
from tools.build_appearance import build as bake
from tools.build_point_world import build
from tools.build_scene import write_json
from tools.verify_appearance import verify as check_images
from tools.verify_context import verify as check_depth

KEY = "arc-bay"
TITLE = "海湾廊桥"
FIT = tuple(range(-6, 119, 4))
CHECK = (9, 37, 65, 93)
K = [[scene.FOCAL, 0.0, scene.WIDTH / 2], [0.0, scene.FOCAL, scene.HEIGHT / 2], [0.0, 0.0, 1.0]]


def unproject(z, transform, *, offset=0.0, stride=3):
    v, u = np.mgrid[: scene.HEIGHT : stride, : scene.WIDTH : stride].reshape(2, -1)
    keep = z[v, u] > 0
    v, u = v[keep], u[keep]
    xy1 = np.column_stack((u + offset, v + offset, np.ones_like(v)))
    camera = (xy1 @ np.linalg.inv(K).T) * z[v, u, None]
    return camera @ transform[:3, :3].T + transform[:3, 3], v, u


def render(folder, label, transform, *, check=False):
    image, z = scene.trace(transform)
    Image.fromarray(image).save(folder / (label + ".png"), compress_level=1)
    Image.fromarray((z == 0).astype(np.uint8) * 255).save(folder / (label + "-sky.png"))
    info = dict(
        image=label + ".png",
        sky_mask=label + "-sky.png",
        dynamic_mask="static.png",
        world_from_camera=transform.tolist(),
        K=K,
        size=[scene.WIDTH, scene.HEIGHT],
        distortion_k1_k2_p1_p2_k3=[0] * 5,
        capture_id=label,
        camera_id="front",
    )
    if check:
        _, centered = scene.trace(transform, 0.5)
        xyz, _, _ = unproject(centered, transform, offset=0.5)
        info["check_points"] = label + "-check.npz"
        np.savez(folder / info["check_points"], points=xyz)
        info["reference_z"] = label + "-optical.npy"
        info["group"] = ("采集线上" if label.startswith("axis-") else "向左 1.8 m、升高 0.5 m")
        np.save(folder / info["reference_z"], centered)
        return info, None, None
    xyz, v, u = unproject(z, transform)
    # A separate regular sweep covers the deck. Keep sparse surface samples
    # from each authored camera elsewhere, including rails and distant walls.
    result = abs(xyz[:, 2]) > 0.03
    return info, xyz[result], image[v[result], u[result]]


def source_package(folder):
    folder.mkdir(parents=True, exist_ok=False)
    Image.new("L", (scene.WIDTH, scene.HEIGHT), 0).save(folder / "static.png")
    x, y = np.mgrid[-12:135:0.09, -6.04:6.04:0.09].reshape(2, -1)
    deck = np.column_stack([x, y, np.zeros_like(x)])
    clouds = [deck]
    colors = [scene.deck(deck)]
    frames = {}
    for i, x in enumerate(FIT):
        name = f"survey-{i:02d}"
        spec, points, rgb = render(folder, name, scene.pose(x))
        frames[name] = spec
        clouds.append(points)
        colors.append(rgb)
    route = np.array([[-10.0, 0.0, 0.0], [128.0, 0.0, 0.0]])
    np.savez(
        folder / "road.npz", points=np.vstack(clouds).astype(np.float32), rgb=np.vstack(colors), route=route
    )
    return frames


def reference_views(folder):
    refs = {}
    for group, left, z in [("axis", 0.0, 2.0), ("offset", 1.8, 2.5)]:
        for x in CHECK:
            name = f"{group}-{x}"
            refs[name], _, _ = render(folder, name, scene.pose(x, left, z), check=True)
    return refs


def fit(tree):
    inputs = tree / "inputs" / KEY
    frames = source_package(inputs)
    package = tree / "worlds" / KEY
    archive = inputs / "road.npz"
    metadata = dict(
        dataset="Procedural pinhole reference",
        source_id=KEY + "-v1",
        synthetic=True,
        sha256=file_sha256(archive),
    )
    with np.load(archive, allow_pickle=False) as a:
        build(package, KEY, TITLE, a["points"], a["route"], a["rgb"], None, metadata, spawn_m=20.0)
    version = file_sha256(package / "manifest.json")
    rig = inputs / "survey.json"
    write_json(rig, dict(schema="roadworld.rig.v1", world=KEY, version=version, frames=frames))
    bake(package, tree / "appearance", inputs, list(frames), scene.WIDTH, rig_path=rig, context_path=archive)
    return version


def inspect(tree, version):
    inputs = tree / "inputs" / KEY
    package = tree / "worlds" / KEY
    refs = reference_views(inputs)
    rig = inputs / "checks.json"
    write_json(rig, dict(schema="roadworld.rig.v1", world=KEY, version=version, frames=refs))
    evidence = tree / "evidence"
    evidence.mkdir(exist_ok=True)
    name = evidence / (version + ".appearance-check.json")
    args = (package, tree / "appearance", inputs, list(refs))
    color = check_images(
        *args,
        rig_path=rig,
        view_dir=name.with_suffix(".views"),
        shift_m=1.0,
        sample_path=name.with_suffix(".pose.npz"),
    )
    write_json(name, color)
    depth, samples = check_depth(*args, rig_path=rig)
    archive = evidence / (version + ".context-check.npz")
    np.savez_compressed(archive, samples=samples)
    depth["sample_sha256"] = file_sha256(archive)
    write_json(archive.with_suffix(".json"), depth)


def generate(root):
    if (root / "worlds" / KEY).exists() or (root / "inputs" / KEY).exists():
        raise FileExistsError("choose a new --root or a library without this fixture")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".reference-") as work:
        tree = Path(work)
        print("Building metric road and calibrated views on CPU…", flush=True)
        version = fit(tree)
        print("Checking new camera poses…", flush=True)
        inspect(tree, version)
        # Publish only completed artifacts. Install the discoverable manifest last.
        outputs = [
            item
            for group in ("inputs", "appearance", "evidence", "worlds")
            for item in (tree / group).iterdir()
        ]
        for src in outputs:
            dst = root / src.relative_to(tree)
            if dst.exists() or dst.is_symlink():
                raise FileExistsError(dst)
        for src in outputs:
            dst = root / src.relative_to(tree)
            dst.parent.mkdir(exist_ok=True)
            src.rename(dst)
    return version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("assets/generated"))
    args = parser.parse_args()
    print(KEY, generate(args.root))


if __name__ == "__main__":
    main()
