"""Export the road package's StreetCrafter background and PhysX mesh for browser inspection."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from roadworld.camera import _rigid_transform
from roadworld.engines import _check_road_files
from roadworld.gaussian import background_state, export_field
from roadworld.scene import file_sha256


def export_scene(checkpoint, transform, vertices, folder, encoding="street_gaussians"):
    """Street Gaussians stores SH as [N, coefficient, RGB] and its sky as RGB.

    Read weights on CPU. The full PLY keeps the upstream channel-major SH
    layout. A separate sparse set of centres supports the inspection view,
    and must not be treated as measured returns.
    """
    from plyfile import PlyData, PlyElement

    state = background_state(checkpoint, encoding)
    n = export_field(state, folder, encoding)
    bg = state["background"]
    xyz = bg["xyz"].detach().numpy()
    opacity = bg["opacity"].detach().numpy()[:, 0]

    # Keep one actual Gaussian centre per 9 cm voxel near the contact mesh.
    # Impose a deterministic budget to limit work on lightweight WebGL clients.
    world = xyz @ transform[:3, :3].T + transform[:3, 3]
    margin = np.array([15.0, 15.0, 20.0])
    include = ((world >= vertices.min(axis=0) - margin) & (world <= vertices.max(axis=0) + margin)).all(
        axis=1
    )
    candidates = np.flatnonzero(include & (opacity > -2.0))
    if candidates.size:
        voxel = np.floor((world[candidates] - vertices.min(axis=0) + margin) / 0.09).astype("i8")
        _, keep = np.unique(np.ravel_multi_index(voxel.T, voxel.max(axis=0) + 1), return_index=True)
        chosen = candidates[keep]
        if len(chosen) > 450_000:
            chosen = np.random.default_rng(0).choice(chosen, 450_000, replace=False)
        rgb = np.clip((0.5 + 0.2820947918 * bg["feature_dc"].detach().numpy()[chosen, 0]) * 255, 0, 255)
        data = np.empty(
            len(chosen), dtype=[(k, "<f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
        )
        for i, key in enumerate("xyz"):
            data[key] = world[chosen, i]
        for i, key in enumerate(("red", "green", "blue")):
            data[key] = rgb[:, i]
        PlyData([PlyElement.describe(data, "vertex")], byte_order="<").write(folder / "centres.ply")

    return n


def build(package, output, checkpoint, *, versioned=False):
    import trimesh

    package = package.resolve()
    source = (package / "manifest.json").read_bytes()
    manifest = json.loads(source)
    digests = _check_road_files(package, manifest)
    mesh_name = manifest["contact"]["mesh"]
    checkpoint_digest = file_sha256(checkpoint)
    if checkpoint_digest != manifest["rgb"]["checkpoint_sha256"]:
        raise ValueError("Preview checkpoint SHA-256 does not match this road package")
    calibration = json.loads((package / manifest["calibration"]).read_text(encoding="utf-8"))
    world_from_gaussian = _rigid_transform(calibration["world_from_gaussian"], "world_from_gaussian")

    with np.load(package / mesh_name, allow_pickle=False) as mesh:
        vertices = mesh["vertices"]
        triangles = mesh["triangles"]
        materials = mesh["material_ids"]
    # glTF is Y-up. The viewer rotates this mesh back into the road Z-up frame.
    gltf_vertices = vertices[:, [0, 2, 1]] * [1, 1, -1]
    geometry = trimesh.Scene()
    for value, label in manifest["contact"]["material_ids"].items():
        faces = triangles[materials == int(value)]
        if len(faces):
            geometry.add_geometry(
                trimesh.Trimesh(vertices=gltf_vertices, faces=faces, process=False),
                geom_name=label,
                node_name=label,
            )
    curb = None
    if manifest["contact"]["material_ids"].get("1") == "steep right-edge transition":
        centers = vertices[triangles[materials == 1]].mean(axis=1)
        if len(centers):
            curb = centers[np.argmin(abs(centers[:, 0] - manifest["spawn"]["x_m"] - 15))].tolist()
    if versioned:
        output = output / sha256(source).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as work:
        work = Path(work)
        encoding = manifest["rgb"].get("checkpoint_format", "street_gaussians")
        count = export_scene(checkpoint.resolve(), world_from_gaussian, vertices, work, encoding)
        (work / "contact.glb").write_bytes(geometry.export(file_type="glb"))
        index = {
            "id": manifest["id"],
            "manifest_sha256": sha256(source).hexdigest(),
            "mesh_sha256": digests[mesh_name],
            "checkpoint_sha256": checkpoint_digest,
            "checkpoint_format": encoding,
            "world_from_gaussian": world_from_gaussian.tolist(),
            "bounds": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
            "curb": curb,
            "splats": count,
            "triangles": len(triangles),
            "assets": {},
        }
        for asset in sorted(work.iterdir()):
            name = asset.name
            target = f"{asset.stem}-{file_sha256(asset)[:16]}{asset.suffix}"
            asset.replace(output / target)
            index["assets"][name] = target
        (work / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        (work / "index.json").replace(output / "index.json")
    print(f"{manifest['id']}: {index['splats']:,} splats, {index['triangles']:,} triangles → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--road", type=Path, default=Path("assets/waymo002-v1"))
    parser.add_argument("--checkpoint", type=Path, help="override the path to the declared weights")
    parser.add_argument("--out", type=Path, default=Path("web/preview/data"))
    parser.add_argument(
        "--versioned", action="store_true", help="store each manifest in its own subdirectory"
    )
    args = parser.parse_args()
    manifest = json.loads((args.road / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = args.checkpoint or args.road / manifest["rgb"]["checkpoint"]
    build(args.road, args.out, checkpoint, versioned=args.versioned)


if __name__ == "__main__":
    main()
