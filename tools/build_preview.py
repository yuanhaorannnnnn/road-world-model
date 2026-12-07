"""Export the road package's StreetCrafter background and PhysX mesh for browser inspection."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from roadworld.camera import _rigid_transform
from roadworld.engines import _check_road_files
from roadworld.scene import file_sha256
from roadworld.sc_scene import load_scene


def build(package, output, checkpoint):
    import trimesh

    package = package.resolve()
    source = (package / "manifest.json").read_bytes()
    manifest = json.loads(source)
    digests = _check_road_files(package, manifest)
    mesh_name = manifest["contact"]["mesh"]
    checkpoint_digest = file_sha256(checkpoint)
    if checkpoint_digest != manifest["rgb"]["checkpoint_sha256"]:
        raise ValueError("Preview checkpoint SHA-256 does not match this road package")
    calibration = json.loads((package / manifest["calibration"]).read_text())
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
            geometry.add_geometry(trimesh.Trimesh(vertices=gltf_vertices, faces=faces, process=False),
                                  geom_name=label, node_name=label)
    curb = None
    if manifest["contact"]["material_ids"].get("1") == "steep right-edge transition":
        centers = vertices[triangles[materials == 1]].mean(axis=1)
        if len(centers):
            curb = centers[np.argmin(abs(centers[:, 0] - manifest["spawn"]["x_m"] - 15))].tolist()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as work:
        work = Path(work)
        model, _, _, _ = load_scene(checkpoint.resolve(), "street_gaussians", None)
        model.background.save_ply(str(work / "background.ply"))
        (work / "contact.glb").write_bytes(geometry.export(file_type="glb"))
        index = {
            "id": manifest["id"],
            "manifest_sha256": sha256(source).hexdigest(),
            "mesh_sha256": digests[mesh_name],
            "checkpoint_sha256": checkpoint_digest,
            "world_from_gaussian": world_from_gaussian.tolist(),
            "bounds": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
            "curb": curb,
            "splats": int(len(model.background.get_xyz)),
            "triangles": len(triangles),
            "assets": {},
        }
        for name in ("background.ply", "contact.glb"):
            asset = work / name
            target = f"{asset.stem}-{file_sha256(asset)[:16]}{asset.suffix}"
            asset.replace(output / target)
            index["assets"][name] = target
        (work / "index.json").write_text(json.dumps(index, indent=2) + "\n")
        (work / "index.json").replace(output / "index.json")
    print(f"{manifest['id']}: {index['splats']:,} splats, {index['triangles']:,} triangles → {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--road", type=Path, default=Path("assets/waymo002-v1"))
    parser.add_argument("--checkpoint", type=Path, help="override the path to the declared weights")
    parser.add_argument("--out", type=Path, default=Path("web/preview/data"))
    args = parser.parse_args()
    manifest = json.loads((args.road / "manifest.json").read_text())
    checkpoint = args.checkpoint or args.road / manifest["rgb"]["checkpoint"]
    build(args.road, args.out, checkpoint)


if __name__ == "__main__":
    main()
