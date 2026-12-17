"""Blender 4.3/bpy helper for ONE local asset or one artist-framed Cycles plate."""

import argparse
from pathlib import Path

import numpy as np


def export(bpy, collection, dest):
    """Bake evaluated modifiers and constant Principled factors to a Z-up prop."""
    deps = bpy.context.evaluated_depsgraph_get()
    vertices, triangles, normals, materials, pbr = [], [], [], [], []
    offset = 0
    for source in bpy.data.collections[collection].all_objects:
        if source.type != "MESH" or source.hide_render:
            continue
        obj = source.evaluated_get(deps)
        mesh = obj.to_mesh()
        try:
            mesh.calc_loop_triangles()
            matrix = np.array(obj.matrix_world, float)
            transform = matrix[:3, :3]
            slots = {}
            for tri in mesh.loop_triangles:
                idx = tri.material_index
                if idx not in slots:
                    mat = mesh.materials[idx] if len(mesh.materials) else None
                    node = (
                        next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                        if mat and mat.use_nodes
                        else None
                    )
                    if node:
                        inputs = [node.inputs[k] for k in ("Base Color", "Roughness", "Metallic")]
                        if any(a.is_linked for a in inputs):
                            raise ValueError("use a textured district GLB for linked shader maps")
                        c, r, m = (a.default_value for a in inputs)
                        factors = [*c[:3], r, m]
                    elif mat:
                        factors = [*mat.diffuse_color[:3], mat.roughness, mat.metallic]
                    else:
                        factors = [0.35, 0.35, 0.35, 0.75, 0.0]
                    slots[idx] = len(pbr)
                    pbr.append(factors)
                materials.append(slots[idx])
                triangles.append(np.asarray(tri.loops) + offset)
            xyz = np.array([mesh.vertices[loop.vertex_index].co[:] for loop in mesh.loops])
            n = np.array([v.vector[:] for v in mesh.corner_normals])
            if len(xyz):
                vertices.append(xyz @ transform.T + matrix[:3, 3])
                n = n @ np.linalg.inv(transform)
                normals.append(n / np.maximum(1.0e-12, np.linalg.norm(n, axis=1, keepdims=True)))
                offset += len(xyz)
        finally:
            obj.to_mesh_clear()
    if not triangles:
        raise ValueError("empty collection, realize Geometry Nodes instances before export")
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            vertices=np.vstack(vertices).astype("f4"),
            normals=np.vstack(normals).astype("f4"),
            triangles=np.array(triangles, "i4"),
            material_ids=np.array(materials, "i4"),
            pbr=np.array(pbr),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("blend", type=Path)
    cli.add_argument("--collection", default="Asset")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--plate", type=Path, help="optional Cycles JPEG from the active local camera")
    args = cli.parse_args()
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(args.blend.resolve()), use_scripts=False)
    export(bpy, args.collection, args.out)
    if args.plate:
        if args.plate.exists():
            raise ValueError("refusing to overwrite a plate")
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.render.image_settings.file_format = "JPEG"
        scene.render.filepath = str(args.plate.resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
