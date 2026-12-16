"""Build the optional, original PBR traffic library with Blender 4.3.

python -m tools.build_fleet samples /tmp/roadworld-fleet.npz
/path/to/bpy/python tools/build_fleet.py bake /tmp/roadworld-fleet.npz web/preview/fleet.glb

Separating the numeric stage lets Blender run in an isolated environment.
Only the resulting GLB is required by a browser. No Blender deps at runtime.
"""

import argparse
from pathlib import Path
import numpy as np


def samples(out):
    from roadworld.composite import VehicleInstance, _surfaces, _wheel_support
    from roadworld.composite_mesh import wheel_geometry
    from roadworld.traffic import STYLES

    data = {}
    for model, size in STYLES.items():
        car = VehicleInstance(np.eye(4), tuple(v / 2 for v in size), 1, model=model)
        vertices, normals, kinds = _surfaces(car)
        radius, z = _wheel_support(car)
        half = min(0.14, size[1] * 0.09)
        n = len(wheel_geometry(radius, half)[0])
        body = len(vertices) - 4 * n
        centres = np.array(
            [[i * size[0] * 0.32, j * (size[1] / 2 - half), z] for i in (1, -1) for j in (1, -1)]
        )
        data[model + "_size"] = np.array(size)
        data[model + "_centres"] = centres
        for name, part in (("shell", slice(0, body)), ("wheel", slice(body, body + n))):
            prefix = model + "_" + name + "_"
            data[prefix + "v"] = vertices[part] - (centres[0] if name == "wheel" else 0)
            data[prefix + "n"] = normals[part]
            data[prefix + "m"] = kinds[part]
    np.savez_compressed(out, **data)


def materials(bpy):
    def pbr(name, hex_color, rough, metal, clear=0, glow=0):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        color = tuple((c / 255) ** 2.2 for c in bytes.fromhex(hex_color)) + (1.0,)
        shader.inputs["Base Color"].default_value = color
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["Metallic"].default_value = metal
        shader.inputs["Coat Weight"].default_value = clear
        shader.inputs["Coat Roughness"].default_value = 0.16
        if glow:
            shader.inputs["Emission Color"].default_value = color
            shader.inputs["Emission Strength"].default_value = glow
        mat.use_backface_culling = False
        return mat

    return [
        pbr("Enamel", "4C87B7", 0.32, 0.32, 0.36),
        pbr("SmokedGlass", "23374E", 0.115, 0.45, 0.4),
        pbr("Trim", "232C3B", 0.36, 0.16),
        pbr("Tail", "A60E22", 0.2, 0.16, 0.5, 0.12),
        pbr("Strip", "FF3A27", 0.23, 0.2, 0.25, 1.1),
        pbr("Pillar", "0D1722", 0.22, 0.34),
        pbr("Alloy", "ADBCCD", 0.28, 0.72),
        pbr("Tire", "192029", 0.67, 0.02),
    ]


def shape(bpy, name, vertices, normals, indices, palette):
    # Weld exact corners while retaining all authored split normals.
    good = (
        np.linalg.norm(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=1)
        > 1.0e-10
    )
    faces = vertices[good]
    norms = normals[good]
    vertices, ids = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], ids.tolist())
    for mat in palette:
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", indices[good].astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(ids), dtype=bool))
    mesh.update()
    mesh.normals_split_custom_set(norms.reshape(-1, 3).tolist())
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def wheel_rig(bpy, module, centres):
    """Geometry Nodes instance rig in vehicle coordinates, baked for GLB."""
    mesh = bpy.data.meshes.new("Axles")
    mesh.from_pydata(centres.tolist(), [], [])
    rig = bpy.data.objects.new("Wheels", mesh)
    bpy.context.collection.objects.link(rig)
    tree = bpy.data.node_groups.new("Metric wheel instances", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    inp = tree.nodes.new("NodeGroupInput")
    out = tree.nodes.new("NodeGroupOutput")
    source = tree.nodes.new("GeometryNodeObjectInfo")
    source.inputs["Object"].default_value = module
    instances = tree.nodes.new("GeometryNodeInstanceOnPoints")
    realize = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(inp.outputs[0], instances.inputs["Points"])
    tree.links.new(source.outputs["Geometry"], instances.inputs["Instance"])
    tree.links.new(instances.outputs[0], realize.inputs[0])
    tree.links.new(realize.outputs[0], out.inputs[0])
    rig.modifiers.new("Metric instancing", "NODES").node_group = tree
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.modifier_apply(modifier=rig.modifiers[0].name)
    if len(rig.data.polygons) != 4 * len(module.data.polygons):
        raise ValueError("incomplete wheel set")
    bpy.data.objects.remove(module, do_unlink=True)
    return rig


def bake(path, out):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    palette = materials(bpy)
    with np.load(path, allow_pickle=False) as data:
        for model in sorted(k[:-5] for k in data if k.endswith("_size")):
            root = bpy.data.objects.new(model, None)
            root["box_m"] = data[model + "_size"].tolist()
            bpy.context.collection.objects.link(root)
            body, wheel = (
                shape(
                    bpy, model + "_" + part, *(data[f"{model}_{part}_{k}"] for k in ("v", "n", "m")), palette
                )
                for part in ("shell", "wheel")
            )
            body.parent = root
            wheel_rig(bpy, wheel, data[model + "_centres"]).parent = root
    result = bpy.ops.export_scene.gltf(
        filepath=str(out.resolve()),
        export_format="GLB",
        export_yup=False,
        export_extras=True,
        export_cameras=False,
        export_lights=False,
        export_animations=False,
        export_materials="EXPORT",
        export_texcoords=False,
        export_normals=True,
    )
    if result != {"FINISHED"}:
        raise RuntimeError("GLB export failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    numeric = sub.add_parser("samples")
    numeric.add_argument("npz", type=Path)
    glb = sub.add_parser("bake")
    glb.add_argument("npz", type=Path)
    glb.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.step == "samples":
        samples(args.npz)
    else:
        bake(args.npz, args.output)


if __name__ == "__main__":
    main()
