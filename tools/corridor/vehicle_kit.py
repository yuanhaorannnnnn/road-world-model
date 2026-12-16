"""Two visual rigs for the measured replay, matching the stock simulator.

Generate samples in the Roadworld CPU environment, then bake the local GLB
in the isolated Blender installation. The interchange frame remains Z up.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def samples(dest):
    from roadworld.composite import driving_vehicles, _surfaces, _wheel_support
    from roadworld.composite_mesh import wheel_geometry
    from roadworld.scenarios import FRONT_HALF_EXTENTS

    data = {}
    poses = driving_vehicles(np.eye(4), np.eye(4), FRONT_HALF_EXTENTS, include_ego=True)
    for role, instance in zip(("actor", "ego"), poses, strict=True):
        extent = instance.half_extents
        radius, z = _wheel_support(instance)
        width = instance.wheel_half_width or min(0.14, extent[1] * 0.18)
        half = instance.track_width / 2 if instance.track_width else extent[1] - width
        spacing = instance.wheelbase or extent[0] * 1.28
        centre = np.asarray(
            [
                [instance.axle_midpoint_x + i * spacing / 2, j * half, z]
                for i in (1.0, -1.0)
                for j in (1.0, -1.0)
            ]
        )
        verts, normals, slots = _surfaces(instance)
        wheel = len(wheel_geometry(radius, width)[0])
        first = len(verts) - 4 * wheel
        offset = instance.pose[:3, 3]
        data[role + "_radius"] = np.array(radius)
        data[role + "_box"] = 2 * np.array(extent)
        # _surfaces has already put every vertex in the simulator frame.
        # The ego shell has an offset from the PhysX origin. Do not apply
        # it twice or spin tires around an eccentric axis.
        hubs = centre + offset
        data[role + "_hubs"] = hubs
        for kind, select in (("shell", slice(0, first)), ("wheel", slice(first, first + wheel))):
            p = role + "_" + kind + "_"
            data[p + "xyz"] = verts[select] - hubs[0] if kind == "wheel" else verts[select]
            data[p + "normals"] = normals[select]
            data[p + "material"] = slots[select]
    np.savez_compressed(dest, **data)


def bake(src, dest):
    import bpy
    from tools.build_fleet import materials, shape

    bpy.ops.wm.read_factory_settings(use_empty=True)
    palette = materials(bpy)
    with np.load(src, allow_pickle=False) as data:
        for role in ("ego", "actor"):
            parent = bpy.data.objects.new(role, None)
            parent["box_m"] = data[role + "_box"].tolist()
            parent["radius_m"] = float(data[role + "_radius"])
            bpy.context.collection.objects.link(parent)

            def geom(kind):
                name = role + "_" + kind
                return shape(
                    bpy, name, *(data[name + "_" + p] for p in ("xyz", "normals", "material")), palette
                )

            body = geom("shell")
            body.parent = parent
            wheel = geom("wheel")
            for i, hub in enumerate(data[role + "_hubs"]):
                link = wheel if i == 0 else bpy.data.objects.new(role + "_wheel_" + str(i), wheel.data)
                if i:
                    bpy.context.collection.objects.link(link)
                link.parent = parent
                link["axle"] = i // 2
                link.location = hub
    from .alloy_blender import add

    add(bpy)
    result = bpy.ops.export_scene.gltf(
        filepath=str(dest.resolve()),
        export_format="GLB",
        export_yup=False,
        export_extras=True,
        export_cameras=False,
        export_lights=False,
        export_texcoords=False,
        export_normals=True,
    )
    if result != {"FINISHED"}:
        raise RuntimeError("Failed to export vehicle rigs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["samples", "bake"])
    parser.add_argument("samples", type=Path)
    parser.add_argument("glb", type=Path, nargs="?")
    args = parser.parse_args()
    if args.operation == "samples":
        samples(args.samples)
    elif args.glb:
        bake(args.samples, args.glb)
    else:
        parser.error("Specify the output GLB")
