"""Bake local bicycle archetypes with Blender. +X towards the front wheel, +Z up.

One row of evaluated meshes, each with colour slots for local paint variation.
Only the arrays are needed by the district builder. No Blender dependency in
the player or in a build that consumes the baked parts.
"""

from collections import defaultdict
import argparse
from pathlib import Path

import bpy
import numpy as np

if __package__:
    from .sweep_blender import evaluated, sweep
    from .cycle_shapes import bicycle, KINDS
else:
    from sweep_blender import evaluated, sweep
    from cycle_shapes import bicycle, KINDS


EXAMPLE = ("166779", "ad443a", "594c3f", "e1a547")
FINISH = {
    "Metal": (0.40, 0.62),
    "Bright": (0.24, 0.8),
    "Iron": (0.58, 0.37),
    "Rubber": (0.77, 0.0),
    "Trim": (0.58, 0.06),
    "Lamp": (0.29, 0.03),
}


def material(label, value):
    if value == "enamel":
        raise ValueError("Resolve the prototype paint first")
    key = label + " " + value
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    m = bpy.data.materials.new(key)
    rgb = np.frombuffer(bytes.fromhex(value), np.uint8) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m.use_nodes = True
    m.diffuse_color = (*linear, 1)
    m.roughness, m.metallic = FINISH[label]
    socket = m.node_tree.nodes["Principled BSDF"].inputs
    socket["Base Color"].default_value = m.diffuse_color
    socket["Roughness"].default_value = m.roughness
    socket["Metallic"].default_value = m.metallic
    return m


class Parts:
    def __init__(self):
        self.tubes = defaultdict(list)
        self.skins = defaultdict(list)

    def rod(self, finish, color, pts, r, n=8, *, closed=False):
        pts = np.asarray(pts)
        if len(pts) < (3 if closed else 2) or not np.isfinite(pts).all():
            raise ValueError("Invalid tube")
        block = np.column_stack([pts, np.broadcast_to(r, len(pts))]).astype(np.float32)
        self.tubes[(finish, color, n)].append((block, closed))

    def surface(self, finish, color, verts, faces, smooth=True):
        self.skins[(finish, color, smooth)].append((verts, faces))

    def objects(self, kind):
        number = 0
        for (finish, tint, sides), series in self.tubes.items():
            paths, close = zip(*series)
            name = f"{kind} · tubing {number:02}"
            obj = sweep(name, np.concatenate(paths), list(map(len, paths)), sides, closed=close)
            yield finish, tint, obj
            number += 1
        for (finish, tint, smooth), series in self.skins.items():
            name = f"{kind} · sheet {number:02}"
            mesh = bpy.data.meshes.new(name)
            v = []
            t = []
            for block, indices in series:
                t.extend(np.asarray(indices, dtype=np.int32) + len(v))
                v.extend(block)
            mesh.from_pydata(v, [], t)
            if smooth:
                mesh.shade_smooth()
            mesh.update()
            obj = bpy.data.objects.new(name, mesh)
            bpy.context.collection.objects.link(obj)
            yield finish, tint, obj
            number += 1


def build(path, blend=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tags = []
    shapes = []
    verts = []
    faces = []
    normals = []
    counts = []
    for i, kind in enumerate(KINDS):
        g = Parts()
        bicycle(g, kind)
        total = 0
        for j, (finish, tint, obj) in enumerate(g.objects(kind)):
            surface = material(finish, EXAMPLE[i] if tint == "enamel" else tint)
            obj.data.materials.append(surface)
            if obj.type == "CURVE":
                tree = obj.modifiers[0].node_group
                output = next(n for n in tree.nodes if n.type == "GROUP_OUTPUT")
                pipe = output.inputs[0].links[0].from_socket
                apply = tree.nodes.new("GeometryNodeSetMaterial")
                apply.inputs["Material"].default_value = surface
                apply.location = output.location.copy()
                output.location.x += 235
                tree.links.new(pipe, apply.inputs["Geometry"])
                tree.links.new(apply.outputs["Geometry"], output.inputs[0])
            xyz, tri, n = evaluated(obj)
            if not len(tri) or not np.isfinite(xyz).all() or not np.isfinite(n).all():
                raise ValueError(f"Broken part {obj.name}")
            # Placement is for the .blend contact sheet only.
            obj.location = (2.11 * (i % 2), 1.42 * (i // 2), 0.0)
            verts.append(xyz)
            faces.append(tri)
            normals.append(n)
            tags.append([kind, finish, tint])
            shapes.append([len(xyz), len(tri)])
            total += len(tri)
        counts.append(total)
        print(kind, total)
    if path.exists() or blend and blend.exists():
        raise FileExistsError("Choose a new output")
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            tags=np.asarray(tags),
            shapes=np.asarray(shapes, np.int32),
            vertices=np.concatenate(verts),
            normals=np.concatenate(normals),
            faces=np.concatenate(faces),
        )
    if blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(blend.resolve()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--blend", type=Path)
    a = p.parse_args()
    build(a.path, a.blend)
