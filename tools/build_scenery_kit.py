"""Build Roadworld's original roadside modules with bpy 4.3 and Geometry Nodes.

Run with a separate Python containing bpy and NumPy. No scene import, GPU or
network access. A saved Blend is optional. Only the small NPZ is used by Studio.
"""

import argparse
from math import cos, pi, sin, tau
from pathlib import Path

import numpy as np


class Sculpt:
    """Small solids in a right-handed +Z-up local frame."""

    def __init__(self):
        self.points, self.faces, self.materials = [], [], []

    def face(self, vertices, material):
        ids = list(range(len(self.points), len(self.points) + len(vertices)))
        self.points.extend(vertices)
        self.faces.append(ids)
        self.materials.append(material)

    def beam(self, a, b, radius, material, end=None, sides=8):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = b - a
        n /= np.linalg.norm(n)
        u = np.cross(n, (0, 1, 0) if abs(n[2]) > 0.95 else (0, 0, 1))
        u /= np.linalg.norm(u)
        t = np.arange(sides) * tau / sides
        ring = np.outer(np.cos(t), u) + np.outer(np.sin(t), np.cross(n, u))
        start = a + radius * ring
        stop = b + (end if end is not None else radius) * ring
        for i in range(sides):
            self.face((start[i - 1], start[i], stop[i], stop[i - 1]), material)
        self.face(start[::-1], material)
        self.face(stop, material)

    def panel(self, center, size, material):
        p = np.asarray(center) + np.asarray(size) * np.array(
            [[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
        )
        for ids in ([0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [1, 3, 7, 5], [3, 2, 6, 7], [2, 0, 4, 6]):
            self.face(p[ids], material)

    def object(self, name, materials):
        import bpy

        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.points, [], self.faces)
        labels = list(dict.fromkeys(self.materials))
        for label in labels:
            mesh.materials.append(materials[label])
        for face, label in zip(mesh.polygons, self.materials, strict=True):
            face.material_index = labels.index(label)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj


def palette():
    import bpy

    def pbr(label, color, rough, metal=0.0, relief=0.0):
        mat = bpy.data.materials.new(label)
        mat.use_nodes = True
        rgb = tuple(c / 255 for c in bytes.fromhex(color))
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = tuple(c**2.2 for c in rgb) + (1.0,)
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["Metallic"].default_value = metal
        mat.diffuse_color = shader.inputs["Base Color"].default_value
        if relief:
            tree = mat.node_tree
            grain = tree.nodes.new("ShaderNodeTexNoise")
            grain.location = (-570, -90)
            grain.inputs["Scale"].default_value = 38
            grain.inputs["Detail"].default_value = 5
            bump = tree.nodes.new("ShaderNodeBump")
            bump.location = (-270, -45)
            bump.inputs["Strength"].default_value = relief
            bump.inputs["Distance"].default_value = 0.025
            tree.links.new(grain.outputs["Fac"], bump.inputs["Height"])
            tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
        return mat

    return {
        "bark": pbr("Bark", "574939", 0.82, relief=0.78),
        "shade": pbr("Old needles", "1b3d38", 0.78, relief=0.6),
        "fir": pbr("Spruce", "315946", 0.71, relief=0.45),
        "tip": pbr("New growth", "55744d", 0.66, relief=0.3),
        "rock": pbr("Granite", "777875", 0.85, relief=0.8),
        "steel": pbr("Brushed steel", "91a8b2", 0.34, 0.65),
        "graphite": pbr("Powder coat", "2c4451", 0.4, 0.48),
        "white": pbr("Salt white", "e1e6e5", 0.41, 0.1, 0.22),
        "panel": pbr("Aluminium", "a5b2bb", 0.34, 0.4),
        "signal": pbr("Vermilion", "e45c3e", 0.52),
        "glass": pbr("Lantern", "b9e6f2", 0.13, 0.25),
        "canvas": pbr("Woven sail", "f6f4df", 0.62, relief=0.2),
    }


def branches(name, materials, seed, tiers, density):
    """Realize tapered whorls with separate per-instance scale and rotation."""
    import bpy

    rng = np.random.default_rng(seed)
    branch = Sculpt()
    for i in range(density):
        x = i / density
        y = (1 - x) ** 0.7 * 0.33
        z = -0.25 * x + 0.2 * x**3
        tip = x + 1.55 / density
        for side in (-1, 1):
            stem = (x, 0, z)
            spur = (tip, 0, z - 0.03)
            mid = (x + 0.42 / density, side * y * 0.46, z + 0.05)
            edge = (tip + 0.05, side * y, z - 0.13 + 0.15 * rng.random())
            branch.face((stem, mid, edge), "fir")
            branch.face((stem, edge, spur), "shade")
            if density > 2:
                branch.face((stem, mid, (x + 0.22, side * y * 0.42, z + 0.17)), "tip")
                branch.face((mid, edge, (tip + 0.04, side * y * 0.56, z + 0.14)), "fir")
    module = branch.object(name + " sprig", materials)
    points, rotation, scale = [], [], []
    for i in range(tiers):
        u = i / tiers
        for j in range(5 if density > 2 else 4):
            a = i * 2.4 + j * tau / (5 if density > 2 else 4) + rng.normal(0, 0.09)
            r = 0.18 * (1.13 - u) * rng.uniform(0.73, 1.13)
            points.append((0, 0, 0.12 + 0.87 * u + rng.normal(0, 0.013)))
            scale.append((r, r * 1.2, r))
            rotation.append((rng.normal(0, 0.15), 0.16 - u**2 * 0.8 + rng.normal(0, 0.09), a))
    mesh = bpy.data.meshes.new(name + " growth")
    mesh.from_pydata(points, [], [])
    for field, data in (("direction", rotation), ("length", scale)):
        attr = mesh.attributes.new(field, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", np.array(data, np.float32).ravel())
    crown = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(crown)
    tree = bpy.data.node_groups.new(name + " / whorls", "GeometryNodeTree")
    for kind in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=kind, socket_type="NodeSocketGeometry")
    source = tree.nodes.new("GeometryNodeObjectInfo")
    source.location = (-450, 80)
    source.inputs["Object"].default_value = module
    instance = tree.nodes.new("GeometryNodeInstanceOnPoints")
    tree.links.new(source.outputs["Geometry"], instance.inputs["Instance"])
    inp = tree.nodes.new("NodeGroupInput")
    inp.location = (-450, 270)
    tree.links.new(inp.outputs[0], instance.inputs["Points"])
    for j, (field, target) in enumerate((("direction", "Rotation"), ("length", "Scale"))):
        node = tree.nodes.new("GeometryNodeInputNamedAttribute")
        node.location = (-450, -180 - 160 * j)
        node.data_type = "FLOAT_VECTOR"
        node.inputs["Name"].default_value = field
        tree.links.new(node.outputs["Attribute"], instance.inputs[target])
    realized = tree.nodes.new("GeometryNodeRealizeInstances")
    realized.location = (280, 0)
    tree.links.new(instance.outputs[0], realized.inputs[0])
    out = tree.nodes.new("NodeGroupOutput")
    out.location = (500, 0)
    tree.links.new(realized.outputs[0], out.inputs[0])
    crown.modifiers.new("Whorls", "NODES").node_group = tree
    module.hide_render = True
    module.hide_set(True)
    stem = Sculpt()
    stem.beam((0, 0, -0.04), (0, 0, 1.02), 0.012, "bark", 0.0017, sides=6)
    return [crown, stem.object(name + " trunk", materials)]


def light(materials):
    """A tapered galvanized light, measured from the top of the barrier."""
    s = Sculpt()
    s.beam((0, 0, -0.16), (0, 0, 0.28), 0.165, "graphite", 0.115)
    for i in range(7):

        def point(t):
            return (0.91 * t, 0.6 * t * t, 5.34 * t)

        s.beam(point(i / 7), point((i + 1) / 7), 0.095 - i * 0.007, "steel", 0.089 - i * 0.007)
    s.beam((0.91, 0.6, 5.34), (0.91, 2.27, 5.03), 0.061, "graphite", 0.04)
    s.beam((0.76, 0.45, 4.44), (0.91, 1.58, 5.16), 0.026, "steel")
    s.panel((0.91, 1.97, 5.02), (0.27, 0.82, 0.13), "graphite")
    s.panel((0.91, 1.97, 4.944), (0.23, 0.75, 0.029), "glass")
    for i in (-1, 1):
        s.panel((i * 0.107, 0, 0.2), (0.021, 0.16, 0.09), "signal")
    return [s.object("Cantilever light", materials)]


def sloop(materials):
    s = Sculpt()
    stations = [
        (-3.0, 0.69, 0.41),
        (-2.25, 0.91, 0.5),
        (0.0, 1.09, 0.55),
        (2.12, 0.72, 0.63),
        (3.56, 0.033, 0.73),
    ]
    for (x, a, z), (y, b, w) in zip(stations, stations[1:]):
        for side in (-1, 1):
            s.face(
                [
                    (x, side * a, z),
                    (x, side * 0.27 * a, -0.36),
                    (y, side * 0.27 * b, -0.36),
                    (y, side * b, w),
                ],
                "white",
            )
            s.face([(x, side * a, z), (x, 0, z), (y, 0, w), (y, side * b, w)], "panel")
            s.beam((x, side * a, z), (y, side * b, w), 0.03, "graphite", sides=4)
    s.panel((-0.32, 0, 0.68), (2.39, 1.35, 0.36), "white")
    s.panel((-0.32, 0, 0.79), (2.26, 1.4, 0.119), "graphite")
    s.beam((0.43, 0, 0.61), (0.43, 0, 9.03), 0.066, "graphite", 0.036)
    s.beam((-2.37, 0, 1.54), (0.43, 0, 1.54), 0.04, "graphite", sides=4)
    for side in (-1, 1):
        width = 2.59 if side == 1 else 3.26
        bottom = 0.87 if side == 1 else 1.6
        for j in range(6):

            def position(k, end):
                t = k / 6
                return (
                    0.43 + side * (0.07 + end * width * (1 - t)),
                    -0.35 * (1 - t) * sin(end * pi),
                    bottom + t * (8.85 - bottom),
                )

            for k in range(3):
                a, b = k / 3, (k + 1) / 3
                s.face(
                    (position(j, a), position(j, b), position(j + 1, b), position(j + 1, a)),
                    "signal" if j == 3 and side == 1 else "canvas",
                )
    return [s.object("Tide sloop", materials)]


def beacon(materials):
    s = Sculpt()
    for z, h, r, a, label in [
        (0, 1.15, 2.32, 2.26, "graphite"),
        (1.15, 7.2, 2.09, 1.72, "white"),
        (7.2, 10.45, 1.72, 1.53, "signal"),
        (10.45, 13.8, 1.53, 1.36, "white"),
        (13.8, 14.44, 1.62, 2.12, "graphite"),
        (14.44, 14.68, 2.12, 2.12, "white"),
        (14.68, 16.71, 1.09, 1.09, "glass"),
        (16.71, 17.98, 1.43, 0.16, "signal"),
        (17.98, 19.31, 0.076, 0.04, "graphite"),
    ]:
        s.beam((0, 0, z), (0, 0, h), r, label, a, sides=14)
    for k in range(14):
        a, b = k * tau / 14, (k + 1) * tau / 14

        def at(t, h, r=2.0):
            return (r * cos(t), r * sin(t), h)

        s.beam(at(a, 14.6), at(a, 15.41), 0.032, "graphite", sides=4)
        s.beam(at(a, 15.41), at(b, 15.41), 0.035, "graphite", sides=4)
        s.beam(at(a, 14.6, 1.11), at(a, 16.72, 1.11), 0.042, "steel", sides=4)
    s.panel((2.1, 0, 2.17), (0.06, 1.07, 2.2), "graphite")
    return [s.object("Headland beacon", materials)]


def stone(materials):
    import bpy
    import bmesh

    mesh = bpy.data.meshes.new("Granite")
    b = bmesh.new()
    bmesh.ops.create_icosphere(b, subdivisions=2, radius=1)
    rng = np.random.default_rng(571)
    for v in b.verts:
        x, y, z = np.asarray(v.co) * rng.uniform(0.75, 1.3)
        v.co = (x + 0.23 * y, 0.75 * y, 0.7 * max(-0.6, min(z, 0.81 + 0.24 * y)))
    b.to_mesh(mesh)
    b.free()
    mesh.materials.append(materials["rock"])
    obj = bpy.data.objects.new("Shale", mesh)
    bpy.context.collection.objects.link(obj)
    return [obj]


def collect(objects):
    """Evaluated triangle positions, sRGB base colour and BRDF parameters."""
    import bpy

    graph = bpy.context.evaluated_depsgraph_get()
    v, f, colors = [], [], []
    offset = 0
    for obj in objects:
        final = obj.evaluated_get(graph)
        mesh = final.to_mesh()
        try:
            mesh.calc_loop_triangles()
            mats = []
            for mat in mesh.materials:
                shader = mat.node_tree.nodes.get("Principled BSDF")
                base = np.array(shader.inputs["Base Color"].default_value[:3]) ** (1 / 2.2)
                mats.append(
                    [*base, shader.inputs["Roughness"].default_value, shader.inputs["Metallic"].default_value]
                )
            xyz = np.array([p.co[:] for p in mesh.vertices], np.float32)
            triangles = np.array([tuple(t.vertices) for t in mesh.loop_triangles], np.int32)
            ids = np.array([t.material_index for t in mesh.loop_triangles])
            if not len(ids):
                raise RuntimeError("empty evaluated object")
            colors.append(np.array(mats)[ids])
            v.append(xyz)
            f.append(triangles + offset)
            offset += len(xyz)
        finally:
            final.to_mesh_clear()
    xyz, index, rgb = np.concatenate(v), np.concatenate(f), np.concatenate(colors)
    unique, order = np.unique(xyz, axis=0, return_inverse=True)
    index = order[index]
    p, q, r = unique[index].transpose(1, 0, 2)
    ok = np.linalg.norm(np.cross(q - p, r - p), axis=1) > 1e-9
    return unique, index[ok].astype(np.int32), np.rint(rgb[ok] * 255).astype(np.uint8)


def main():
    import bpy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--blend", type=Path)
    args = parser.parse_args()
    if args.out.exists() or (args.blend and args.blend.exists()):
        parser.error("select unused output paths")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    materials = palette()
    parts = dict(
        spruce=branches("Norway spruce", materials, 9, 13, 4),
        pine=branches("Fir grove", materials, 44, 9, 2),
        light=light(materials),
        sail=sloop(materials),
        beacon=beacon(materials),
        rock=stone(materials),
    )
    archive = {}
    for label, objs in parts.items():
        vertices, faces, material = collect(objs)
        print(label, len(vertices), len(faces), np.unique(material, axis=0).shape[0])
        archive[label + "_v"] = vertices
        archive[label + "_f"] = faces
        archive[label + "_mat"] = material
    if len(archive["spruce_f"]) < 1800 or len(archive["pine_f"]) < 240:
        raise ValueError("branch instances were not realized")
    np.savez_compressed(args.out, **archive)
    if args.blend:
        for i, (label, objs) in enumerate(parts.items()):
            for obj in objs:
                obj.location.x = i * 9
                if label in ("pine", "spruce"):
                    obj.scale = (9, 9, 9)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))


if __name__ == "__main__":
    main()
