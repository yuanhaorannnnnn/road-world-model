"""Build the Roadworld street prop library in Blender 4.3's Python."""

import argparse
import json
from math import cos, pi, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

if __package__:
    from .bake_city_asset import export
else:
    from bake_city_asset import export


# Linear Principled factors. Keep palette changes as separate face assignments:
# the district template slot carries neither shader graphs nor alpha maps.
PALETTE = {
    "zinc": (0.39, 0.45, 0.49, 0.39, 0.78),
    "steel": (0.23, 0.28, 0.31, 0.33, 0.88),
    "enamel": (0.027, 0.055, 0.062, 0.36, 0.35),
    "bronze": (0.31, 0.19, 0.070, 0.38, 0.76),
    "rubber": (0.014, 0.018, 0.021, 0.78, 0.02),
    "ivory": (0.89, 0.87, 0.71, 0.29, 0.01),
    "reflector": (0.81, 0.88, 0.90, 0.28, 0.15),
    "ochre": (0.88, 0.40, 0.024, 0.44, 0.23),
    "red": (0.80, 0.018, 0.009, 0.23, 0.05),
    "amber": (0.33, 0.105, 0.005, 0.22, 0.03),
    "green": (0.005, 0.12, 0.062, 0.25, 0.02),
    "teal": (0.022, 0.25, 0.29, 0.4, 0.32),
    "oak": (0.39, 0.179, 0.064, 0.64, 0),
    "grain": (0.295, 0.120, 0.046, 0.7, 0),
    "bark": (0.115, 0.069, 0.041, 0.92, 0),
    "root": (0.19, 0.123, 0.072, 0.9, 0),
    "frond": (0.092, 0.205, 0.033, 0.72, 0),
    "deep": (0.024, 0.092, 0.031, 0.91, 0),
    "leaf": (0.057, 0.170, 0.038, 0.84, 0),
    "tips": (0.127, 0.267, 0.049, 0.79, 0),
}


def materials():
    import bpy

    result = {}
    for name, (r, g, b, rough, metal) in PALETTE.items():
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (r, g, b, 1)
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["Metallic"].default_value = metal
        result[name] = mat
    return result


class Builder:
    """Batch faces before creating Blender objects; all dimensions here are metres."""

    def __init__(self, lod):
        self.lod = lod
        self.sides = (16, 8, 5)[lod]
        self.vertices = []
        self.faces = []
        self.styles = []

    def face(self, indices, color, smooth=False):
        self.faces.append(indices)
        self.styles.append((color, smooth))

    def object(self, name, collection, palette):
        import bpy

        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.vertices, [], self.faces)
        slots = {c: i for i, c in enumerate(dict.fromkeys(c for c, _ in self.styles))}
        for c in slots:
            mesh.materials.append(palette[c])
        for f, (color, smooth) in zip(mesh.polygons, self.styles):
            f.material_index = slots[color]
            f.use_smooth = smooth
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        return obj

    def box(self, center, size, color, tilt=0):
        start = len(self.vertices)
        for sz in (-1, 1):
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                x, y, z = np.array(size) * [sx, sy, sz] * 0.5
                self.vertices.append(
                    np.add(center, (x, y * cos(tilt) - z * sin(tilt), z * cos(tilt) + y * sin(tilt)))
                )
        for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.face([start + i for i in f], color)

    def tube(self, path, radii, color, sides=None, *, arc=tau, footing=False):
        """Sweep a tapered profile with a transported frame. Open arcs form visors."""
        n = sides or self.sides
        path = np.asarray(path, float)
        radii = np.broadcast_to(radii, len(path))
        closed = arc == tau
        angles = np.arange(n + (not closed)) * arc / n
        tangents = np.diff(path, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        axis = np.array([1.0, 0, 0]) if abs(tangents[0, 0]) < 0.9 else np.array([0.0, 1, 0])
        prev = None
        for i, (point, r) in enumerate(zip(path, radii)):
            t = tangents[i - 1] + tangents[i] if 0 < i < len(path) - 1 else tangents[0 if i == 0 else -1]
            # Leaning trunks and roots still have horizontal footings.
            if i == 0 and footing:
                t = np.array([0.0, 0.0, 1.0])
            t /= np.linalg.norm(t)
            axis = axis - t * (t @ axis)
            axis /= np.linalg.norm(axis)
            cross = np.cross(t, axis)
            ring = list(range(len(self.vertices), len(self.vertices) + len(angles)))
            self.vertices.extend(
                point + r * (np.outer(np.cos(angles), axis) + np.outer(np.sin(angles), cross))
            )
            if prev is not None:
                for a in range(n):
                    b = (a + 1) % len(ring)
                    self.face([prev[a], prev[b], ring[b], ring[a]], color, n > 5)
            elif closed:
                self.face(ring[::-1], color)
            prev = ring
        if closed:
            self.face(ring, color)

    def post(self, z0, z1, radius, color, x=0, y=0, **kwargs):
        self.tube([(x, y, z0), (x, y, z1)], radius, color, **kwargs)

    def dome(self, center, radius, color):
        x, y, z = center
        angles = np.linspace(-1.43, 1.43, (9, 5, 4)[self.lod])
        self.tube([(x, y, z + radius * sin(a)) for a in angles], radius * np.cos(angles), color)


def repeat(prototype, collection, palette, transforms):
    """Geometry Nodes whorl: instance a complete fork or frond on each oriented bud."""
    import bpy

    source = prototype.object("Shoot", bpy.context.scene.collection, palette)
    source.hide_render = True
    source.hide_set(True)
    buds = Builder(prototype.lod)
    buds.vertices = [p for p, _, _ in transforms]
    obj = buds.object("Whorl", collection, palette)
    group = bpy.data.node_groups.new("Radial branching", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        group.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    node = group.nodes.new
    link = group.links.new
    inst = node("GeometryNodeInstanceOnPoints")
    link(node("NodeGroupInput").outputs["Geometry"], inst.inputs["Points"])
    info = node("GeometryNodeObjectInfo")
    info.inputs["Object"].default_value = source
    link(info.outputs["Geometry"], inst.inputs["Instance"])
    for name, values in (
        ("Rotation", [(0, 0, a) for _, a, _ in transforms]),
        ("Scale", [s for _, _, s in transforms]),
    ):
        attr = obj.data.attributes.new(name, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", np.asarray(values, "f4").ravel())
        field = node("GeometryNodeInputNamedAttribute")
        field.data_type = "FLOAT_VECTOR"
        field.inputs["Name"].default_value = name
        link(field.outputs["Attribute"], inst.inputs[name])
    realize = node("GeometryNodeRealizeInstances")
    link(inst.outputs["Instances"], realize.inputs["Geometry"])
    link(realize.outputs["Geometry"], node("NodeGroupOutput").inputs["Geometry"])
    obj.modifiers.new("Branching", "NODES").node_group = group


def cluster(m, center, size, color, seed):
    """Irregular, opaque leaf masses, layered from shade to sun."""
    import bmesh

    bm = bmesh.new()
    try:
        bmesh.ops.create_icosphere(bm, subdivisions=2 if m.lod == 0 else 1, radius=1)
        bm.normal_update()
        bm.verts.index_update()
        start = len(m.vertices)
        rng = np.random.default_rng(seed)
        for v in bm.verts:
            unit = np.asarray(v.co)
            unit[2] = np.clip(unit[2], -0.91, 0.91)
            m.vertices.append(center + unit * size * rng.uniform(0.88, 1.12))
        for f in bm.faces:
            tint = "tips" if color == "leaf" and f.normal.z > 0.52 and rng.random() < 0.45 else color
            m.face([start + v.index for v in f.verts], tint)
        if m.lod == 0 and color == "leaf":
            # Folded sprays interrupt the low-poly shell along the silhouette.
            for v in bm.verts:
                if v.co.z < -0.66 or rng.random() < 0.46:
                    continue
                anchor = m.vertices[start + v.index]
                angle = rng.uniform(0, tau)
                for a in (angle, angle + 1.8):
                    u = np.array([cos(a), sin(a), rng.uniform(-0.6, 0.6)]) * 0.18
                    w = np.array([-sin(a), cos(a), 0.25]) * 0.077
                    k = len(m.vertices)
                    m.vertices.extend(
                        [anchor, anchor + u - w, anchor + 2 * u, anchor + u + w, anchor + u + [0, 0, 0.055]]
                    )
                    shade = "tips" if v.co.z > 0.3 else "frond"
                    m.face([k, k + 1, k + 2, k + 4], shade)
                    m.face([k, k + 4, k + 2, k + 3], "leaf")
    finally:
        bm.free()


def hardwood(m, collection, palette, banyan):
    lod = m.lod
    height = 3.5 if banyan else 4.35
    m.tube(
        [(0, 0, 0), (0.02, 0, 0.55), (-0.11, 0.07, 2.2), (0, 0, height + 0.35)],
        [0.5 if banyan else 0.33, 0.29 if banyan else 0.22, 0.20, 0.125],
        "bark",
        footing=True,
    )
    if lod < 2:
        for i in range(8 if banyan else 5):
            a = i * 2.4
            m.tube(
                [
                    (0.38 * cos(a), 0.38 * sin(a), 0.13),
                    (0.19 * cos(a), 0.19 * sin(a), 0.85),
                    (-0.09, 0.07, 2.4),
                ],
                [0.13, 0.09, 0.042],
                "root",
                6,
            )
    fork = Builder(lod)
    reach = 2.46 if banyan else 1.65
    rise = 1.05 if banyan else 1.78
    fork.tube(
        [(0, 0, 0), (0.47, -0.05, 0.48), (reach * 0.8, 0.14, rise * 0.68), (reach, 0, rise)],
        [0.13, 0.105, 0.067, 0.026],
        "bark",
        (9, 6, 4)[lod],
    )
    if lod < 2:
        fork.tube(
            [(0.47, -0.05, 0.48), (reach * 0.56, -0.48, rise + 0.07), (reach * 0.62, -0.66, rise + 0.59)],
            [0.079, 0.052, 0.02],
            "root",
            6,
        )
        if banyan:
            # Aerial roots, with staggered ends below the spreading limbs.
            for j in range(4 if lod == 0 else 1):
                x = 1.5 + j * 0.12
                fork.tube(
                    [(x, 0.11, 0.72), (x - 0.05, 0.1, -0.1), (x + 0.025, 0.10, -1.4 + 0.24 * j)],
                    [0.031, 0.019, 0.009],
                    "root",
                    5,
                )
    depth = 0.96 if banyan else 1.3
    cluster(fork, (reach, 0, rise + 0.49), (1.53, 1.37, depth), "leaf", 10)
    if lod < 2:
        cluster(fork, (reach * 0.63, -0.68, rise + 1.05), (1.26, 1.01, depth), "leaf", 13)
        cluster(fork, (reach, -0.48, rise + 0.1), (0.99, 0.89, depth * 0.69), "deep", 15)
    if lod == 0:
        for j in range(6):
            a = j * 2.4
            cluster(
                fork,
                (reach + 1.12 * cos(a), sin(a), rise + 0.35 + 0.53 * cos(3 * a)),
                (0.61, 0.64, 0.53),
                "leaf" if j % 3 else "frond",
                20 + j,
            )
    repeat(
        fork,
        collection,
        palette,
        [
            ((0, 0, height - 0.66 + 0.145 * i), i * 2.4, (1 + 0.13 * sin(5 * i), 1, 1 + 0.15 * cos(i)))
            for i in range(7)
        ],
    )
    crown_size = (2.62, 2.45, depth * 1.75) if lod == 2 else (2.25, 2.1, depth * 1.4)
    cluster(m, (0, 0, height + rise + 1.03), crown_size, "leaf", 12)
    if lod < 2:
        for j in range(4):
            a = j * 2.4
            cluster(
                m,
                (1.32 * cos(a), 1.3 * sin(a), height + rise + 1.68),
                (1.13, 1.21, depth * 0.79),
                "leaf",
                30 + j,
            )
    if banyan:
        for a in (0, 2.4, 4.8):
            x, y = cos(a), sin(a)
            m.tube(
                [
                    (1.08 * x, 1.08 * y, 0),
                    (0.94 * x, 0.98 * y, 1),
                    (1.13 * x, 1.13 * y, 3.55 + 0.145 * a / 2.4),
                ],
                [0.12, 0.063, 0.098],
                "root",
                4 if lod == 2 else 8,
                footing=True,
            )


def palm(m, collection, palette):
    lod = m.lod
    m.tube(
        [(0, 0, 0), (-0.07, 0, 0.54), (0.12, 0, 4.4), (0, 0, 7.54)],
        [0.39, 0.28, 0.22, 0.29],
        "root",
        footing=True,
    )
    if lod < 2:
        for z in np.arange(0.67, 7.35, 0.22 if lod == 0 else 0.61):
            x = np.interp(z, [0.54, 4.4, 7.54], [-0.07, 0.12, 0])
            r = np.interp(z, [0.54, 4.4, 7.54], [0.28, 0.22, 0.29])
            m.post(z, z + 0.065, [r + 0.017, r + 0.005], "bark", x, sides=9)
    m.dome((0, 0, 7.44), 0.48, "bark")
    # Lower arching skirt, mid crown and upright new growth. Fold each blade
    # along the rachis; split the margins into individual pinnae up close.
    for layer, (lift, fall, length, color) in enumerate(
        ((1.75, 3.05, 2.42, "deep"), (3.3, 3.01, 3.12, "frond"), (4.1, 2.13, 1.95, "leaf"))
    ):
        blade = Builder(lod)

        def point(t):
            return np.array([length * t, 0, lift * t - fall * t * t])

        segments = (17, 7, 4)[lod]
        if lod == 0:
            blade.tube([point(t) for t in np.linspace(0, 1, 9)], np.linspace(0.052, 0.009, 9), "root", 5)
        for j in range(segments):
            a, b = j / segments, (j + 1) / segments
            for side in (-1, 1):

                def edge(t):
                    w = 0.025 + 0.44 * sin(pi * t) ** 0.74
                    return point(t) + np.array([0.77 * w, side * w, -0.49 * w])

                start = len(blade.vertices)
                blade.vertices.extend([point(a), point(b), edge(b), edge(a + 0.012 if lod == 0 else a)])
                order = [start + i for i in (0, 1, 2, 3)]
                blade.face(order if side > 0 else order[::-1], "tips" if lod == 0 and j % 6 == 2 else color)
        count = (10, 9, 7)[layer]
        repeat(
            blade,
            collection,
            palette,
            [
                (
                    (0, 0, 7.53 + layer * 0.14),
                    i * tau / count + 0.36 * layer,
                    (1 + 0.11 * cos(i * 4), 1, 1 + 0.15 * sin(i * 3.6)),
                )
                for i in range(count)
            ],
        )


def pole(m, height, finish, ornate=False):
    lod = m.lod
    m.post(0, height, [0.145, 0.074], finish)
    m.post(0, 0.13, 0.265, finish)
    m.post(0.12, 0.91, [0.203, 0.172], finish)
    if lod < 2:
        for z, r in ((0.14, 0.216), (0.85, 0.20), (0.93, 0.184), (height - 0.25, 0.115)):
            m.post(z, z + 0.06, r, "bronze" if ornate else "steel")
        m.box((0, -0.179, 0.47), (0.129, 0.031, 0.37), "rubber")
        m.box((0, -0.198, 0.47), (0.108, 0.018, 0.33), finish)
        if ornate:
            m.post(0.97, 1.19, [0.183, 0.125], finish)
            m.post(height - 0.17, height + 0.02, [0.106, 0.17], finish)
    if lod == 0:
        for i in range(6):
            a = tau * i / 6
            m.post(0.13, 0.169, 0.019, "steel", 0.231 * cos(a), 0.231 * sin(a), sides=6)
        if ornate:
            for i in range(12):
                a = tau * i / 12
                m.tube(
                    [(0.137 * cos(a), 0.137 * sin(a), 1.09), (0.082 * cos(a), 0.082 * sin(a), height - 0.2)],
                    [0.019, 0.012],
                    finish,
                    6,
                )


def streetlight(m, city):
    lod = m.lod
    if city == "sf":
        pole(m, 5.72, "enamel", True)
        m.dome((0, 0, 5.84), 0.137, "bronze")
        for s in (-1, 1):
            m.tube(
                [(0, 0, 5.12), (0.54 * s, 0, 5.12), (0.84 * s, 0, 5.35), (0.84 * s, 0, 5.66)], 0.062, "enamel"
            )
            if lod < 2:
                a = np.linspace(-0.5 * pi, 0.86 * pi, (12, 7)[lod])
                m.tube(
                    [(0, 0, 4.46), (0.31 * s, 0, 4.69)]
                    + [(s * (0.59 + 0.19 * cos(t)), 0, 4.92 + 0.19 * sin(t)) for t in a],
                    0.035,
                    "enamel",
                    6,
                )
                m.post(5.43, 5.56, [0.083, 0.19], "bronze", 0.84 * s)
                m.post(5.54, 5.61, 0.164, "enamel", 0.84 * s)
            m.dome((0.84 * s, 0, 5.89), 0.345, "ivory")
        return

    ny = city == "nyc"
    finish = "enamel" if ny else "zinc"
    pole(m, 6.62 if ny else 8.6, finish, ny)
    if ny:
        # Bishop's crook and pendant luminaire.
        angles = np.linspace(pi, 0, (19, 10, 6)[lod])
        m.tube([(0.85 + 0.85 * cos(a), 0, 6.58 + 0.85 * sin(a)) for a in angles], 0.072, finish)
        if lod < 2:
            m.tube([(0, 0, 5.65), (0.47, 0, 6.28), (0.71, 0, 6.87), (0.87, 0, 7.43)], 0.043, finish)
            angles = np.linspace(-0.36 * pi, 1.38 * pi, (18, 9)[lod])
            m.tube([(0.39 + 0.26 * cos(a), 0, 6.79 + 0.26 * sin(a)) for a in angles], 0.035, finish, 6)
        m.post(6.45, 6.64, 0.104, "bronze", 1.7)
        m.post(6.27, 6.49, [0.355, 0.085], finish, 1.7)
        m.dome((1.7, 0, 6.22), 0.234, "ivory")
        if lod == 0:
            m.post(6.24, 6.29, 0.365, "bronze", 1.7)
            m.post(5.96, 6.04, [0.038, 0.15], finish, 1.7)
    else:
        m.tube([(0, 0, 8.55), (0.28, 0, 8.88), (2.48, 0, 9.34)], [0.079, 0.06, 0.043], finish)
        m.box((2.78, 0, 9.34), (0.88, 0.38, 0.119), "steel")
        m.box((2.87, 0, 9.267), (0.61, 0.32, 0.049), "reflector")
        if lod < 2:
            m.tube([(0, 0, 8.09), (0.92, 0, 9.01)], 0.033, finish)
            m.box((2.77, 0, 9.42), (0.59, 0.29, 0.06), finish)
        if lod == 0:
            for i in range(8):
                m.box((2.55 + i * 0.055, 0, 9.46), (0.018, 0.28, 0.027), "steel")
            m.post(1.34, 1.48, 0.145, "reflector")


def signal(m):
    pole(m, 7.29, "zinc")
    m.tube([(0, 0, 6.59), (1.02, 0, 6.82), (6.9, 0, 6.96)], [0.126, 0.107, 0.058], "zinc")
    if m.lod < 2:
        m.tube([(0, 0, 7.19), (3.43, 0, 6.88)], 0.029, "steel")
    m.post(6.49, 6.96, 0.041, "steel", 5.82)
    m.box((5.82, 0, 5.99), (0.52, 0.28, 1.29), "ochre")
    m.box((5.82, -0.15, 5.99), (0.45, 0.049, 1.22), "rubber")
    for z, color in ((6.38, "red"), (5.99, "amber"), (5.60, "green")):
        m.tube([(5.82, -0.17, z), (5.82, -0.21, z)], 0.144, color)
        if m.lod < 2:
            m.tube([(5.82, -0.17, z), (5.82, -0.48, z)], 0.172, "rubber", arc=pi)
            if m.lod == 0:
                m.tube([(5.82, -0.17, z), (5.82, -0.19, z)], 0.166, "steel")
    m.box((0.39, 0, 2.51), (0.54, 0.29, 0.57), "ochre")
    m.box((0.39, -0.15, 2.51), (0.46, 0.044, 0.48), "rubber")
    if m.lod < 2:
        m.box((0.39, -0.24, 2.79), (0.54, 0.26, 0.037), "ochre")
        m.box((0.39, -0.185, 2.47), (0.18, 0.023, 0.17), "red")
        for i in range(4):
            m.box((0.32 + 0.047 * i, -0.185, 2.595), (0.031, 0.023, 0.10 + 0.035 * sin(i)), "red")
        m.box((0.274, -0.185, 2.49), (0.056, 0.023, 0.092), "red")


def tram(m, sf):
    finish = "enamel" if sf else "zinc"
    pole(m, 7.92, finish, sf)
    reach = 4.24 if sf else 3.64
    m.tube([(0, 0, 6.22), (reach, 0, 6.22)], 0.062, finish)
    m.tube([(0, 0, 7.68), (reach - 0.18, 0, 6.22)], 0.031, "steel")
    if sf:
        m.tube([(0, 0, 5.02), (0.55, 0, 5.83), (1.49, 0, 6.22)], 0.046, finish)
        m.dome((0, 0, 8), 0.134, "bronze")
    else:
        m.tube([(0, 0, 5.46), (1.38, 0, 6.22)], 0.041, finish)
        m.post(1.16, 1.37, 0.149, "ochre")
    for x in (reach - 0.78, reach - 0.22):
        m.post(5.64, 6.22, 0.031, "steel", x)
        if m.lod < 2:
            m.post(5.86, 6.14, 0.055, "rubber", x)
            for z in np.linspace(5.88, 6.12, 6 if m.lod == 0 else 2):
                m.post(z, z + 0.026, [0.093, 0.069], "ivory", x, sides=8)
            m.box((x, 0, 5.65), (0.16, 0.078, 0.053), "bronze")
    if m.lod == 0:
        for z in (5.45 if not sf else 5, 6.21, 7.65):
            m.post(z - 0.045, z + 0.055, 0.143, "steel")


def bollard(m):
    m.post(0, 0.96 if m.lod < 2 else 1.03, [0.106, 0.082], "enamel")
    m.post(0.72, 0.84, 0.092, "reflector")
    if m.lod < 2:
        m.post(0, 0.09, 0.136, "steel")
        m.dome((0, 0, 0.95), 0.083, "enamel")
        if m.lod == 0:
            for z in (0.69, 0.85, 0.92):
                m.post(z, z + 0.021, 0.096, "bronze")


def bench(m):
    for x in (-0.71, 0.71):
        for y in (-0.18, 0.18):
            m.box((x, y, 0.207), (0.084, 0.076, 0.414), "enamel")
            if m.lod == 0:
                m.box((x, y, 0.019), (0.14, 0.12, 0.038), "steel")
        m.box((x, 0, 0.391), (0.096, 0.536, 0.069), "enamel")
        m.box((x, 0.294, 0.65), (0.068, 0.061, 0.594), "enamel", -0.21)
        if m.lod < 2:
            m.tube(
                [(x, -0.21, 0.436), (x, -0.21, 0.631), (x, -0.157, 0.682), (x, 0.298, 0.682)], 0.028, "enamel"
            )
    if m.lod == 2:
        m.box((0, 0, 0.448), (1.92, 0.54, 0.056), "oak")
        m.box((0, 0.25, 0.729), (1.92, 0.052, 0.39), "oak", -0.21)
        return
    for i in range(6):
        m.box((0, -0.23 + i * 0.092, 0.45), (1.92, 0.081, 0.052), "oak" if i % 3 else "grain")
    for i in range(4):
        y, z = 0.221 + i * 0.02, 0.574 + i * 0.101
        m.box((0, y, z), (1.92, 0.054, 0.09), "oak" if i % 3 else "grain", -0.21)
        if m.lod == 0:
            for x in (-0.71, 0.71):
                m.tube([(x, y - 0.022, z), (x, y - 0.034, z)], 0.009, "steel", 8)


def shelter(m):
    # Open bays instead of opaque stand-ins for glazing.
    for x in (-1.87, 0, 1.87):
        m.box((x, 0.54, 1.19), (0.115, 0.115, 2.38), "steel")
        m.box((x, 0, 2.31), (0.105, 1.57, 0.116), "steel")
        if m.lod < 2:
            m.tube([(x, 0.54, 1.72), (x, -0.43, 2.32)], 0.039, "zinc")
            m.box((x, 0.54, 0.071), (0.2, 0.2, 0.142), "enamel")
    m.box((0, 0, 2.415), (4.34, 1.69, 0.116), "zinc")
    m.box((0, -0.829, 2.41), (4.36, 0.075, 0.19), "teal")
    m.box((0, 0.54, 1.07), (3.81, 0.064, 0.067), "teal")
    m.box((1.87, -0.073, 1.23), (0.118, 1.15, 1.93), "enamel")
    m.box((1.799, -0.073, 1.23), (0.029, 1.043, 1.796), "ivory")
    m.box((-0.37, 0.189, 0.467), (2.57, 0.43, 0.082), "oak")
    for x in (-1.43, 0.69):
        m.box((x, 0.19, 0.219), (0.092, 0.22, 0.438), "steel")
    if m.lod < 2:
        m.box((1.78, -0.073, 1.961), (0.019, 1.041, 0.23), "teal")
        m.box((-1.79, -0.874, 2.411), (0.43, 0.026, 0.135), "ivory")
        m.box((0, 0.54, 0.36), (3.81, 0.064, 0.068), "steel")
        for x in (-1.42, 1.42):
            m.box((x, -0.34, 2.34), (0.68, 0.14, 0.044), "reflector")
        if m.lod == 0:
            for i in range(5):
                y = -0.45 + i * 0.187
                m.box((1.78, y, 1.16), (0.017, 0.017, 1.14), "teal")
                for j in range(4):
                    m.post(0.68 + j * 0.26, 0.738 + j * 0.26, 0.032, "ochre", 1.76, y, sides=6)
            for x in np.arange(-2, 2.1, 0.4):
                m.box((x, 0, 2.49), (0.031, 1.61, 0.044), "steel")


def hydrant(m):
    m.post(0, 0.78, 0.161, "enamel")
    m.post(0, 0.118, 0.222, "enamel")
    m.post(0.705, 0.786, 0.211, "zinc")
    m.dome((0, 0, 0.781), 0.193, "zinc")
    m.post(0.948, 1.023, 0.052, "steel", sides=5)
    for x, y in ((-1, 0), (1, 0), (0, -1)):
        radius = 0.126 if y else 0.089
        m.tube([(0, 0, 0.48), (0.245 * x, 0.245 * y, 0.48)], radius, "enamel")
        if m.lod < 2:
            m.tube([(0.207 * x, 0.207 * y, 0.48), (0.268 * x, 0.268 * y, 0.48)], radius + 0.017, "steel")
            m.tube([(0.26 * x, 0.26 * y, 0.48), (0.311 * x, 0.311 * y, 0.48)], 0.045, "zinc", 5)
    if m.lod == 0:
        for i in range(8):
            a = tau * i / 8
            m.post(0.78, 0.818, 0.019, "steel", 0.187 * cos(a), 0.187 * sin(a), sides=6)
        for z in (0.17, 0.64):
            m.post(z, z + 0.033, 0.18, "steel")
        for s in (-1, 1):
            m.tube(
                [
                    (s * 0.24, -0.07, 0.43),
                    (s * 0.221, -0.132, 0.25),
                    (s * 0.15, -0.2, 0.19),
                    (s * 0.09, -0.24, 0.397),
                ],
                0.009,
                "bronze",
                5,
            )


FAMILIES = (
    "tree_broadleaf",
    "tree_palm",
    "tree_banyan_street",
    "streetlight_hk",
    "streetlight_nyc",
    "streetlight_sf",
    "traffic_signal_mast",
    "tram_pole_hk",
    "tram_pole_sf",
    "bollard",
    "bench",
    "bus_shelter",
    "fire_hydrant_nyc",
)


def bake(name, lod, path):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    collection = bpy.data.collections.new("Asset")
    bpy.context.scene.collection.children.link(collection)
    palette = materials()
    m = Builder(lod)
    if name == "tree_palm":
        palm(m, collection, palette)
    elif name.startswith("tree_"):
        hardwood(m, collection, palette, name == "tree_banyan_street")
    elif name.startswith("streetlight_"):
        streetlight(m, name.split("_")[-1])
    elif name.startswith("tram_pole_"):
        tram(m, name == "tram_pole_sf")
    else:
        {
            "bollard": bollard,
            "bench": bench,
            "bus_shelter": shelter,
            "fire_hydrant_nyc": hydrant,
            "traffic_signal_mast": signal,
        }[name](m)
    m.object(name, collection, palette)
    export(bpy, collection.name, path)
    with np.load(path, allow_pickle=False) as pack:
        return dict(pack)


def normalize(data, scale):
    # District scales positions at placement; precondition the normals for
    # the corresponding inverse transpose. Keep hard edges at shared corners.
    xyz = data["vertices"] / scale
    normals = data["normals"] * scale
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    corners, indices = np.unique(np.column_stack((xyz, normals)).astype("f4"), axis=0, return_inverse=True)
    pbr, slots = np.unique(data["pbr"], axis=0, return_inverse=True)
    return dict(
        vertices=corners[:, :3],
        normals=corners[:, 3:],
        triangles=indices.ravel()[data["triangles"]].astype("i4"),
        material_ids=slots.ravel()[data["material_ids"]].astype("i4"),
        pbr=pbr,
    )


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    catalog = {}
    for name in FAMILIES:
        with TemporaryDirectory(dir=out) as scratch:
            levels = [bake(name, i, Path(scratch) / f"{i}.npz") for i in range(3)]
        # One envelope across all LODs. Do not centre a cantilever on its arm.
        extent = np.max([np.abs(level["vertices"]).max(0) for level in levels], axis=0)
        scale = np.ceil(extent.astype(float) * [200, 200, 100] - 1e-5) / 100
        spec = dict(lods=[], scale_m=scale.tolist(), bounds=[], triangles=[])
        for i, level in enumerate(levels):
            asset = normalize(level, scale)
            path = out / f"{name}-lod{i}.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, **asset)
            xyz = asset["vertices"]
            spec["lods"].append(path.name)
            spec["bounds"].append([xyz.min(0).tolist(), xyz.max(0).tolist()])
            spec["triangles"].append(len(asset["triangles"]))
        catalog[name] = spec
        print(name, spec["triangles"], flush=True)
    with (out / "manifest.json").open("x", encoding="utf8") as stream:
        json.dump(dict(asset_catalog=catalog), stream, indent=2, allow_nan=False)
        stream.write("\n")
    return catalog


def contact_sheet(out, catalog):
    """One CPU render of independently fitted tiles, rebuilt from the actual NPZs."""
    import bpy

    from mathutils import Euler

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    palette = materials()
    by_factors = {tuple(np.float32(v)): palette[k] for k, v in PALETTE.items()}
    view = np.array(Euler((0.23, 0, 0.43), "ZXY").to_matrix())
    for i, (name, spec) in enumerate(catalog.items()):
        scale = np.array(spec["scale_m"])
        for lod, path in enumerate(spec["lods"]):
            with np.load(out / path, allow_pickle=False) as data:
                xyz = (data["vertices"] * scale) @ view.T
                if lod == 0:
                    center = (xyz.min(0) + xyz.max(0)) / 2
                    zoom = 0.88 / np.ptp(xyz[:, [0, 2]], axis=0).max()
                xyz = (xyz - center) * zoom + [i % 7 - 3, 0, 2.5 - i // 7 * 3 - lod]
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(xyz.tolist(), [], data["triangles"].tolist())
                for factors in data["pbr"]:
                    mesh.materials.append(by_factors[tuple(np.float32(factors))])
                mesh.polygons.foreach_set("material_index", data["material_ids"])
                normals = data["normals"] / scale @ view.T
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
                mesh.normals_split_custom_set_from_vertices(normals.tolist())
                mesh.update()
                scene.collection.objects.link(bpy.data.objects.new(path, mesh))
    camera = bpy.data.cameras.new("Contact sheet")
    camera.type = "ORTHO"
    camera.ortho_scale = 7
    scene.camera = bpy.data.objects.new("Camera", camera)
    scene.collection.objects.link(scene.camera)
    scene.camera.location = (0, -10, 0)
    scene.camera.rotation_euler = (pi / 2, 0, 0)
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.color = (0.52, 0.58, 0.64)
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 3.3
    light = bpy.data.objects.new("Sun", sun)
    light.rotation_euler = (0.86, -0.56, 0)
    scene.collection.objects.link(light)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = 7 * 192
    scene.render.resolution_y = 6 * 192
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(Path(mkdtemp(prefix="city-props-", dir="/tmp")) / "contact.png")
    bpy.ops.render.render(write_still=True)
    print(scene.render.filepath)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path, help="new or empty template directory")
    cli.add_argument(
        "--render-contact-sheet", action="store_true", help="render 4 spp Cycles CPU preview to /tmp"
    )
    args = cli.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        cli.error("--out must be new or empty")
    catalog = generate(args.out)
    if args.render_contact_sheet:
        contact_sheet(args.out, catalog)


if __name__ == "__main__":
    main()
