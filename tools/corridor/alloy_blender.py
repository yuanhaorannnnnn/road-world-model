"""Optional close-up rolling gear, modelled in the hub's own frame.

The XZ unit circle is the nominal rolling radius. Y ±1 maps to the axle
half-width. The left and right sides share the same mesh by mirroring Y.
Keep the calliper fixed to the upright, separate from the rotating disc.
"""

from __future__ import annotations

import math
import numpy as np


def _palette(bpy):
    materials = {}
    for key, rgb, metal, rough in (
        ("Rubber tread", "21242a", 0.018, 0.817),
        ("Sidewall", "292b30", 0.025, 0.729),
        ("Stamp", "373a40", 0.063, 0.649),
        ("Milled", "ced2d6", 0.876, 0.236),
        ("Lattice", "474e5a", 0.663, 0.317),
        ("Barrel", "20252b", 0.627, 0.415),
        ("Iron rotor", "798287", 0.685, 0.419),
        ("Vents", "171c24", 0.29, 0.436),
        ("Bolts", "bbc1c3", 0.84, 0.215),
        ("Enamel brake", "ad4a32", 0.328, 0.327),
        ("Dark rubber", "141821", 0.021, 0.815),
    ):
        mat = bpy.data.materials.new(key)
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = tuple((c / 255) ** 2.2 for c in bytes.fromhex(rgb)) + (
            1.0,
        )
        shader.inputs["Metallic"].default_value = metal
        shader.inputs["Roughness"].default_value = rough
        mat.use_backface_culling = True
        materials[key] = mat
    return materials


def polar(r, y, a):
    return (r * math.cos(a), y, r * math.sin(a))


class Form:
    def __init__(self):
        self.points, self.faces, self.colors = [], [], []

    def loops(self, sections, colors, closed=True):
        k = len(self.points)
        n = len(sections[0])
        for section in sections:
            self.points.extend(section)
        for i in range(len(sections) - (0 if closed else 1)):
            a, b = k + i * n, k + (i + 1) % len(sections) * n
            for j in range(n):
                m = (j + 1) % n
                self.faces.append((a + j, b + j, b + m, a + m))
                self.colors.append(colors(i, j) if callable(colors) else colors)
        if not closed:
            last = k + (len(sections) - 1) * n
            self.faces.extend([tuple(range(k, k + n)), tuple(range(last, last + n))])
            self.colors.extend([colors(0, 0), colors(0, 0)] if callable(colors) else [colors, colors])

    def ring(self, profile, material, n=96, offset=(0.0, 0.0)):
        x, z = offset

        def row(r, y):
            return [
                (x + r * math.cos(i * math.tau / n), y, z + r * math.sin(i * math.tau / n)) for i in range(n)
            ]

        self.loops([row(*pair) for pair in profile], material)

    def cylinder(self, r, y, d, key, n=24, offset=(0, 0)):
        x, z = offset
        circles = [
            [(x + r * math.cos(a), v, z + r * math.sin(a)) for a in np.arange(n) * (math.tau / n)]
            for v in (y, y + d)
        ]
        self.loops(circles, key, closed=False)

    def ribbon(self, a, stations, material="Lattice", cap=None):
        sections = []
        for r, s, width, y, depth in stations:
            # Radial and tangential distance are both measured in radius units.
            def p(u, v):
                x, _, z = polar(r, v, a)
                return x - (s + u) * math.sin(a), v, z + (s + u) * math.cos(a)

            bevel = min(width * 0.297, 0.011)
            sections.append(
                [
                    p(-width + bevel, y),
                    p(width - bevel, y),
                    p(width, y - 0.018),
                    p(width * 0.891, y - depth),
                    p(-width * 0.891, y - depth),
                    p(-width, y - 0.018),
                ]
            )
        self.loops(sections, lambda i, j: cap if j == 0 and cap else material, closed=False)

    def bake(self, bpy, name, palette):
        import bmesh

        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.points, [], self.faces)
        names = list(dict.fromkeys(self.colors))
        for k in names:
            mesh.materials.append(palette[k])
        mesh.polygons.foreach_set(
            "material_index", np.asarray([names.index(c) for c in self.colors], np.int32)
        )
        mesh.update()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        for face in bm.faces:
            face.smooth = True
        bm.normal_update()
        for edge in bm.edges:
            edge.smooth = edge.calc_face_angle(0.0) < math.radians(34.0)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        if mesh.validate(verbose=False):
            raise ValueError("Non-manifold rolling detail")
        obj = bpy.data.objects.new(name, mesh)
        obj["frame"] = "wheel-radius-xz-half-width-y"
        bpy.context.collection.objects.link(obj)


def _carcass(gear):
    # Crown, recessed drainage channels, rounded shoulder and the outer bead.
    shoulder = [
        (0.681, 0.835),
        (0.708, 0.937),
        (0.763, 0.983),
        (0.844, 1.0),
        (0.893, 0.986),
        (0.926, 0.95),
        (0.966, 0.831),
        (0.989, 0.694),
        (1.0, 0.57),
    ]
    crown = []
    for y in (-0.421, -0.146, 0.156, 0.429):
        crown.extend(
            [
                (1.0, y - 0.036),
                (0.994, y - 0.026),
                (0.984, y - 0.022),
                (0.984, y + 0.022),
                (0.994, y + 0.026),
                (1.0, y + 0.036),
            ]
        )
    profile = [(r, -y) for r, y in shoulder] + crown + shoulder[::-1]

    def rubber(i, j):
        if i < 6 or i > len(profile) - 8:
            return "Sidewall"
        return "Dark rubber" if profile[i][0] < 0.99 else "Rubber tread"

    gear.ring(profile, rubber, 112)
    for r, y in (
        (0.726, 0.966),
        (0.759, 0.984),
        (0.797, 0.994),
        (0.861, 1.0),
        (0.893, 0.987),
        (0.906, 0.975),
    ):
        gear.ring([(r - 0.004, y - 0.005), (r, y + 0.004), (r + 0.005, y - 0.005)], "Stamp", 96)
    # Raised shoulder moulding, with small breaks at four quadrants.
    for i in range(96):
        if i % 24 in (0, 1, 2):
            continue
        a = math.tau * i / 96
        gear.ribbon(
            a, [(0.902, 0.0, 0.006, 0.979, 0.025), (0.939, 0.029, 0.008, 0.912, 0.043)], "Sidewall", "Stamp"
        )


def _alloy(gear):
    gear.ring(
        [
            (0.638, -0.806),
            (0.691, -0.826),
            (0.712, -0.772),
            (0.711, 0.94),
            (0.702, 0.981),
            (0.677, 0.996),
            (0.655, 0.973),
            (0.648, 0.901),
            (0.635, 0.896),
        ],
        lambda i, j: "Milled" if 4 <= i <= 6 else "Barrel",
    )
    gear.ring(
        [(0.575, 0.697), (0.651, 0.735), (0.659, 0.934), (0.612, 0.915), (0.599, 0.824)],
        lambda i, j: "Lattice" if i == 2 else "Barrel",
    )
    # Five forked, slightly swept front blades with a machined highlight.
    for i in range(5):
        a = i * math.tau / 5
        gear.ribbon(
            a,
            [
                (0.092, 0.0, 0.076, 0.795, 0.17),
                (0.168, 0.009, 0.086, 0.838, 0.239),
                (0.294, 0.023, 0.069, 0.914, 0.168),
                (0.373, 0.037, 0.062, 0.962, 0.139),
            ],
            "Lattice",
            "Milled",
        )
        for side in (-1.0, 1.0):
            gear.ribbon(
                a,
                [
                    (0.291, 0.024 + side * 0.033, 0.036, 0.919, 0.168),
                    (0.383, 0.043 + side * 0.045, 0.033, 0.962, 0.172),
                    (0.586, 0.055 + side * 0.141, 0.031, 0.931, 0.162),
                    (0.633, 0.051 + side * 0.157, 0.046, 0.925, 0.17),
                ],
                "Lattice",
                "Milled",
            )
        at = (0.144 * math.cos(a), 0.144 * math.sin(a))
        gear.cylinder(0.035, 0.785, 0.078, "Vents", 16, at)
        gear.cylinder(0.021, 0.861, 0.022, "Bolts", 6, at)
        gear.cylinder(0.009, 0.883, 0.002, "Vents", 6, at)
    gear.ring(
        [
            (0.043, 0.392),
            (0.179, 0.405),
            (0.211, 0.681),
            (0.198, 0.848),
            (0.124, 0.862),
            (0.11, 0.851),
            (0.04, 0.846),
        ],
        "Lattice",
        56,
    )
    gear.cylinder(0.116, 0.825, 0.055, "Milled", 48)
    gear.cylinder(0.103, 0.876, 0.019, "Barrel", 48)
    for i in range(3):
        gear.ribbon(
            i * math.tau / 3,
            [(0.011, 0.0, 0.008, 0.899, 0.02), (0.084, 0.018, 0.006, 0.905, 0.022)],
            "Milled",
        )
    gear.cylinder(0.011, 0.866, 0.125, "Vents", 9, (-0.329, 0.516))
    gear.cylinder(0.014, 0.987, 0.018, "Bolts", 9, (-0.329, 0.516))


def _brakes(gear, fixed):
    gear.ring(
        [
            (0.139, 0.038),
            (0.525, 0.038),
            (0.53, 0.205),
            (0.512, 0.232),
            (0.27, 0.232),
            (0.248, 0.387),
            (0.117, 0.395),
        ],
        lambda i, j: "Iron rotor" if i in (1, 2, 3) else "Barrel",
        72,
    )
    for i in range(24):
        for j in range(3):
            a = math.tau * i / 24 + j * 0.056
            r = 0.342 + 0.071 * j
            gear.cylinder(0.0123, 0.231, 0.0027, "Vents", 7, (r * math.cos(a), r * math.sin(a)))
    for r in (0.316, 0.386, 0.459, 0.514):
        gear.ring([(r - 0.002, 0.229), (r, 0.234), (r + 0.002, 0.229)], "Lattice", 64)

    def caliper(a):
        return [
            polar(0.361, -0.081, a),
            polar(0.556, -0.072, a),
            polar(0.571, 0.217, a),
            polar(0.551, 0.416, a),
            polar(0.496, 0.474, a),
            polar(0.419, 0.467, a),
            polar(0.362, 0.431, a),
        ]

    fixed.loops([caliper(i) for i in np.linspace(2.44, 3.37, 12)], "Enamel brake", closed=False)
    for a in (2.517, 3.293):
        fixed.cylinder(0.019, 0.452, 0.024, "Lattice", 8, (0.471 * math.cos(a), 0.471 * math.sin(a)))


def add(bpy):
    palette = _palette(bpy)
    rolling = Form()
    fixed = Form()
    _carcass(rolling)
    _alloy(rolling)
    _brakes(rolling, fixed)
    rolling.bake(bpy, "rolling", palette)
    fixed.bake(bpy, "upright", palette)
