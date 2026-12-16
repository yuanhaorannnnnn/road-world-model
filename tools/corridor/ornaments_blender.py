"""Build the reusable allegorical stonework for the historic roofline.

Uses Blender's Python API and a Geometry Nodes finish. A pair of fully
draped figures and a lyre suggest the silhouette, not a scan of any statue.
Run with a Blender Python environment, not the driving environment.
"""

import argparse
import math
from pathlib import Path

import bpy
import numpy as np


def unit(x):
    return x / max(np.linalg.norm(x), 1e-9)


class Carving:
    def __init__(self):
        self.points = []
        self.faces = []

    def rings(self, rings):
        offset = len(self.points)
        m, n, _ = rings.shape
        self.points.extend(rings.reshape(-1, 3))
        for i in range(m - 1):
            for j in range(n):
                a = offset + i * n + j
                b = offset + i * n + (j + 1) % n
                self.faces.append((a, b, b + n, a + n))
        self.faces.extend(
            (tuple(range(offset + n - 1, offset - 1, -1)), tuple(range(offset + n * (m - 1), offset + n * m)))
        )

    def ornament(self, centre, scale, n=8, m=5):
        theta, phi = np.meshgrid(np.arange(n) * (2 * np.pi / n), np.linspace(-1.464, 1.464, m))
        self.rings(
            centre
            + np.stack([np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi), np.sin(phi)], axis=-1)
            * scale
        )

    def sweep(self, profile, side=(1.0, 0.0, 0.0), n=7):
        p = np.array(profile, float)
        theta = np.arange(n)[:, None] * (2 * np.pi / n)
        rings = []
        for k, row in enumerate(p):
            axis = unit(p[min(k + 1, len(p) - 1), :3] - p[max(k - 1, 0), :3])
            a = np.cross(axis, side)
            if np.linalg.norm(a) < 0.032:
                a = np.cross(axis, [0.0, 1.0, 0.0])
            a = unit(a)
            b = unit(np.cross(a, axis))
            rings.append(row[:3] + row[3] * np.cos(theta) * b + row[-1] * np.sin(theta) * a)
        self.rings(np.array(rings))

    def cloth(self, profile, phase=0):
        # Fold ridges migrate as fabric gathers at the hip.
        angle = np.arange(48) * (np.pi / 24.0)
        rings = []
        for z, x, y, w, d, ruff, twist in profile:
            phi = angle + twist
            fold = 1.0 + ruff * (
                np.sin(9 * angle + phase) + 0.4 * np.sin(17 * angle + 0.8) + 0.32 * np.sin(3 * angle)
            )
            rings.append(
                np.stack(
                    (
                        x + w * fold * np.cos(phi),
                        y + d * fold * np.sin(phi),
                        z + 0.093 * w * np.sin(3 * angle + twist),
                    ),
                    axis=-1,
                )
            )
        self.rings(np.array(rings))

    def head(self, x, y, z):
        self.ornament([x, y, z], [0.161, 0.177, 0.214], 13, 8)
        self.ornament([x + 0.012, y + 0.073, z + 0.112], [0.197, 0.189, 0.182], 12, 7)
        self.ornament([x - 0.025, y + 0.19, z + 0.17], [0.114, 0.131, 0.114], 8)
        for sign in (-1.0, 1.0):
            for k in range(5):
                self.ornament(
                    [x + sign * (0.147 + 0.023 * math.sin(k)), y + 0.022 * k, z + 0.091 - 0.052 * k],
                    [0.053, 0.065, 0.118],
                    6,
                    4,
                )
            self.ornament([x + sign * 0.068, y - 0.144, z + 0.058], [0.081, 0.043, 0.029], 6, 4)
        self.ornament([x, y - 0.179, z + 0.012], [0.029, 0.039, 0.067], 7)
        self.ornament([x, y - 0.116, z - 0.117], [0.092, 0.06, 0.086], 8)

    def wing(self, sign, spread, reach):
        # Two interleaved rows of remiges and a shorter row of coverts.
        self.sweep(
            [
                (sign * 0.071, 0.087, 1.82, 0.158),
                (sign * 0.35, 0.23, 2.15, 0.205),
                (sign * 0.57, 0.32, 2.75, 0.214),
                (sign * 0.68, 0.34, 3.02, 0.105),
            ]
        )
        for j, count in enumerate((13, 10, 9)):
            for i, b in enumerate(np.linspace(0.0, 1.0, count)):
                v = spread * (1.0 - 0.174 * j)
                x = 0.52 + v * (1.09 + 0.29 * b - 0.28 * b * b)
                z = 1.16 + (2.38 * reach - 0.26 * j) * b - 0.053 * j
                y = 0.284 + 0.44 * math.sin(b * math.pi) - 0.119 * j
                shoulder = 0.29 + 0.32 * b
                root = 2.072 + 0.925 * b
                self.sweep(
                    [
                        (sign * shoulder, 0.307 - 0.092 * j, root, 0.143, 0.12),
                        (
                            sign * (shoulder + v * 0.194),
                            0.372 - 0.094 * j,
                            0.91 * root + 0.09 * z,
                            0.164,
                            0.129,
                        ),
                        (sign * (x - 0.251), y - 0.021, 0.57 * z + 0.43 * root, 0.128, 0.109),
                        (sign * (x - 0.053), y, z, 0.064, 0.044),
                        (sign * x, y, z + (0.148 * b - 0.056), 0.014, 0.014),
                    ],
                    side=(0.0, 0.0, 1.0),
                    n=6,
                )

    def figure(self):
        self.cloth(
            [
                (0.015, 0, 0.035, 0.557, 0.472, 0.082, 0.0),
                (0.089, 0.021, 0.032, 0.622, 0.46, 0.13, 0.05),
                (0.43, 0.105, 0.064, 0.552, 0.413, 0.12, 0.18),
                (0.73, 0.079, 0.101, 0.464, 0.412, 0.113, 0.2),
                (0.962, -0.082, 0.049, 0.367, 0.362, 0.114, 0.36),
                (1.36, -0.11, 0.014, 0.32, 0.255, 0.084, 0.61),
                (1.57, -0.01, -0.031, 0.322, 0.254, 0.073, 0.77),
                (1.76, 0.025, 0.0, 0.257, 0.23, 0.046, 0.8),
                (2.02, 0.049, -0.023, 0.287, 0.246, 0.07, 0.76),
                (2.213, 0.017, -0.013, 0.395, 0.254, 0.044, 0.6),
                (2.31, -0.003, 0.016, 0.288, 0.218, 0.043, 0.7),
                (2.381, -0.069, -0.04, 0.137, 0.143, 0.027, 0.5),
            ]
        )
        self.sweep(
            [(-0.04, -0.027, 2.284, 0.141), (-0.045, -0.074, 2.434, 0.117), (-0.056, -0.101, 2.503, 0.103)]
        )
        self.head(-0.079, -0.132, 2.621)
        self.sweep(
            [
                (-0.216, 0.03, 2.277, 0.182),
                (-0.413, -0.095, 2.183, 0.187),
                (-0.484, -0.226, 1.965, 0.143),
                (-0.588, -0.484, 1.85, 0.111),
                (-0.85, -0.68, 2.128, 0.086),
                (-0.919, -0.744, 2.19, 0.086),
            ],
            side=(0.0, 0.0, 1.0),
        )
        self.ornament([-0.933, -0.746, 2.205], [0.092, 0.089, 0.128])
        self.sweep(
            [
                (0.217, 0.0, 2.266, 0.177),
                (0.39, -0.036, 2.221, 0.193),
                (0.55, -0.214, 1.96, 0.142),
                (0.588, -0.37, 1.88, 0.126),
                (0.224, -0.599, 1.823, 0.078),
                (0.115, -0.627, 1.822, 0.074),
            ]
        )
        self.ornament([0.087, -0.623, 1.837], [0.144, 0.074, 0.078])
        for j in (-1.0, 1.0):
            self.ornament([j * 0.396, -0.115, 0.369], [0.39, 0.36, 0.31])
            self.wing(j, 1.07 if j > 0 else 0.94, 1.09 if j > 0 else 1.02)
        for i in range(5):
            r = 0.072 + 0.024 * (i % 3)
            self.sweep(
                [
                    (-0.343 + i * 0.034, -0.115, 2.347, r),
                    (-0.223 + i * 0.045, -0.283, 2.124, r),
                    (0.146 + i * 0.038, -0.253, 1.819, r),
                    (0.28 + i * 0.017, -0.184, 1.47, r),
                    (0.27 + i * 0.029, -0.288, 1.065, r),
                    (0.014 + i * 0.087, -0.39, 0.675, 0.092),
                    (0.016 + i * 0.114, -0.365, 0.18, 0.138),
                ],
                side=(0.0, 1.0, 0.1),
                n=6,
            )

    def freeze(self, name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.points, [], self.faces)
        mesh.validate()
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        gn = bpy.data.node_groups.new("Limestone • " + name, "GeometryNodeTree")
        for io in ("INPUT", "OUTPUT"):
            gn.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")
        source = gn.nodes.new("NodeGroupInput")
        sub = gn.nodes.new("GeometryNodeSubdivisionSurface")
        smooth = gn.nodes.new("GeometryNodeSetShadeSmooth")
        dest = gn.nodes.new("NodeGroupOutput")
        sub.inputs["Level"].default_value = 1
        for i, node in enumerate((source, sub, smooth, dest)):
            node.location = (i * 220, 70)
        gn.links.new(source.outputs[0], sub.inputs["Mesh"])
        gn.links.new(sub.outputs["Mesh"], smooth.inputs["Geometry"])
        gn.links.new(smooth.outputs["Geometry"], dest.inputs[0])
        obj.modifiers.new("Carved folds", "NODES").node_group = gn
        final = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        out = final.to_mesh()
        try:
            out.calc_loop_triangles()
            p = np.empty(len(out.vertices) * 3, np.float32)
            n = np.empty_like(p)
            tri = np.empty(len(out.loop_triangles) * 3, np.int32)
            out.vertices.foreach_get("co", p)
            out.vertices.foreach_get("normal", n)
            out.loop_triangles.foreach_get("vertices", tri)
            if not len(p) or not len(tri) or not np.isfinite(p).all():
                raise ValueError("Empty or invalid carving")
            return p.reshape(-1, 3), tri.reshape(-1, 3), n.reshape(-1, 3)
        finally:
            final.to_mesh_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blend", type=Path)
    args = parser.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sculpture = Carving()
    sculpture.figure()
    vertices, faces, normals = sculpture.freeze("Winged allegory")
    print(len(vertices), len(faces), np.min(vertices, 0), np.max(vertices, 0), flush=True)
    np.savez_compressed(args.output, v=vertices, f=faces, n=normals)
    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))


if __name__ == "__main__":
    main()
