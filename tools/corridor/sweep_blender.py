"""Metric tubes shared by the city fittings and tree generator."""

import bpy
import numpy as np


def sweep(label, data, counts, sides, *, closed=None):
    curve = bpy.data.curves.new(label, type="CURVE")
    curve.dimensions = "3D"
    curve.twist_mode = "MINIMUM"
    start = 0
    for index, n in enumerate(counts):
        q = curve.splines.new("POLY")
        block = data[start : start + n]
        q.points.add(int(n) - 1)
        co = np.column_stack([block[:, :3], np.ones(len(block), np.float32)])
        q.points.foreach_set("co", co.ravel())
        q.points.foreach_set("radius", block[:, 3].copy())
        if closed is not None:
            q.use_cyclic_u = bool(closed[index])
        start += n
    obj = bpy.data.objects.new(label, curve)
    bpy.context.collection.objects.link(obj)
    tree = bpy.data.node_groups.new(label + " | profile", "GeometryNodeTree")
    for role in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=role, socket_type="NodeSocketGeometry")
    inp = tree.nodes.new("NodeGroupInput")
    inp.location = (-480, 100)
    circle = tree.nodes.new("GeometryNodeCurvePrimitiveCircle")
    circle.location = (-490, -80)
    circle.inputs["Resolution"].default_value = sides
    circle.inputs["Radius"].default_value = 1.0
    sweep = tree.nodes.new("GeometryNodeCurveToMesh")
    sweep.inputs["Fill Caps"].default_value = True
    sweep.location = (-190, 110)
    shade = tree.nodes.new("GeometryNodeSetShadeSmooth")
    shade.location = (50, 80)
    out = tree.nodes.new("NodeGroupOutput")
    out.location = (280, 100)
    tree.links.new(inp.outputs[0], sweep.inputs["Curve"])
    tree.links.new(circle.outputs["Curve"], sweep.inputs["Profile Curve"])
    tree.links.new(sweep.outputs["Mesh"], shade.inputs["Geometry"])
    tree.links.new(shade.outputs["Geometry"], out.inputs[0])
    obj.modifiers.new("Tube profile", "NODES").node_group = tree
    return obj


def evaluated(obj):
    graph = bpy.context.evaluated_depsgraph_get()
    final = obj.evaluated_get(graph)
    mesh = final.to_mesh()
    try:
        mesh.calc_loop_triangles()
        points = np.empty(len(mesh.vertices) * 3, np.float32)
        normals = np.empty_like(points)
        tri = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.vertices.foreach_get("co", points)
        mesh.vertices.foreach_get("normal", normals)
        mesh.loop_triangles.foreach_get("vertices", tri)
        n = normals.reshape(-1, 3)
        n[np.linalg.norm(n, axis=1) < 0.5] = [0.0, 0.0, 1.0]
        return points.reshape(-1, 3), tri.reshape(-1, 3), n
    finally:
        final.to_mesh_clear()
