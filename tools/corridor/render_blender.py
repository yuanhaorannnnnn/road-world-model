"""Offline scene inspection, sharing the actual meshes, not a reference image.

Run with Blender 4.3's bpy, NumPy and the repository on PYTHONPATH. A separate
pose sheet defines the views in the local metre frame. Camera choices never
change a building, paint trace, instance transform or road elevation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import bpy
import numpy as np
from mathutils import Vector

from roadworld.district.geometry import primitives, verified, distance


from tools.corridor.cycles_surfaces import node, inputs, mix, tint, load, ground_shader


class Materials:
    def __init__(self, root, cache):
        self.root = Path(root)
        self.cache = Path(cache)
        self.known = {}

    def material(self, p):
        key = p.label, hashlib.sha256(p.photo).hexdigest() if p.photo else "", str(p.material)
        if key in self.known:
            return self.known[key]
        name = p.label
        pbr = p.material["pbrMetallicRoughness"]
        mat = bpy.data.materials.new(name)
        self.known[key] = mat
        mat.use_nodes = True
        tree = mat.node_tree
        bsdf = tree.nodes["Principled BSDF"]
        out = tree.nodes["Material Output"]
        color = tint(pbr.get("baseColorFactor", (1.0, 1.0, 1.0)))
        rough = pbr["roughnessFactor"]
        metal = pbr["metallicFactor"]
        if p.colors is not None:
            attr = node(tree, "VertexColor", layer_name="Tint")
            color = mix(tree, attr.outputs[0], color)
        alpha = None
        if p.photo is not None:
            path = self.cache / (key[1] + (".png" if p.texture_type == "image/png" else ".jpg"))
            if not path.is_file():
                path.write_bytes(p.photo)
            alb = node(tree, "TexImage", image=load(path), extension="EXTEND")
            color = mix(tree, alb.outputs[0], color)
            if p.material.get("alphaMode") == "MASK":
                alpha = inputs(
                    tree,
                    node(tree, "Math", operation="GREATER_THAN"),
                    [(0, alb.outputs[1]), (1, float(p.material["alphaCutoff"]))],
                ).outputs[0]
        if name in ("Aerial", "Capture", "Backdrop"):
            if name == "Backdrop":
                # Aerial exposures are bright, baked summer light. Compress
                # the chroma in the scenic version; never grade the raw pass.
                h = inputs(
                    tree,
                    node(tree, "HueSaturation"),
                    [("Color", color), ("Saturation", 0.685), ("Value", 0.68)],
                )
                fog = inputs(
                    tree,
                    node(tree, "MapRange"),
                    [
                        (0, node(tree, "CameraData").outputs["View Distance"]),
                        ("From Min", 60.0),
                        ("From Max", 1510.0),
                        ("To Min", 0.044),
                        ("To Max", 0.52),
                    ],
                )
                color = mix(tree, h.outputs[0], (0.524, 0.611, 0.716, 1.0), fog.outputs[0], "MIX")
            light = inputs(tree, node(tree, "Emission"), [(0, color), (1, 1.14)])
            tree.links.new(light.outputs[0], out.inputs[0])
            return mat
        if name in ("Relief", "Basin", "Horizon"):
            # Distant aerial colours already include sun and shadow. Use
            # consistent atmospheric extinction on terrain and roof masses.
            distance = node(tree, "CameraData").outputs["View Distance"]
            ray = inputs(tree, node(tree, "Math", operation="MULTIPLY"), [(0, distance), (1, -0.000135)])
            transmission = inputs(tree, node(tree, "Math", operation="EXPONENT"), [(0, ray.outputs[0])])
            source = mix(tree, color, (1.40, 1.44, 1.46, 1.0)) if name == "Basin" else color
            color = mix(tree, (0.339, 0.389, 0.457, 1.0), source, transmission.outputs[0], "MIX")
            light = inputs(tree, node(tree, "Emission"), [(0, color), (1, 1.008)])
            tree.links.new(light.outputs[0], out.inputs[0])
            return mat
        coords = node(tree, "NewGeometry").outputs["Position"]
        perturb = None
        if name in {"Asphalt", "Bark", "Grass", "Timber", "Sidewalk", "Paving", "Shingle", "Ballast"}:
            color, rough, perturb = ground_shader(tree, coords, self.root, name, color)
        if name in ("Stone", "Wall", "Paint", "Crosstie", "Mulch", "Gravel", "Tile", "Trim", "Water", "Shade"):
            freq, depth, contrast = {
                "Stone": (79.0, 0.016, 0.44),
                "Wall": (74.0, 0.003, 0.16),
                "Paint": (128.0, 0.005, 0.5),
                "Crosstie": (41.0, 0.009, 0.38),
                "Mulch": (12.0, 0.035, 0.54),
                "Gravel": (22.0, 0.055, 0.71),
                "Tile": (14.0, 0.006, 0.47),
                "Trim": (54.0, 0.002, 0.07),
                "Water": (3.7, 0.056, 0.18),
                "Shade": (146.0, 0.001, 0.126),
            }[name]
            uvw = coords
            if name == "Water":
                vec = inputs(
                    tree,
                    node(tree, "VectorMath", operation="MULTIPLY"),
                    [(0, coords), (1, (0.5, 1.7, 1.0))],
                )
                uvw = vec.outputs[0]
            noise = inputs(
                tree,
                node(tree, "TexNoise"),
                [(0, uvw), ("Scale", freq), ("Detail", 4.0), ("Roughness", 0.58)],
            )
            tone = inputs(
                tree, node(tree, "MapRange"), [(0, noise.outputs[0]), ("To Min", 0.12), ("To Max", 1.22)]
            )
            color = mix(tree, color, tone.outputs[0], contrast)
            if name in {"Stone", "Trim", "Wall"}:
                broad = inputs(
                    tree,
                    node(tree, "TexNoise"),
                    [(0, coords), ("Scale", 1.35), ("Detail", 7.0), ("Roughness", 0.65)],
                )
                umber = inputs(
                    tree,
                    node(tree, "MapRange"),
                    [
                        (0, broad.outputs[0]),
                        ("From Min", 0.217),
                        ("From Max", 0.705),
                        ("To Min", 0.657),
                        ("To Max", 1.183),
                    ],
                )
                color = mix(tree, color, umber.outputs[0])
            perturb = inputs(
                tree,
                node(tree, "Bump"),
                [("Height", noise.outputs[0]), ("Strength", 0.45), ("Distance", depth)],
            )
        if name in ("Facade", "Roof"):
            color = mix(tree, color, (1.07, 1.06, 1.06, 1.0))
        if name == "Glass":
            rough = 0.064
            metal = 0.22
            inputs(tree, bsdf, [("Coat Weight", 0.91), ("Coat Roughness", 0.044), ("IOR", 1.74)])
        if name == "Lamp":
            inputs(tree, bsdf, [("Emission Color", color), ("Emission Strength", 0.91)])
        if name == "Water":
            rough = 0.082
            metal = 0.105
            color = mix(tree, color, (0.155, 0.255, 0.201, 1.0))
            inputs(tree, bsdf, [("Coat Weight", 0.6), ("Coat IOR", 1.336), ("Coat Roughness", 0.11)])
        inputs(tree, bsdf, [("Base Color", color), ("Roughness", rough), ("Metallic", metal)])
        if perturb:
            tree.links.new(perturb.outputs[0], bsdf.inputs["Normal"])
        if name in ("Glazing", "Ripple"):
            transmit = inputs(tree, node(tree, "BsdfTransparent"), [("Color", (0.903, 0.973, 0.98, 1.0))])
            pane = inputs(
                tree,
                node(tree, "MixShader"),
                [(0, 0.51 if name == "Ripple" else 0.21), (1, transmit.outputs[0]), (2, bsdf.outputs[0])],
            )
            tree.links.new(pane.outputs[0], out.inputs[0])
        if alpha is not None:
            translucent = inputs(tree, node(tree, "BsdfTranslucent"), [("Color", color)])
            body = inputs(
                tree,
                node(tree, "MixShader"),
                [(0, 0.34), (1, bsdf.outputs[0]), (2, translucent.outputs[0])],
            )
            cut = inputs(
                tree,
                node(tree, "MixShader"),
                [(0, alpha), (1, node(tree, "BsdfTransparent").outputs[0]), (2, body.outputs[0])],
            )
            tree.links.new(cut.outputs[0], out.inputs[0])
        return mat


def flat(value, dtype):
    return np.ascontiguousarray(value, dtype=dtype).reshape(-1)


def mesh_from(p, mat):
    mesh = bpy.data.meshes.new(p.label)
    mesh.vertices.add(len(p.xyz))
    mesh.vertices.foreach_set("co", flat(p.xyz, "f4"))
    mesh.loops.add(p.indices.size)
    mesh.loops.foreach_set("vertex_index", flat(p.indices, "i4"))
    mesh.polygons.add(len(p.indices))
    mesh.polygons.foreach_set("loop_start", np.arange(0, p.indices.size, 3, dtype="i4"))
    mesh.update(calc_edges=True)
    if p.uv is not None:
        uv = mesh.uv_layers.new(name="UV")
        coords = p.uv[p.indices]
        coords[:, :, 1] = 1.0 - coords[:, :, 1]
        uv.data.foreach_set("uv", flat(coords, "f4"))
    if p.colors is not None:
        attr = mesh.color_attributes.new(name="Tint", type="FLOAT_COLOR", domain="POINT")
        attr.data.foreach_set("color", flat(p.colors.astype("f4") / 255.0, "f4"))
    if p.normal is not None and p.label in {"Bark", "Asphalt", "Grass", "Foliage", "Sidewalk"}:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
        mesh.normals_split_custom_set_from_vertices(p.normal.tolist())
    mesh.materials.append(mat)
    return mesh


def add_scene(scene, folder, materials, poses, radius, *, extra=None, raw=False):
    # High-angle plates see a much deeper strip of road than wheel-level
    # cameras. The same objects and coordinates are used in both views.
    radius += 2.2 * max(0.0, max(p["eye"][2] for p in poses) - 16.0)

    def include(b, reach=radius):
        return min(distance(b, p["eye"]) for p in poses) < reach

    def instance(mesh, name):
        ob = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(ob)
        if mesh.name.split(".")[0] == "Paint":
            ob.visible_shadow = False
        return ob

    def load_json(key):
        return json.loads((folder / key).read_bytes())

    def source(row):
        for p in primitives(verified(folder, row)):
            if not raw and p.label in ("WaterCapture", "Transient"):
                continue
            if raw and p.label in ("Backdrop", "WaterCapture", "Transient"):
                from dataclasses import replace

                p = replace(p, label="Aerial")
            if p.label == "Capture" and not raw:
                # Fallback to the photographic surface outside the high-detail
                # neighbourhood. Keeping the entire capture cut while culling
                # the new district creates an open slit further down the road.
                if include(row["bounds"], radius - 22.0):
                    continue
                from dataclasses import replace

                p = replace(p, label="Backdrop")
            yield mesh_from(p, materials.material(p))

    layers = (
        []
        if raw
        else [
            "ground",
            "buildings",
            "details",
            "places",
            "shore",
            "water",
            "relief",
            "fringe",
            "harbour",
            "planting",
        ]
    )
    for layer in layers:
        if not (folder / (layer + ".json")).exists():
            continue
        count = 0
        for row in load_json(layer + ".json").values():
            if not include(row["bounds"]):
                continue
            for mesh in source(row):
                instance(mesh, row["key"])
            count += 1
        print("Layer", layer, count, flush=True)
    if not raw:
        prototypes = {}
        types = load_json("trees.json")
        count = 0
        for record in load_json("avenues.json")["records"]:
            xyz = record["base_m"]
            d = min(math.dist(xyz[:2], p["eye"][:2]) for p in poses)
            reach = max(378.0, radius) if record["id"].startswith("laser.") else radius
            if d > reach:
                continue
            family = record["family"]
            level = 0 if d < 90 else 1 if d < 170 else 2
            key = family, level
            if key not in prototypes:
                prototypes[key] = list(source(types[family][level]))
            for mesh in prototypes[key]:
                ob = instance(mesh, record["id"])
                ob.location = xyz
                ob.rotation_euler.z = record["angle_rad"]
                ob.scale = record["scale_m"]
            count += 1
        print("Instances", count, flush=True)
    if extra:
        for row in extra:
            for mesh in source(row):
                ob = instance(mesh, row["key"])
                if mesh.name.split(".")[0] in {"Aerial", "Capture", "Backdrop"}:
                    ob.visible_shadow = False
                    ob.visible_diffuse = False
                    ob.visible_glossy = True


def sky_dome(scene, root, scale=1.0, angle=223.0, elevation=38.0, *, recorded=False):
    scene.world = bpy.data.worlds.new("Open air")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    vec = node(tree, "TexCoord").outputs["Generated"]
    # Solar azimuth can be set by the director. The measurements do not
    # identify lighting, occupants or an exact time of day for this shot.
    mapping = node(tree, "Mapping")
    inputs(tree, mapping, [(0, vec), ("Rotation", (0.0, 0.0, -math.radians(angle + 36.0)))])
    mapping.name = "Sky orientation"

    def environment(key, ceiling, gain):
        tex = node(tree, "TexEnvironment", image=load(root / (key + "_4k.hdr")))
        tree.links.new(mapping.outputs[0], tex.inputs[0])
        limit = inputs(
            tree, node(tree, "VectorMath", operation="MINIMUM"), [(0, tex.outputs[0]), (1, (ceiling,) * 3)]
        )
        return inputs(
            tree, node(tree, "VectorMath", operation="MULTIPLY"), [(0, limit.outputs[0]), (1, gain)]
        ).outputs[0]

    fair = "qwantani_afternoon_puresky"
    cloud = "kloofendal_38d_partly_cloudy_puresky"
    studio = not recorded and all((root / (key + "_4k.hdr")).is_file() for key in (fair, cloud))
    if studio:
        # Both calibrated domes place their solar core 36° from -U.
        # Cap it before exposing either map so there is only one key light.
        clear = environment(fair, 1.38, (2.034, 1.932, 1.776))
        broken = environment(cloud, 2.24, (1.478, 1.535, 1.689))
        dome = mix(tree, clear, broken, 0.316, "MIX")
    else:
        dome = environment("kloppenheim_03_puresky", 3.1, (0.81, 0.81, 0.81))
    inputs(tree, tree.nodes["Background"], [(0, dome), (1, scale)])
    data = bpy.data.lights.new("Sunlight", "SUN")
    data.energy = (4.024 if studio else 3.65) * scale
    data.angle = 0.011
    data.color = (1.0, 0.925, 0.837)
    sun = bpy.data.objects.new("Sunlight", data)
    scene.collection.objects.link(sun)
    t, h = math.radians(angle), math.radians(elevation)
    direction = Vector([math.cos(t) * math.cos(h), math.sin(t) * math.cos(h), math.sin(h)])
    sun.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()


def setup(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    if args.device == "OPTIX":
        pref = bpy.context.preferences.addons["cycles"].preferences
        pref.compute_device_type = "OPTIX"
        pref.refresh_devices()
        for d in pref.devices:
            d.use = d.type == "OPTIX"
        if not any(d.use for d in pref.devices):
            raise RuntimeError("OptiX unavailable. Use --device CPU explicitly.")
        scene.cycles.device = "GPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = args.bounces
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_indirect = 6.0
    scene.cycles.blur_glossy = 0.8
    scene.render.use_persistent_data = True
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = args.exposure
    sky_dome(
        scene, args.materials, angle=args.sun, elevation=args.altitude, recorded=getattr(args, "raw", False)
    )
    c = bpy.data.cameras.new("View")
    cam = bpy.data.objects.new("View", c)
    scene.collection.objects.link(cam)
    scene.camera = cam
    c.clip_start = 0.075
    c.clip_end = 60000.0
    c.sensor_width = 36.0
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--materials", type=Path, default=Path("materials"))
    parser.add_argument("--device", choices=["CPU", "OPTIX"], default="CPU")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--radius", type=float, default=160.0)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--bounces", type=int, default=3)
    parser.add_argument("--width", type=int, default=1536)
    parser.add_argument("--height", type=int, default=864)
    parser.add_argument("--exposure", type=float, default=0.46)
    parser.add_argument("--sun", type=float, default=212.0)
    parser.add_argument("--altitude", type=float, default=38.0)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    args.materials = args.materials.resolve()
    poses = json.loads(args.sheet.read_bytes())
    if args.names:
        poses = [p for p in poses if p["name"] in args.names]
    if not poses:
        raise ValueError("No cameras selected")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with TemporaryDirectory(prefix="roadworld-plates-") as tmp:
        scene = setup(args)
        mats = Materials(args.materials, tmp)
        extra = json.loads(args.extra.read_bytes()) if args.extra else None
        add_scene(scene, args.root, mats, poses, args.radius, extra=extra, raw=args.raw)
        print("Built", len(scene.objects), len(mats.known), round(time.monotonic() - start, 2), flush=True)
        for i, pose in enumerate(poses):
            name = pose["name"]
            cam = scene.camera
            cam.location = Vector(pose["eye"])
            look = Vector(pose["target"]) - cam.location
            cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
            cam.data.lens = pose.get("lens", 25.0)
            cam.data.shift_y = pose.get("shift", 0.0)
            scene.render.filepath = str(args.output / (name + ".png"))
            if args.save:
                scene.frame_set(i + 1)
                for key in ("location", "rotation_euler"):
                    cam.keyframe_insert(data_path=key)
                cam.data.keyframe_insert(data_path="lens")
                cam.data.keyframe_insert(data_path="shift_y")
            bpy.ops.render.render(write_still=True)
            print("Shot", name, round(time.monotonic() - start, 2), flush=True)
        if args.save:
            scene.frame_start = 1
            scene.frame_end = len(poses)
            scene.frame_set(1)
            bpy.ops.file.pack_all()
            bpy.ops.wm.save_as_mainfile(filepath=str(args.output / "session.blend"))
        print("Done", flush=True)


if __name__ == "__main__":
    main()
