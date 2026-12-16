"""Blender orthographic companion to register.project, from the shipped GLBs.

Use a clean output directory. A selection is useful for inspection only. The
compiler rejects it unless every registered elevation has a matching figure.
This process needs Blender's bpy, NumPy and the repository, no GIS libraries.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np

from roadworld.district.geometry import primitives, verified
from tools.corridor.render_blender import Materials, mesh_from, setup


def frame(scene, grid, scale, altitude):
    """Match outer pixel edges and clip to the same signed depth interval."""
    corner, right, up = (np.array(grid[k], float) for k in ("corner_m", "right", "up"))
    normal = np.cross(right, up)
    axes = np.array([right, up, normal])
    w, h = grid["size"]
    spacing = grid["spacing_m"]
    lo, hi = grid["depth_m"]
    if not (
        np.allclose(axes @ axes.T, np.eye(3), atol=1.0e-6, rtol=0)
        and np.isfinite(corner).all()
        and type(w) is int
        and type(h) is int
        and 0 < min(w, h)
        and max(w, h) * scale <= 8192
        and 0 < spacing < 10
        and -200 < lo < hi < 200
    ):
        raise ValueError("Invalid orthophoto frame")
    cam = scene.camera
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = Matrix(axes.tolist()).transposed().to_quaternion()
    offset = max(26.0, hi + 2.0)
    cam.location = Vector(corner + 0.5 * spacing * (w * right + h * up) + offset * normal)
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.ortho_scale = spacing * w
    cam.data.clip_start = offset - hi
    cam.data.clip_end = offset - lo
    scene.render.resolution_x = w * scale
    scene.render.resolution_y = h * scale
    # Constant studio light relative to each wall. It is not an estimate
    # of sun angle, illumination or weather at the time of the city flight.
    azimuth = math.atan2(normal[1], normal[0]) - math.radians(36.0)
    a = math.radians(altitude)
    light = Vector((math.cos(azimuth) * math.cos(a), math.sin(azimuth) * math.cos(a), math.sin(a)))
    scene.objects["Sunlight"].rotation_euler = (-light).to_track_quat("-Z", "Y").to_euler()
    sky = scene.world.node_tree.nodes.get("Sky orientation")
    if sky:
        sky.inputs["Rotation"].default_value.z = -azimuth - math.radians(36.0)
    bpy.context.view_layer.update()
    errors = []
    for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]:
        p = Vector(corner + spacing * (w * x * right + h * y * up))
        q = world_to_camera_view(scene, cam, p)
        errors.append(math.hypot(w * (q.x - x), h * (q.y - y)))
    if not all(0.0 <= v <= 0.01 for v in errors):
        raise ValueError(f"Camera moved off its pixel grid: {errors}")
    return [round(e, 8) for e in errors], round(math.degrees(azimuth) % 360, 6)


def fingerprint(folder):
    # Changes to a visit or captions do not change a projection. A new
    # shader, dome or surface texture does, even with an unchanged GLB.
    inputs = sorted(p for p in folder.iterdir() if p.suffix in {".jpg", ".hdr", ".png"})
    inputs.extend(
        Path(__file__).with_name(k)
        for k in ("render_elevations.py", "render_blender.py", "cycles_surfaces.py")
    )
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}


def _reuse(folder, settings, row):
    if not folder:
        return None
    prior = json.loads((folder / "models.json").read_bytes())
    old = prior["models"].get(row["id"])
    if (
        prior["render"] != settings
        or not old
        or old["grid"] != row["grid"]
        or old["block_sha256"] != row["block_sha256"]
    ):
        return None
    filename = row["id"] + ".png"
    data = verified(
        folder, dict(key=filename, sha256=old["sha256"], bytes=(folder / filename).stat().st_size)
    )
    return old, data


def render(args):
    raw = (args.source / "register.json").read_bytes()
    pages = json.loads(raw)
    blocks = {v["key"]: v for v in json.loads((args.geometry / "buildings.json").read_bytes()).values()}
    jobs = {}
    for row in pages["items"]:
        tag = row["id"]
        if not (tag.isascii() and tag.replace("-", "").isalnum()):
            raise ValueError("Expected a local elevation identifier")
        if args.ids and tag not in args.ids:
            continue
        entry = blocks[row["block_key"]]
        if row["block_sha256"] != entry["sha256"]:
            raise ValueError("Building changed since projection")
        jobs.setdefault(entry["key"], []).append(row)
    if not jobs or args.ids and sum(map(len, jobs.values())) != len(args.ids):
        raise ValueError("Missing elevation")
    args.output = args.output.resolve()
    args.materials = args.materials.resolve()
    args.output.mkdir(exist_ok=False, parents=True)
    record = dict(
        register_sha256=sha256(raw).hexdigest(),
        render=dict(
            engine="Blender Cycles",
            version=bpy.app.version_string,
            input_sha256=fingerprint(args.materials),
            device=args.device,
            scale=args.scale,
            samples=args.samples,
            bounces=args.bounces,
            exposure=args.exposure,
            light="relative to facade",
            altitude_deg=args.altitude,
            camera="orthographic",
            domain="building block",
        ),
        models={},
    )
    begin = time.monotonic()
    with TemporaryDirectory(prefix="roadworld-register-") as tmp:
        scene = setup(args)
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"
        mats = Materials(args.materials, tmp)
        for key, batch in jobs.items():
            raw_block = verified(args.geometry, blocks[key])
            rows = []
            for row in batch:
                cached = _reuse(args.reuse, record["render"], row)
                if not cached:
                    rows.append(row)
                    continue
                model, raw = cached
                tag = row["id"]
                (args.output / (tag + ".png")).write_bytes(raw)
                record["models"][tag] = model
                print("Unchanged", tag, flush=True)
            if not rows:
                continue
            objects = []
            for p in primitives(raw_block):
                mesh = mesh_from(p, mats.material(p))
                obj = bpy.data.objects.new(p.label, mesh)
                objects.append(obj)
                scene.collection.objects.link(obj)
            for row in rows:
                tag = row["id"]
                errors, sun = frame(scene, row["grid"], args.scale, args.altitude)
                path = args.output / (tag + ".png")
                scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
                record["models"][tag] = dict(
                    block_sha256=row["block_sha256"],
                    grid=row["grid"],
                    corner_error_px=errors,
                    sha256=sha256(path.read_bytes()).hexdigest(),
                    sun_deg=sun,
                )
                print(
                    "Elevation",
                    tag,
                    row["address"],
                    max(errors),
                    round(time.monotonic() - begin, 2),
                    flush=True,
                )
            for obj in objects:
                mesh = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh)
    target = args.output / "models.json"
    target.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--materials", type=Path, default=Path("materials"))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--reuse", type=Path, help="Read verified matching projections from an earlier run")
    parser.add_argument("--scale", type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument("--device", choices=["CPU", "OPTIX"], default="CPU")
    parser.add_argument("--samples", type=int, default=12)
    parser.set_defaults(width=600, height=400, bounces=3, exposure=0.46, sun=211.0, altitude=36.0)
    args = parser.parse_args()
    if not 0 < args.samples <= 4096:
        parser.error("Choose between 1 and 4096 samples")
    render(args)


if __name__ == "__main__":
    main()
