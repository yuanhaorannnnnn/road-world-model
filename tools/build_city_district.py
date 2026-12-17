"""Build one immutable district from local, registered geospatial inputs."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roadworld.district import package
from roadworld.district.geometry import primitives
from roadworld.scene import RoadSurface, file_sha256
from roadworld.worlds import read_package
from tools.city_compiler.geometry import add_survey, chunks, glb, jpeg, obj_meshes, pages
from tools.city_compiler.inputs import Context, validate_plan
from tools.city_compiler.overview import Overview
from tools.city_compiler.models import buildings, instances, rails
from tools.city_compiler.surfaces import SURFACES, Ortho, Survey, contact


def write_json(path, doc):
    path.write_text(
        json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8"
    )


class Writer:
    def __init__(self, root):
        self.root = root
        self.count = self.size = 0

    def asset(self, key, raw, parts=None):
        if not package.ASSET.fullmatch(key) or len(raw) > 64 * 1024**2:
            raise ValueError(f"invalid/oversize asset {key}, reduce chunk_m")
        path = self.root / "city" / key
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(raw)
        row = dict(key=key, sha256=sha256(raw).hexdigest(), bytes=len(raw))
        if parts:
            row.update(
                vertices=sum(len(p.xyz) for p in parts),
                faces=sum(len(p.indices) for p in parts),
                materials=sorted({p.label for p in parts}),
                bounds=[
                    np.min([p.xyz.min(0) for p in parts], 0).tolist(),
                    np.max([p.xyz.max(0) for p in parts], 0).tolist(),
                ],
            )
        self.count += 1
        self.size += len(raw)
        return row

    def model(self, key, parts):
        raw = glb(parts)
        return self.asset(key, raw, primitives(raw))


def tracks(ctx, writer):
    """Kinematic previews, not PhysX recordings or takeover certificates."""
    result = {}

    def add(name, columns, arrays):
        data = np.column_stack(arrays).astype("<f4")
        result[name] = dict(
            writer.asset(f"tracks/{name}.bin", data.tobytes()), rows=len(data), columns=columns.split()
        )

    add("guide", "survey station x y z yaw", [ctx.s, ctx.s, ctx.xyz, ctx.yaw])
    for name in ("traverse", "approach", "early_brake"):
        s = ctx.s if name == "traverse" else ctx.s[:101]
        speed = np.full(len(s), 8.0)
        if name == "early_brake":
            speed = np.minimum(speed, np.sqrt(1 + 3 * (s[-1] - s)))
        seconds = np.r_[0, (2 * np.diff(s) / (speed[1:] + speed[:-1])).cumsum()]
        zero = np.zeros(len(s))

        def pose(station):
            half = np.interp(station, ctx.s, ctx.yaw) * 0.5
            return [ctx.at(station), zero, zero, np.sin(half), np.cos(half)]

        fields = "seconds station x y z qx qy qz qw speed steer throttle brake"
        arrays = [seconds, s, *pose(s), speed, zero, zero, (speed < 8) * 0.3]
        if name != "traverse":
            ahead = np.minimum(ctx.length, s + 12 + seconds * 3)
            fields += " ox oy oz oqx oqy oqz oqw gap offset"
            arrays.extend([*pose(ahead), ahead - s, zero])
        add(name, fields, arrays)
    return result


def catalogue(ctx, writer, survey, ortho, mesh, materials):
    overview = Overview(ctx)
    overview.add(mesh)
    pyramid = dict(schema="roadworld.survey-pyramid.v1", nodes={}, roots=[])
    layers = dict(ground=[], buildings=[], details=[])

    def foreground(part):
        key = f"buildings/b{len(layers['buildings'])}.glb"
        layers["buildings"].append(writer.model(key, [part]))

    for path in ctx.paths(ctx.inputs.get("obj_tiles", [])):
        for part in obj_meshes(path, ctx):
            overview.add(part)
            for page in pages(part):
                # Capture is deliberately invisible below DISTRICT[0] in both
                # sensor renderers. Supply the near field separately and cut
                # the surveyed pavement out of the photogrammetric ground.
                add_survey(pyramid, page, writer, ctx.width)
                for chunk in chunks(page, ctx.width):
                    centres = chunk.xyz[chunk.faces].mean(1)
                    z, _ = ctx.surface.heights(centres[:, :2])
                    keep = ~np.isfinite(z) | (centres[:, 2] > z + 0.25)
                    if keep.any():
                        foreground(replace(chunk.subset(keep), label="Photogrammetry"))
    captured = bool(pyramid["roots"])
    for part in buildings(ctx, survey):
        overview.add(part)
        if not captured:
            add_survey(pyramid, replace(part, label="Capture"), writer, ctx.width)
        for chunk in chunks(part, ctx.width):
            foreground(chunk)
    if ctx.full and not pyramid["roots"]:
        raise ValueError("empty full survey")
    for rail in rails(ctx, survey):
        for part in chunks(rail, ctx.width):
            layers["details"].append(writer.model(f"details/t{len(layers['details'])}.glb", [part]))
    ground_only = not pyramid["roots"]
    for i, (label, tint, _) in enumerate(SURFACES.values()):
        if not (materials == i).any():
            continue
        layer = mesh.subset(materials == i)
        layer.label, layer.color = label, tint
        for part in chunks(layer, ctx.width):
            if ortho.info:
                lo, hi = part.xyz[:, :2].min(0), part.xyz[:, :2].max(0)
                size = np.clip(np.ceil((hi - lo) * ortho.scale), 2, 4096).astype(int)
                part.uv = (part.xyz[:, :2] - lo) / (hi - lo)
                part.uv[:, 1] = 1 - part.uv[:, 1]
                rgb = np.empty((size[1], size[0], 3), np.uint8)
                x = np.linspace(lo[0], hi[0], size[0])
                y = np.linspace(hi[1], lo[1], size[1])
                for j in range(0, len(y), 128):
                    xx, yy = np.meshgrid(x, y[j : j + 128])
                    rgb[j : j + 128] = ortho.sample(np.c_[xx.ravel(), yy.ravel()]).reshape(*xx.shape, 3)
                part.photo, part.color = jpeg(Image.fromarray(rgb)), (1.0, 1.0, 1.0)
            layers["ground"].append(writer.model(f"ground/g{len(layers['ground'])}.glb", [part]))
            if ground_only or (ortho.info and not captured):
                add_survey(pyramid, replace(part, label="Aerial"), writer, ctx.width)
    families, objects = instances(ctx, survey, writer)
    cover, size = overview.render()
    (writer.root / "poster.jpg").write_bytes(cover)
    plates = dict(
        cover=dict(writer.asset("plates/cover.jpg", cover), name=ctx.plan["title"], station=0.0, size=size)
    )
    sky = np.linspace([66, 113, 165], [219, 232, 241], 256).astype("u1")
    dome = jpeg(Image.fromarray(np.repeat(sky[:, None], 512, axis=1)))
    textures = dict(dome=writer.asset("textures/dome.jpg", dome))
    names = ctx.plan["chapters"]
    edges = np.linspace(0, ctx.length, len(names) + 1).tolist()
    return dict(
        schema=package.SCHEMA,
        id=ctx.plan["id"],
        origin=ctx.origin.tolist(),
        layers=layers,
        light=dict(azimuth_from_east_deg=135.0, altitude_deg=43.0),
        trees=families,
        instances=objects,
        survey=pyramid,
        tracks=tracks(ctx, writer),
        textures=textures,
        plates=plates,
        chapters=[
            dict(name=n, from_m=a, to_m=b, focus_m=(a + b) / 2) for n, a, b in zip(names, edges, edges[1:])
        ],
        experiment=dict(kind="kinematic-preview", physics_recorded=False),
    )


def assemble(ctx, root):
    p = ctx.plan
    writer = Writer(root)
    ortho = Ortho(ctx)
    try:
        survey = Survey(ctx, ortho)
        mesh, materials, contact_meta = contact(ctx, survey, root)
        ctx.surface = surface = RoadSurface(root / "coverage.npz")
        heights, _ = surface.heights(ctx.xyz[:, :2])
        if not np.isfinite(heights).all():
            raise ValueError("route leaves contact coverage")
        ctx.xyz[:, 2] = heights
        lidar = survey.save(root, mesh)
        doc = catalogue(ctx, writer, survey, ortho, mesh, materials)
    finally:
        ortho.close()
    entry = float(p.get("entry_m", min(5.0, ctx.length / 2)))
    x, y, _ = ctx.at([entry])[0].tolist()
    z = surface.height_at(x, y)
    if z is None:
        raise ValueError("unsupported entry station")
    camera = dict(
        id="front",
        width=1280,
        height=720,
        K=[[906.0, 0.0, 640.0], [0.0, 906.0, 360.0], [0.0, 0.0, 1.0]],
        ego_from_camera=[
            [0.0, 0.0, 1.0, 1.24],
            [-1.0, 0.0, 0.0, 0.27],
            [0.0, -1.0, 0.0, 1.63],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    write_json(
        root / "calibration.json",
        dict(
            cameras=[camera],
            world_from_gaussian=np.eye(4).tolist(),
            virtual=True,
            frame_timestamp_s=[0.0],
            route_xyz_m=ctx.xyz.tolist(),
            survey_station_m=ctx.s.tolist(),
            source_origin_m=ctx.origin.tolist(),
        ),
    )
    write_json(
        root / "provenance.json",
        dict(
            plan=p,
            inputs=ctx.files,
            credit=p["credit"],
            license=p["license"],
            lidar=survey.source,
            profile=p.get("profile", "fixture"),
            traffic_convention=p["traffic_convention"],
            contact="terrain IDW or alignment height + class offsets",
            tracks="kinematic previews only",
        ),
    )
    derived = {f.name: file_sha256(f) for f in sorted(root.iterdir()) if f.is_file()}
    meta = dict(
        schema=package.SCHEMA,
        label=p["credit"],
        survey_length_m=ctx.length,
        entry_m=entry,
        chapters=p["chapters"],
        asset_count=writer.count,
        asset_bytes=writer.size,
    )
    manifest = dict(
        schema_version=1,
        id=p["id"],
        title=p["title"],
        unit="m",
        handedness="right",
        traffic_convention=p["traffic_convention"],
        default_path="route",
        calibration="calibration.json",
        route_length_m=ctx.length,
        contact=contact_meta,
        lidar=lidar,
        district=meta,
        derived_sha256=derived,
        spawn=dict(
            source_frame=0,
            x_m=x,
            y_m=y,
            road_z_m=z,
            recorded_ego_origin_z_m=z,
            yaw_rad=float(np.interp(entry, ctx.s, ctx.yaw)),
            source_station_m=entry,
        ),
        rgb=dict(renderer="district", source_camera_id="front", colors=True),
        source=dict(
            dataset=p["credit"],
            source_id=p["id"],
            synthetic=False,
            sha256=derived["provenance.json"],
            profile=p.get("profile", "fixture"),
        ),
    )
    doc.update(
        meta=meta,
        bindings=package.linked_inputs(manifest),
        proof=dict(source_inventory_sha256=derived["provenance.json"]),
    )
    write_json(root / "district.json", doc)
    derived["district.json"] = file_sha256(root / "district.json")
    package.validate(manifest)
    write_json(root / "manifest.json", manifest)
    read_package(root, None)
    return meta


def build(plan_path, out, data_root=None):
    path = Path(plan_path)
    ctx = Context(json.loads(path.read_bytes()), data_root or path.parent)
    dest = Path(out)
    if dest.exists() and (dest.is_symlink() or not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("output must be new or empty")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".building-") as temp:
        meta = assemble(ctx, Path(temp))
        Path(temp).rename(dest)
    return meta


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, nargs="?")
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--data-root", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--validate-plan", action="store_true")
    args = cli.parse_args()
    path = args.plan or args.path
    if not path or not (args.out or args.validate_plan):
        cli.error("provide --plan and --out or --validate-plan")
    try:
        if args.validate_plan:
            print(validate_plan(json.loads(path.read_bytes()))["id"])
        else:
            print(json.dumps(build(path, args.out, args.data_root)))
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
