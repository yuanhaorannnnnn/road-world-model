"""Optional world-space RGB for synthetic, parameterized roads only."""

from dataclasses import replace
import math
from pathlib import Path
from zipfile import ZipFile, BadZipFile

import numpy as np

from ..point_camera import PointCamera
from ..protocol import RequestError, fields
from ..road_design import parameters
from ..scene import file_sha256
from .geometry import Mesh, MAX_TRIANGLES
from .light import Landscape
from .raster import render

STYLES = {"sound": "群岛引桥", "alpine": "雪岭松林", "harbor": "滨水城区"}
SCHEMA = "roadworld.scenery.v1"
DATA = "scenery.npz"
COLOR_SCOPE = "Synthetic scenery is RGB only. Depth, occlusion and scan support use the original surfels."


def selection(choice):
    fields(choice, ("style", "seed"))
    style = choice.get("style")
    seed = choice.get("seed", 17)
    if not isinstance(style, str) or style not in STYLES:
        raise RequestError("请选择列表中的合成环境。")
    if type(seed) is not int or not 0 <= seed <= 999999:
        raise RequestError("环境种子须为 0 至 999999 的整数。")
    return dict(style=style, seed=seed)


def validate(manifest):
    desc = manifest.get("scenery")
    source = manifest["source"]
    if not isinstance(desc, dict) or desc.get("schema") != SCHEMA:
        raise ValueError("missing synthetic scenery description")
    if (
        not isinstance(source, dict)
        or source.get("synthetic") is not True
        or source.get("dataset") != "Parametric roadway"
        or not isinstance(source.get("design"), dict)
        or manifest["rgb"].get("renderer") != "scenery"
        or not isinstance(desc.get("style"), str)
        or desc["style"] not in STYLES
        or desc.get("name") != STYLES[desc["style"]]
        or not isinstance(source.get("sha256"), str)
        or desc.get("geometry_input") != source.get("sha256")
        or type(desc.get("triangles")) is not int
        or not 0 < desc["triangles"] <= MAX_TRIANGLES
        or not {DATA, "poster.jpg", "scenery.glb"} <= manifest["derived_sha256"].keys()
        or desc.get("mesh_sha256") != manifest["derived_sha256"][DATA]
        or desc.get("glb_sha256") != manifest["derived_sha256"]["scenery.glb"]
    ):
        raise ValueError("scenery must be bound to its original synthetic roadway")
    try:
        selection(dict(style=desc["style"], seed=desc["seed"]))
        return parameters(source["design"])
    except (RequestError, KeyError) as exc:
        raise ValueError("invalid synthetic roadway parameters") from exc


def read_mesh(path, manifest):
    validate(manifest)
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if (
                len(entries) != 3
                or {v.filename for v in entries} != {"v.npy", "f.npy", "m.npy"}
                or sum(v.file_size for v in entries) > 72 * 1024**2
            ):
                raise ValueError("invalid landscape arrays")
        with np.load(path, allow_pickle=False) as raw:
            mesh = Mesh(raw["v"], raw["f"], raw["m"]).validate()
        if len(mesh.faces) != manifest["scenery"]["triangles"]:
            raise ValueError("scenery triangle count differs")
        return mesh
    except BadZipFile as e:
        raise ValueError("invalid local scenery file") from e


def attach(package, manifest, options, *, spawn_m):
    """Write a sealed scenery field and its calibrated cover into a new draft."""
    from ..engines import _camera_calibration, REFERENCE_CHASSIS_CLEARANCE_M
    from ..runtime import chase_camera, pose_matrix
    from PIL import Image
    from tools.build_scene import write_json
    from .layout import assemble
    from .gltf import SCENE_NAME, glb

    design = parameters(manifest["source"]["design"])
    style, seed = options["style"], options["seed"]
    mesh = assemble(design, style, seed)
    scene = Landscape.prepare(mesh, design, style)
    manifest["scenery"] = dict(
        schema=SCHEMA,
        style=style,
        seed=seed,
        name=STYLES[style],
        # Record the exact design input. Inferring it from the snapped pose
        # would shift the spawn when this road is copied in Studio.
        spawn_m=spawn_m,
        triangles=len(mesh.faces),
        kit_sha256=file_sha256(Path(__file__).with_name("props.npz")),
        geometry_input=manifest["source"]["sha256"],
    )
    manifest["rgb"].update(renderer="scenery", validity=COLOR_SCOPE)
    with (package / DATA).open("xb") as dst:
        np.savez_compressed(dst, v=mesh.vertices, f=mesh.faces, m=mesh.material)
    manifest["derived_sha256"][DATA] = file_sha256(package / DATA)
    desc = manifest["scenery"]
    desc["mesh_sha256"] = manifest["derived_sha256"][DATA]
    with (package / SCENE_NAME).open("xb") as dest:
        dest.write(glb(scene, desc, desc["mesh_sha256"]))
    desc["glb_sha256"] = manifest["derived_sha256"][SCENE_NAME] = file_sha256(package / SCENE_NAME)
    spawn = manifest["spawn"]
    half = spawn["yaw_rad"] * 0.5
    origin = [spawn["x_m"], spawn["y_m"], spawn["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M]
    ego = pose_matrix(origin, [0.0, 0.0, math.sin(half), math.cos(half)])
    view = chase_camera(ego)
    cfg, _ = _camera_calibration(manifest, package, None, 1152, origin[2] - spawn["recorded_ego_origin_z_m"])
    rgb = render(scene, view, np.asarray(cfg["K"]), cfg["width"], cfg["height"], quality=2)
    with (package / "poster.jpg").open("xb") as dest:
        Image.fromarray(rgb).save(dest, "JPEG", quality=96, subsampling=0)
    manifest["derived_sha256"]["poster.jpg"] = file_sha256(package / "poster.jpg")
    validate(manifest)
    write_json(package / "manifest.json", manifest)


class SceneryCamera(PointCamera):
    def __init__(self, points, calibration, scene):
        super().__init__(points, calibration)
        self.scene = scene

    def draw(self, ego_pose, sample_time_s, *, world_from_camera=None):
        guide = super().draw(ego_pose, sample_time_s, world_from_camera=world_from_camera)
        # Keep the complete depth and alpha contract of the point camera.
        # The landscape depth buffer never leaves the appearance pass.
        rgb = render(self.scene, guide.world_from_camera, self.K, self.width, self.height)
        return replace(guide, rgb=rgb)


def open_camera(package, manifest, config, *, checkpoint=None, task=False):
    if checkpoint is not None:
        raise ValueError("synthetic scenery cannot consume checkpoints")
    design = validate(manifest)
    desc = manifest["scenery"]
    if file_sha256(package / DATA) != manifest["derived_sha256"][DATA]:
        raise ValueError("landscape digest mismatch")
    mesh = read_mesh(package / DATA, manifest)
    scene = Landscape.prepare(mesh, design, desc["style"], gpu=task)
    surface = manifest["lidar"]["surface"]
    return SceneryCamera(package / surface, config, scene), dict(
        backend="roadworld.scenery.cpu.v1",
        asset_format="surfels",
        asset_sha256=manifest["derived_sha256"][surface],
        scenery_sha256=manifest["derived_sha256"][DATA],
        scenery=desc,
        coverage=COLOR_SCOPE,
    )
