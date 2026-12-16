"""Versioned local build pipeline shared by Studio and the command line."""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from .capture_bundle import unpack
from .photographs import inspect_source
from .point_import import construct, specification
from .protocol import RequestError, fields
from .scene import file_sha256
from .splat_fit import DIRECT_METHOD, save_json


def capture_settings(options, digest, synthetic):
    fields(options, ("id", "title", "spawn_m", "radius_m", "follow_route", "width"))
    settings = options.copy()
    width = settings.pop("width", 640)
    return specification({**settings, "input_sha256": digest, "synthetic": synthetic}), width


def inspect_capture(path, out):
    """Only the work directory retains input images, never the world package."""
    capture = unpack(path, out / "input")
    from .point_import import point_input

    data = point_input((out / "input" / "road.npz").read_bytes())
    points = data["points"]
    ids = np.random.default_rng(0).choice(len(points), min(140_000, len(points)), replace=False)
    cloud = np.empty((len(ids), 6), dtype="<f4")
    cloud[:, :3] = points[ids]
    cloud[:, 3:] = data["rgb"][ids] / 255.0 if "rgb" in data else [0.43, 0.74, 0.96]
    (out / "survey.f32").write_bytes(cloud.tobytes())
    digest = file_sha256(path)
    result = dict(schema="roadworld.capture-inspection.v1", sha256=digest, **capture.summary())
    save_json(out / "inspection.json", result)
    save_json(out / "frames.json", dict(fit=capture.train, check=capture.checks))
    return result


def _image(path, array):
    image = Image.fromarray(array)
    image.save(path, quality=91, subsampling=0)
    return file_sha256(path)


def capture_preview(root, frame):
    """Show only a masked rectified photograph; never serve a file named by a client."""
    from tools.build_appearance import read_view, rectify

    meta = json.loads((root / "frames.json").read_bytes())
    if frame not in meta["fit"] and frame not in meta["check"]:
        raise RequestError("找不到这个视图。", 404)
    records = {**meta["fit"], **meta["check"]}
    paths, camera = read_view(root / "input", {}, frame, {}, dict(frames=records))
    rgb, layers, _ = rectify(paths, camera, min(720, camera["size"][0]))
    rgb[layers == 0] = [27, 36, 53]
    from io import BytesIO

    raw = BytesIO()
    Image.fromarray(rgb).save(raw, "JPEG", quality=90)
    return raw.getvalue()


def _present_photo_checks(report, views, out):
    """Extract a matched view from the existing lossless CPU verification grid."""
    from .appearance import STATIC

    results = []
    for index, row in enumerate(report["rows"]):
        grid = row["atlas"]
        path = views / (grid["sha256"] + ".png")
        if file_sha256(path) != grid["sha256"]:
            raise ValueError("reference pixels changed")
        h, w = grid["height"], grid["width"]
        with Image.open(path) as image:
            pixels = np.asarray(image)
        flags = pixels[h : 2 * h, w:]
        static = flags[:, :, 2] == STATIC
        common = (flags[:, :, 0] & 1) != 0
        if (
            int(static.sum()) != row["static"]
            or int(common.sum()) != row["common"]
            or (common & ~static).any()
        ):
            raise ValueError("reference masks and verification differ")
        images = {}
        sums = {}
        for key, tile in (
            ("reference", pixels[:h, :w]),
            ("texture", pixels[:h, w:]),
            ("points", pixels[h : 2 * h, :w]),
        ):
            images[key] = _image(out / f"{index}-{key}.jpg", tile)
            if key != "reference":
                diff = np.abs(tile.astype(np.int16) - pixels[:h, :w])
                sums[key] = dict(static=int(diff[static].sum()), common=int(diff[common].sum()))
        results.append(
            dict(
                frame=row["frame"],
                camera=row["camera_id"],
                images=images,
                static=row["static"],
                common=row["common"],
                scores=dict(points=row["static_before"], texture=row["static_after"]),
                rgb_abs_sum=sums,
            )
        )
    return results


def bake_capture(root, options, notify=lambda *args: None):
    from tools.build_appearance import build
    from tools.verify_appearance import verify
    from .capture_bundle import Capture
    from .point_import import point_input

    meta = json.loads((root / "inspection.json").read_bytes())
    frames = json.loads((root / "frames.json").read_bytes())
    source = root / "input"
    data = (source / "road.npz").read_bytes()
    if sha256(data).hexdigest() != meta["road_sha256"]:
        raise ValueError("survey changed after preflight")
    spec, width = capture_settings(options, meta["road_sha256"], meta["synthetic"])
    capture = Capture(
        frames["fit"],
        frames["check"],
        meta["cameras"],
        meta["road_sha256"],
        meta["points"],
        point_input(data)["route"],
        meta["synthetic"],
        meta["pixels"],
    )
    capture.resize(width)
    key = spec["id"]
    package = root / "worlds" / key
    notify("road", 0, 1)
    summary = construct(package, spec, data)
    version = file_sha256(package / "manifest.json")
    save_json(root / "survey.json", capture.rig(key, version))
    save_json(root / "checks.json", capture.rig(key, version, checks=True))
    notify("road", 1, 1)
    notify("photos", 0, len(capture.train))
    build(
        package,
        root / "appearance",
        source,
        list(capture.train),
        width,
        rig_path=root / "survey.json",
        context_path=source / "road.npz",
        progress=lambda n: notify("photos", n, len(capture.train)),
    )
    directory = root / "appearance" / version
    _, info = inspect_source(package, directory)
    comparisons = []
    if capture.checks:
        notify("check", 0, len(capture.checks))
        views = root / "checks"
        checks = verify(
            package,
            root / "appearance",
            source,
            list(capture.checks),
            rig_path=root / "checks.json",
            view_dir=views,
            progress=lambda n: notify("check", n, len(capture.checks)),
        )
        save_json(root / "photo-report.json", checks)
        comparisons = _present_photo_checks(checks, views, root)
    result = dict(
        schema="roadworld.capture-build.v1",
        input_sha256=meta["sha256"],
        settings=spec,
        world=key,
        title=spec["title"],
        version=version,
        renderer="projective",
        survey=summary,
        source=info,
        comparison=paired_summary(comparisons),
        checks=len(comparisons),
    )
    save_json(root / "capture.json", result)
    return result


def paired_summary(comparisons):
    """Pool absolute RGB errors for all static pixels, the common set and its complement."""
    roles = tuple(comparisons[0]["scores"]) if comparisons else ()
    counts = {k: sum(v[k] for v in comparisons) for k in ("static", "common")}
    sums = {k: {role: sum(v["rgb_abs_sum"][role][k] for v in comparisons) for role in roles} for k in counts}
    counts["other"] = counts["static"] - counts["common"]
    sums["other"] = {role: sums["static"][role] - sums["common"][role] for role in roles}
    domains = {}
    for k, count in counts.items():
        if count < 0 or any(not 0 <= s <= 3 * count * 255 for s in sums[k].values()):
            raise ValueError("invalid sample counts or reference errors")
        means = {role: s / (3 * count) if count else None for role, s in sums[k].items()}
        domains[k] = dict(pixels=count, mae=means)
    return dict(common=counts["common"], views=comparisons, mae=domains["common"]["mae"], domains=domains)


def fit_checks(package, appearance, fit, root, notify=lambda *args: None):
    from tools.verify_reconstruction import verify

    rig = root / "checks.json"
    if not rig.is_file() or not json.loads(rig.read_bytes())["frames"]:
        return []
    out = fit / "checks"
    report = verify(package, appearance, fit, root / "input", out, rig_path=rig, notify=notify)
    results = []
    for i, row in enumerate(report["views"]):
        with np.load(out / f"{i:04d}.npz", allow_pickle=False) as data:
            images = {
                role: _image(fit / f"{i}-{role}.jpg", data[role])
                for role in ("reference", "points", "texture", "gaussian", "layered", "shifted")
            }
            # Exact applicability map. Red is interpolation, blue is learned RGB.
            # Green marks covered guide projections. Dynamic pixels are charcoal.
            overlay = np.zeros_like(data["reference"])
            overlay[:, :, 0] = data["fill"]
            overlay[:, :, 1] = np.isin(data["texture_source"], [2, 3, 5, 7, 8]).astype(np.uint8) * 160
            overlay[:, :, 2] = data["blend"]
            overlay[data["mask"] == 0] = [27, 36, 53]
            images["support"] = _image(fit / f"{i}-support.jpg", overlay)
        results.append(
            dict(
                frame=row["frame"],
                camera=row["camera"],
                images=images,
                common=row["common"],
                static=row["static"],
                scores={k: v["common"]["mae"] for k, v in row["scores"].items() if "common" in v},
                all_static={k: v["static"]["mae"] for k, v in row["scores"].items()},
                rgb_abs_sum={
                    k: {s: v[s]["abs_sum"] for s in ("static", "common")}
                    for k, v in row["scores"].items()
                    if "common" in v
                },
            )
        )
    return results


def assemble_fit(
    package, appearance, fit, key, title, *, capture=None, notify=lambda *args: None, attach_review=False
):
    """A fitted child pins the guide. Standalone fits only need the PLY and LDR sky."""
    from tools.bind_gaussian import bind

    checks = fit_checks(package, appearance, fit, capture, notify) if capture else []
    if attach_review and not checks:
        raise ValueError("no held-out views available for review")
    notify("bind", 0, 1)
    out = fit / "worlds" / key
    report = json.loads((fit / "fit.json").read_bytes())
    if file_sha256(appearance / report["source"]["version"] / "index.json") != report["source"]["appearance"]:
        raise ValueError("calibrated observations have changed")
    manifest = bind(
        package, fit / "background.pt", fit / "binding.json", out, key, title, fit=fit / "fit.json"
    )
    direct = report["method"] == DIRECT_METHOD
    model = fit / "background.pt"
    if direct:
        manifest["rgb"].pop("checkpoint")
        manifest["rgb"]["runtime"] = "portable"
    else:
        target = out / model.name
        try:
            target.hardlink_to(model)
        except OSError:
            shutil.copyfile(model, target)
        if file_sha256(target) != report["checkpoint_sha256"]:
            raise ValueError("copy differs from trained checkpoint")
        model = target
        manifest["rgb"]["checkpoint"] = model.name
    preview = None
    if not checks:
        preview = survey_comparison(package, appearance, fit, fitted=True, direct=direct)
    write_splats(model, manifest, out)
    if attach_review:
        from .review_plates import review

        review(out, manifest, fit / "checks", replay_cpu=False)
    shutil.copyfile(fit / "0-layered.jpg", out / "poster.jpg")
    manifest["derived_sha256"]["poster.jpg"] = file_sha256(out / "poster.jpg")
    save_json(out / "manifest.json", manifest)
    version = file_sha256(out / "manifest.json")
    result = dict(
        schema="roadworld.fitted-world.v1",
        world=key,
        title=title,
        version=version,
        renderer="layered",
        source=report["source"],
        method=report["method"],
        visual_runtime="gsplat" if direct else "streetcrafter",
        attached_review=attach_review,
        primitives=report["primitives"],
        recipe=report["recipe"],
        segment=report["segment"],
        checkpoint_sha256=report["checkpoint_sha256"],
        comparison=paired_summary(checks),
        checks=len(checks),
    )
    if preview is not None:
        result["preview"] = preview
    save_json(fit / "candidate.json", result)
    notify("bind", 1, 1)
    return result


def write_splats(model, manifest, out):
    """Produce a single set of full precision PLY assets for CPU and WebGL."""
    from tools.build_preview import export_scene
    from tempfile import TemporaryDirectory

    with np.load(out / manifest["contact"]["mesh"], allow_pickle=False) as archive:
        vertices = archive["vertices"]
    with TemporaryDirectory(dir=out) as temp:
        scene = Path(temp)
        count = export_scene(model, np.eye(4), vertices, scene, "street_crafter")
        assets = {}
        for item in sorted(scene.iterdir()):
            name = "splat-" + item.name
            if (out / name).exists():
                raise ValueError("the source already contains visual layers")
            assets[item.name] = name
            manifest["derived_sha256"][name] = file_sha256(item)
            item.rename(out / name)
    if (
        file_sha256(model) != manifest["rgb"]["checkpoint_sha256"]
        or count != manifest["gaussian_binding"]["background_count"]
    ):
        raise ValueError("model changed during export")
    manifest["splat_preview"] = dict(
        assets=assets, splats=count, bounds=[vertices.min(0).tolist(), vertices.max(0).tolist()]
    )


def survey_comparison(package, appearance, folder, *, fitted=False, direct=False):
    """A preview at a training camera, explicitly excluded from held-out results."""
    from .appearance import ProjectiveCamera
    from .gaussian import fit_camera_factory
    from .layered_camera import blend_rgb
    from .photographs import exposure

    manifest = json.loads((package / "manifest.json").read_bytes())
    directory = appearance / file_sha256(package / "manifest.json")
    inputs = json.loads((directory / "index.json").read_bytes())
    views = inputs["views"]
    index = next((i for i, v in enumerate(views) if v.get("static_fraction", 0) > 0), 0)
    config = dict(
        width=inputs["width"], height=views[index]["height"], K=views[index]["K"], ego_from_camera=np.eye(4)
    )
    photo = ProjectiveCamera(package, manifest, config, directory)
    ref, mask, _, _ = exposure(photo, index, inputs["width"])
    pose = photo.poses[index]
    texture = photo.draw(pose, 0.0)
    rows = {"reference": ref, "texture": texture.rgb, "points": photo.base.draw(pose, 0.0).rgb}
    if fitted:
        camera = fit_camera_factory(folder / "background.pt", direct=direct)(config)
        result = camera.draw(pose, 0.0)
        rgb, blend, fill = blend_rgb(texture.rgb, texture.ray_source, result.rgb, result.alpha)
        rows.update(
            gaussian=result.rgb,
            layered=rgb,
            support=np.stack(
                (fill, np.isin(texture.ray_source, [2, 3, 5, 7, 8]).astype(np.uint8) * 160, blend), axis=2
            ),
        )
    images = {key: _image(folder / f"0-{key}.jpg", value) for key, value in rows.items()}
    return dict(frame=views[index]["frame"], camera=photo.groups[index], images=images, preview_only=True)
