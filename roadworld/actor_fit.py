"""Multi-time fitting and held-out evaluation for rigid metric objects."""

from dataclasses import dataclass, replace
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
from PIL import Image

from .actor_splats import METHOD, ObjectModel, initialise, project
from .actor_projection import Colours
from .camera import _rigid_transform
from .protocol import number, choice
from .scene import file_sha256
from .splat_fit import save_json
from .traffic import size, STYLES, _label

CAPTURE = "roadworld.actor-capture.v1"


@dataclass(frozen=True)
class View:
    stamp: str
    sensor: str
    time_s: float
    split: str
    K: np.ndarray
    camera_from_object: np.ndarray
    target: np.ndarray

    def footprint(self, model, shift=0.0):
        pose = self.camera_from_object.copy()
        pose[0, 3] += shift
        return project(model, pose, self.K, self.target.shape[:2])


def load_capture(root, *, budget=6000, seed=17):
    root = Path(root).resolve()
    evidence = {}

    def local(name):
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError("relative file required")
        file = (root / name).resolve()
        if not file.is_relative_to(root) or file.stat().st_size > 128 * 1024 * 1024:
            raise ValueError("invalid object input")
        evidence[name] = file_sha256(file)
        return file

    def read(key, mode):
        with Image.open(local(key), formats=("PNG", "JPEG")) as im:
            if not 16 <= min(im.size) or max(im.size) > 1920:
                raise ValueError("expected cropped instance exposures")
            return np.asarray(im.convert(mode))

    spec = json.loads(local("actor.json").read_text(encoding="utf-8"))
    if spec.get("schema") != CAPTURE:
        raise ValueError("expected roadworld.actor-capture.v1")
    name = _label(spec["name"])
    dims = size(spec["size_m"])
    style = choice(spec["model"], "model", tuple(STYLES))
    geometry = choice(
        spec["geometry"], "geometry", ("authored_surface", "training_lidar", "template", "measured_surface")
    )
    silhouette = choice(
        spec["silhouette"], "silhouette", ("rendered_instance", "instance_mask", "box_constrained_motion")
    )
    with np.load(local(spec["points"]), allow_pickle=False) as d:
        xyz = d["xyz"]
        if len(xyz) > 2_000_000:
            raise ValueError("too many anchors")
        n = d["normals"] if "normals" in d else None
        base = initialise(dims, xyz, n, budget=budget, seed=seed)
    frames = spec["frames"]
    if not 3 <= len(frames) <= 240:
        raise ValueError("choose 3 to 240 views")
    views = []
    pixels = 0
    split_by_id = {}
    split_by_time = {}
    split_by_image = {}
    seen = set()
    for f in frames:
        stamp, sensor = _label(f["capture_id"]), _label(f["camera_id"])
        split = choice(f["split"], "split", ("fit", "check"))
        t = number(f["time_s"], "time_s", -1e10, 1e10)
        if (stamp, sensor) in seen:
            raise ValueError("duplicate exposure")
        seen.add((stamp, sensor))
        image = read(f["rgb"], "RGB")
        mask = read(f["mask"], "L")
        valid = read(f["valid"], "L") > 0 if f.get("valid") else np.ones(mask.shape, bool)
        if mask.shape != image.shape[:2] or valid.shape != mask.shape or not np.any(valid & (mask > 0)):
            raise ValueError("empty or inconsistent silhouette")
        pixels += mask.size
        if pixels > 32_000_000:
            raise ValueError("crop views to the object's visible region")
        image_hash = sha256(image.tobytes()).hexdigest()
        if (
            split_by_id.setdefault(stamp, split) != split
            or split_by_time.setdefault(t, split) != split
            or split_by_image.setdefault(image_hash, split) != split
        ):
            raise ValueError("one time or image contributes to both fit and check")
        cam = _rigid_transform(f["world_from_camera"], "camera")
        obj = _rigid_transform(f["world_from_object"], "object")
        K = np.asarray(f["K"], dtype=np.float64)
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0.0, 0.0, 1.0])
        ):
            raise ValueError("invalid intrinsics")
        target = np.zeros((*mask.shape, 5), np.float32)
        target[:, :, 3] = mask.astype(np.float32) / 255.0
        target[:, :, :3] = image.astype(np.float32) / 255.0 * target[:, :, 3:4]
        target[:, :, 4] = valid
        views.append(View(stamp, sensor, t, split, K, np.linalg.inv(cam) @ obj, target))
    if (
        "check" not in split_by_time.values()
        or list(split_by_time.values()).count("fit") < 2
        or list(split_by_id.values()).count("fit") < 2
    ):
        raise ValueError("need at least two fit times and one held-out time")
    return (
        base,
        views,
        dict(
            name=name,
            model=style,
            geometry=geometry,
            silhouette=silhouette,
            inputs_sha256=evidence,
            point_count=len(xyz),
            schema=CAPTURE,
            track=spec.get("track"),
            source_sha256=spec.get("source_sha256"),
        ),
    )


def fit(base, views, steps, notify=None):
    if not 1 <= steps <= 600:
        raise ValueError("choose 1 to 600 steps")
    train = []
    count = 0
    supported = np.zeros(len(base.xyz), bool)
    for view in views:
        if view.split != "fit":
            continue
        item = view.footprint(base)
        count += item.capacity
        if count > 32_000_000:
            raise ValueError("too many fragments in training views; crop or decimate")
        supported[item.indices[view.target.reshape(-1, 5)[item.pixels, 4] > 0]] = True
        train.append((item, view.target))
    if not supported.any():
        raise ValueError("object has no projection into the selected cameras")
    params = base.rgba.copy()
    mean = np.zeros_like(params)
    second = np.zeros_like(params)
    losses = []
    for i in range(1, steps + 1):
        loss = 0.0
        grad = np.zeros_like(params)
        for projection, target in train:
            value, delta = projection.loss(params, target)
            loss += value
            grad += delta
        grad /= len(train)
        mean = 0.9 * mean + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        step = 0.055 * (0.2 + 0.8 * (1 - i / steps))
        params -= step * (mean / (1 - 0.9**i)) / (np.sqrt(second / (1 - 0.999**i)) + 1.0e-8)
        np.clip(params, 0.0, 1.0, out=params)
        params[:, 3] = params[:, 3].clip(0.002, 0.995)
        if not np.isfinite(params).all():
            raise ValueError("non-finite appearance")
        losses.append(loss / len(train))
        if notify:
            notify(i, steps, losses[-1])
    params[~supported, 3] = 0.0
    return replace(base, rgba=params).validate(), dict(
        loss_before_update=losses,
        steps=steps,
        supported_anchors=int(supported.sum()),
        training_views=len(train),
        capacity=count,
    )


def totals(data):
    n = sum(d["foreground"] for d in data)
    count = sum(d["valid"] for d in data)
    union = sum(d["union"] for d in data)
    return dict(
        foreground=n,
        valid=count,
        foreground_mae=sum(d["foreground_absolute"] for d in data) / (n * 3) if n else None,
        premultiplied_mae=sum(d["absolute"] for d in data) / (count * 3) if count else None,
        silhouette_iou=sum(d["intersection"] for d in data) / union if union else None,
        foreground_missed=sum(d["missed"] for d in data),
        soft_coverage=sum(d["alpha_sum"] for d in data) / n if n else None,
    )


def score(reference, valid, prediction):
    truth = (reference[:, :, 3] >= 0.5) & valid
    mask = (prediction[:, :, 3] >= 0.5) & valid
    delta = np.abs(reference[:, :, :3].astype(np.int32) - prediction[:, :, :3].astype(np.int32))
    return dict(
        valid=int(valid.sum()),
        foreground=int(truth.sum()),
        missed=int((truth & ~mask).sum()),
        intersection=int((truth & mask).sum()),
        union=int((truth | mask).sum()),
        absolute=int(delta[valid].sum()),
        foreground_absolute=int(delta[truth].sum()),
        alpha_sum=float(prediction[:, :, 3][truth].astype(np.float64).sum()),
    )


def audit(arrays):
    valid = arrays["valid"].astype(bool)

    def rgba(key):
        a = arrays[key].astype(np.float32).copy()
        a[:, :, :3] = np.rint(a[:, :, :3].clip(0, 1) * 255)
        return a

    ref = rgba("reference")
    return {
        key: score(ref, valid, rgba(key)) for key in ("before", "fit", "guided", "shifted") if key in arrays
    }


def validate(base, trained, views, out):
    rows = []
    for view in views:
        if view.split != "check":
            continue
        stem = f"check-{len(rows):03d}"
        footprint = view.footprint(trained)
        arrays = dict(
            reference=view.target[:, :, :4],
            valid=view.target[:, :, 4].astype(bool),
            before=footprint.draw(base.rgba),
            fit=footprint.draw(trained.rgba),
            shifted=view.footprint(trained, 0.5).draw(trained.rgba),
            camera_from_object=view.camera_from_object,
            K=view.K,
        )
        arrays["guided"], coverage = trained.guide.apply(
            trained, footprint, view.camera_from_object, view.K, arrays["fit"]
        )
        path = out / (stem + ".npz")
        np.savez_compressed(path, **arrays)

        def matte(arr):
            return arr[:, :, :3] + (1 - arr[:, :, 3:4]) * np.array([0.86, 0.89, 0.93])

        tiles = np.concatenate([matte(arrays[k]) for k in ("reference", "fit", "guided", "shifted")], axis=1)
        Image.fromarray(np.rint(tiles.clip(0, 1) * 255).astype(np.uint8)).save(out / (stem + ".png"))
        rows.append(
            dict(
                time_s=view.time_s,
                capture_id=view.stamp,
                camera_id=view.sensor,
                samples=path.name,
                sha256=file_sha256(path),
                scores=audit(arrays),
                **coverage,
            )
        )
    return rows


def summary(rows):
    return {key: totals([row["scores"][key] for row in rows]) for key in rows[0]["scores"]}


def check_run(path):
    path = Path(path)
    report = json.loads((path / "report.json").read_text())
    if file_sha256(path / "object.npz") != report["sha256"]:
        raise ValueError("different fitted object")
    ObjectModel.read(path / "object.npz")
    for i, row in enumerate(report["checks"]):
        src = path / f"check-{i:03d}.npz"
        if file_sha256(src) != row["sha256"]:
            raise ValueError("optical samples changed")
        with np.load(src, allow_pickle=False) as arrays:
            if audit(arrays) != row["scores"]:
                raise ValueError("stored measurements differ")
    if summary(report["checks"]) != report["summary"]:
        raise ValueError("aggregate differs")
    return report


def train(root, out, *, steps=32, budget=6000, seed=17, notify=None):
    out = Path(out)
    base, views, source = load_capture(root, budget=budget, seed=seed)
    out.mkdir(parents=True, exist_ok=False)
    learned, numbers = fit(base, views, steps, notify)
    learned = replace(learned, guide=Colours.build(views, learned))
    learned.save(out / "object.npz")
    checks = validate(base, learned, views, out)
    report = dict(
        schema=METHOD,
        source=source,
        training=numbers,
        size_m=learned.size.tolist(),
        gaussians=len(learned.xyz),
        seed=seed,
        budget=budget,
        sha256=file_sha256(out / "object.npz"),
        checks=checks,
        summary=summary(checks),
        reference="premultiplied uint8 RGB; alpha>=0.5 for mask only",
        control="camera-space x +0.5 m",
        limitations=[
            "fixed_local_support",
            "view_independent_gaussian_with_separate_rgb_projection",
            "rigid_transform_from_external_pose",
            "same_collection_holdout",
            "visual_only",
            "no_change_to_depth_or_colliders",
        ],
    )
    save_json(out / "report.json", report)
    return check_run(out)
