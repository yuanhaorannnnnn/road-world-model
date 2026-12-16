"""Prepare per-time instance crops in an explicitly selected, local labelled recording.

Only vehicle-frame, uncoloured point samples from fit times are used.
The intersection of projected hulls with a dynamic mask is a proxy; never
substitute its scores for externally segmented foreground or novel geometry.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from math import cos, sin, remainder, tau
from pathlib import Path
import json
import re
import numpy as np
import cv2
from PIL import Image
from plyfile import PlyData

from roadworld.actor_fit import CAPTURE
from roadworld.future_inputs import digest
from roadworld.scene import file_sha256
from roadworld.splat_fit import save_json
from tools.measure_lanes import converted_camera

CORNERS = np.array(list(product([-0.5, 0.5], repeat=3)))


def surface(root, track, frames, hashes):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", track):
        raise ValueError("nonportable track name")
    pieces = []
    for f in frames:
        path = root / "lidar" / "actor" / track / f"{f:06d}.ply"
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError("point source out of scope")
        vertex = PlyData.read(path)["vertex"]
        xyz = np.column_stack([vertex[a] for a in "xyz"])
        if len(xyz) and np.isfinite(xyz).all():
            hashes[str(path.relative_to(root))] = file_sha256(path)
            pieces.append(xyz)
    return np.concatenate(pieces, axis=0).astype(np.float32) if pieces else None


def at_time(rows, f, delta):
    g = f + (1 if delta >= 0 else -1)
    if f not in rows:
        return
    if delta == 0:
        g = f
    if g not in rows:
        return
    a, b = rows[f], rows[g]
    t = delta / (b["time_s"] - a["time_s"]) if delta else 0
    if not 0 <= t <= 1:
        return
    x, y = a["pose"], b["pose"]
    yaw = x["yaw_rad"] + t * remainder(y["yaw_rad"] - x["yaw_rad"], tau)
    matrix = np.eye(4)
    matrix[:2, :2] = [[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]]
    matrix[:3, 3] = [
        x["x_m"] * (1 - t) + y["x_m"] * t,
        x["y_m"] * (1 - t) + y["y_m"] * t,
        a["centre_z_m"] * (1 - t) + b["centre_z_m"] * t,
    ]
    return matrix


def optical(cam, points):
    return points @ cam[:3, :3].T + cam[:3, 3]


def hull(xyz, K):
    uv = xyz @ K.T
    return cv2.convexHull((uv[:, :2] / uv[:, 2:]).astype(np.float32))[:, 0]


def crop(rgb, dynamic, lens, active, xyz, obstacles, maximum=160):
    K = np.array(lens["K"])
    image_w, image_h = lens["size"]
    points = optical(active["camera_from_object"], xyz)
    points = points[points[:, 2] > 0.05]
    if len(points) < 3:
        return "unprojectable"
    mask_box = active["polygon"]
    lo = mask_box.min(0)
    hi = mask_box.max(0)
    border = (hi - lo) * 0.12
    a, b = np.maximum(0, np.floor(lo - border))
    c, d = np.minimum([image_w, image_h], np.ceil(hi + border))
    ratio = min(1.0, maximum / max(1.0, c - a, d - b))
    w, h = round((c - a) * ratio), round((d - b) * ratio)
    if min(w, h) < 16:
        return "crop_too_small"
    transform = np.array(
        [[w / (c - a), 0, -a * w / (c - a)], [0, h / (d - b), -b * h / (d - b)], [0, 0, 1.0]]
    )
    local = transform @ K
    k = local.copy()
    k[:2, 2] -= 0.5
    u, v = cv2.initUndistortRectifyMap(
        K, np.array(lens["distortion_k1_k2_p1_p2_k3"]), None, k, (w, h), cv2.CV_32FC1
    )
    colors = cv2.remap(rgb, u, v, cv2.INTER_LINEAR)
    valid = ((u >= 0) & (u < image_w - 1) & (v >= 0) & (v < image_h - 1)).astype(np.uint8) * 255

    def polygon(mask, x, color):
        xy = x @ transform[:2, :2].T + transform[:2, 2] - 0.5
        cv2.fillConvexPoly(mask, np.rint(xy).astype(np.int32), color)

    visible = np.zeros((h, w), np.uint8)
    polygon(visible, mask_box, 255)
    silhouette = np.zeros_like(visible)
    polygon(silhouette, hull(points, K), 255)
    for other in obstacles:
        if other["depth"] < active["depth"]:
            polygon(valid, other["polygon"], 0)
    union = cv2.remap(dynamic, u, v, cv2.INTER_NEAREST)
    mask = (union > 0) & (visible > 0) & (silhouette > 0)
    if (mask & (valid > 0)).sum() < 64:
        return "insufficient_foreground"
    return colors, mask.astype(np.uint8) * 255, valid, local.tolist()


def prepare(root, road, layer, out, cameras=(0, 1, 2)):
    cv2.setNumThreads(1)
    root = root.resolve()
    manifest = json.loads((road / "manifest.json").read_text())
    scene, review, data = (
        json.loads((layer / (k + ".json")).read_text()) for k in ("scene", "review", "tracks")
    )
    version = file_sha256(road / "manifest.json")
    if not all(
        record["version"] == version and record["world"] == manifest["id"] for record in (scene, review, data)
    ):
        raise ValueError("different road version")
    if digest(data) != review["track_sha256"] or digest(scene["traffic"]) != review["traffic_sha256"]:
        raise ValueError("track audit no longer matches its source")
    out.mkdir(parents=True, exist_ok=False)
    rows = defaultdict(dict)
    for r in data["samples"]:
        rows[r["track"]][r["frame"]] = r
    items = {}
    batches = set()
    for spec in scene["traffic"]["actors"]:
        key = spec["source"]["track"]
        meta = next(m for m in review["tracks"] if m["track"] == key and m["decision"] == "selected")
        frames = meta["input_frames"][::2]
        fit = [k for k in frames if k % 3 != 2]
        dims = np.median([rows[key][k]["size_m"] for k in fit], axis=0)
        inputs = {}
        xyz = surface(root, key, fit, inputs)
        log = dict(
            track=key,
            id=spec["id"],
            size_m=dims.tolist(),
            fit_frames=fit,
            measurements=inputs,
            points=0 if xyz is None else len(xyz),
            views=[],
            skipped=[],
        )
        items[key] = dict(log=log, style=spec["model"], points=xyz, frames=frames)
        if xyz is None:
            log["decision"] = "no_actor_returns"
            continue
        folder = out / str(spec["id"])
        folder.mkdir()
        np.savez_compressed(folder / "points.npz", xyz=xyz)
        batches.update(frames)
    provenance = {}
    for frame in sorted(batches):
        for camera in cameras:
            file, lens = converted_camera(root, manifest, frame, provenance, sensor=camera)
            delta = lens["camera_minus_frame_s"]
            lens_from_world = np.linalg.inv(lens["world_from_camera"])
            obstacles = {}
            for key, samples in rows.items():
                pose = at_time(samples, frame, delta)
                if pose is None:
                    continue
                transform = lens_from_world @ pose
                bound = optical(transform, CORNERS * np.asarray(samples[frame]["size_m"]))
                if bound[:, 2].min() <= 0.05:
                    continue
                polygon = hull(bound, np.array(lens["K"]))
                w, h = lens["size"]
                if (polygon.max(0) < 0).any() or (polygon.min(0) > [w, h]).any():
                    continue
                obstacles[key] = dict(
                    polygon=polygon, depth=float(transform[2, 3]), camera_from_object=transform, pose=pose
                )
            colors = None
            for key, group in items.items():
                log = group["log"]
                if group["points"] is None or frame not in group["frames"]:
                    continue
                sample = dict(frame=frame, camera=camera)
                if key not in obstacles:
                    log["skipped"].append(dict(**sample, reason="outside_or_no_interpolation"))
                    continue
                if colors is None:
                    mask = root / "dynamic_mask" / file.name
                    provenance[str(file.relative_to(root))] = file_sha256(file)
                    provenance[str(mask.relative_to(root))] = file_sha256(mask)
                    with Image.open(file) as im:
                        colors = np.asarray(im.convert("RGB"))
                    with Image.open(mask) as im:
                        dynamic = np.asarray(im.convert("L"))
                    if list(colors.shape[:2][::-1]) != lens["size"] or dynamic.shape != colors.shape[:2]:
                        raise ValueError("inconsistent camera masks")
                result = crop(colors, dynamic, lens, obstacles[key], group["points"], obstacles.values())
                if isinstance(result, str):
                    log["skipped"].append(dict(**sample, reason=result))
                    continue
                rgb, proxy, valid, k = result
                start = f"{frame:06d}-{camera}"
                folder = out / str(log["id"])
                for arr, tag in ((rgb, "rgb"), (proxy, "mask"), (valid, "valid")):
                    Image.fromarray(arr).save(folder / (start + "-" + tag + ".png"))
                log["views"].append(
                    dict(
                        capture_id=str(frame),
                        camera_id=str(camera),
                        time_s=rows[key][frame]["time_s"] + delta,
                        split="check" if frame % 3 == 2 else "fit",
                        rgb=start + "-rgb.png",
                        mask=start + "-mask.png",
                        valid=start + "-valid.png",
                        K=k,
                        world_from_object=obstacles[key]["pose"].tolist(),
                        world_from_camera=lens["world_from_camera"],
                    )
                )
    for group in items.values():
        log = group["log"]
        fit = {v["capture_id"] for v in log["views"] if v["split"] == "fit"}
        check = {v["capture_id"] for v in log["views"] if v["split"] == "check"}
        log["reasons"] = dict(Counter(e["reason"] for e in log["skipped"]))
        if "decision" in log:
            continue
        if len(fit) < 2 or not check:
            log["decision"] = "insufficient_exposures"
            continue
        log["decision"] = "candidate"
        config = dict(
            schema=CAPTURE,
            name=f"采集车 {log['id']}",
            geometry="training_lidar",
            silhouette="box_constrained_motion",
            points="points.npz",
            model=group["style"],
            track=log["track"],
            source_sha256=review["source_sha256"],
            size_m=log["size_m"],
            frames=log["views"],
        )
        save_json(out / str(log["id"]) / "actor.json", config)
    report = dict(
        world=manifest["id"],
        version=version,
        track_sha256=review["track_sha256"],
        inputs_sha256=provenance,
        motion="yaw and centre interpolated to camera timestamp",
        silhouette="motion mask, projected box and fit hull proxy",
        actors=[v["log"] for v in items.values()],
    )
    save_json(out / "instances.json", report)
    return report


def main():
    p = ArgumentParser(description=__doc__)
    for k in ["converted", "road", "layer", "out"]:
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    report = prepare(args.converted, args.road, args.layer, args.out)
    for a in report["actors"]:
        print(a["id"], a["decision"], a["points"], dict(Counter(v["split"] for v in a["views"])))


if __name__ == "__main__":
    main()
