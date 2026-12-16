"""Paired Vehicle2 projection audit. The oracle uses SciPy rotations, never rendered depth."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial.transform import Rotation

from roadworld.box_projection import box, polygon, compound_box, compound_polygons
from roadworld.camera import inspection_mount, mounted_pose
from roadworld.composite import driving_vehicles, render_vehicles
from roadworld.lidar import LidarConfig, LidarRenderer, VisibleGeometry
from roadworld.physics import CHASSIS_CENTER, CHASSIS_HALF_EXTENTS, PhysXVehicle, library_path
from roadworld.runtime import EGO_VEHICLE_ID, pose_matrix
from roadworld.scenarios import FRONT_HALF_EXTENTS, FRONT_VEHICLE_ID
from roadworld.scene import file_sha256

K = np.array([[340.0, 0, 320], [0, 340.0, 180], [0, 0, 1]])
MOUNT = np.array([[0.0, 0, 1, 1.1], [-1, 0, 0, 0.15], [0, -1, 0, 1.2], [0, 0, 0, 1]])
OBSERVER = inspection_mount()


def silhouette(mask, poly):
    proxy = np.zeros(mask.shape, np.uint8)
    for part in (poly if isinstance(poly, list) else [poly]):
        if len(part) >= 3:
            cv2.fillConvexPoly(proxy, np.rint((part - 0.5) * 256).astype(np.int32), 1, shift=8)
    proxy = proxy.astype(bool)
    union = int((mask | proxy).sum())
    if not union:
        return None
    a, b = (m & ~binary_erosion(m) for m in (mask, proxy))
    edge = None
    if a.any() and b.any():
        d = np.r_[distance_transform_edt(~a)[b], distance_transform_edt(~b)[a]]
        edge = float(np.percentile(d, 95))
    return dict(
        iou=float((mask & proxy).sum() / union),
        edge_p95_px=edge,
        visual_only=int((mask & ~proxy).sum()),
        collider_only=int((proxy & ~mask).sum()),
    )


def road(case):
    vertices, faces = [], []
    strips = [(-25, 0, 25, 0)]
    if case == "curb":
        strips = [(-25, 0.11, -1.3, 0.11), (-1.3, 0.11, -1.3, 0), (-1.3, 0, 25, 0)]
    for y, z, yy, zz in strips:
        for lo, hi in [(-20, 5), (5, 150)]:
            i = len(vertices)
            for x, u, v in ((lo, y, z), (hi, y, z), (hi, yy, zz), (lo, yy, zz)):
                vertices.append((x, u, v + (0.07 * max(0, x - 5) if case == "ramp" else 0)))
            faces.extend([(i, i + 1, i + 2), (i, i + 2, i + 3)])
    return vertices, faces


def errors(state, scanner):
    rot = Rotation.from_quat(state["orientation"])
    origin = np.array(state["position"])
    yaw, pitch, roll = rot.as_euler("ZYX")
    flat = np.eye(4)
    flat[:3, :3] = Rotation.from_euler("Z", yaw).as_matrix()
    flat[:3, 3] = origin
    body = pose_matrix(origin, state["orientation"])
    # World-fixed, same targets in both arms. Horizontal reference at nominal clearance,
    # and an off-axis lead reference. Report 50 m equivalent, not surveyed error.
    targets = np.array([[51.1, 0, -0.54], [51.1, 3.5, 0.8]]) @ flat[:3, :3].T + origin
    truth = (rot.inv().apply(targets - origin) - MOUNT[:3, 3]) @ MOUNT[:3, :3]

    def vertical(p):
        return p[:, 1] / p[:, 2]

    out = dict(pitch_deg=float(np.degrees(pitch)), roll_deg=float(np.degrees(roll)))
    for name, pose in (("coupled", body), ("planar", flat)):
        cam = mounted_pose(pose, MOUNT)
        optical = (targets - cam[:3, 3]) @ cam[:3, :3]
        delta = abs(vertical(optical) - vertical(truth)) * 5000
        scan = scanner.render(0.0, 0.1, lambda _: pose)
        # Forward horizontal beam, ring 6. Compare its endpoint rather than a hit.
        ray = scan.origins_world_m[6] + 50 * scan.directions_world[6]
        ideal = origin + rot.apply([50.0, 0, 1.95])
        out[name] = dict(
            ground_cm=float(delta[0]), lead_cm=float(delta[1]), lidar_cm=float(abs(ray[2] - ideal[2]) * 100)
        )
    return out


def visual(state, car, gpu=False):
    ego = pose_matrix(state["position"], state["orientation"])
    other = state["obstacles"][0]
    actor = pose_matrix(other["position"], other["orientation"])
    wheels = [pose_matrix(w["position"], w["orientation"]) for w in state["wheels"]]
    vehicles = driving_vehicles(ego, actor, FRONT_HALF_EXTENTS, include_ego=True, wheel_poses=wheels)
    camera = mounted_pose(ego, OBSERVER)
    render = render_vehicles
    if gpu:
        from roadworld.gpu.vehicles import overlay as render
    _, _, ids = render(
        np.zeros((360, 640, 3), np.uint8), np.full((360, 640), np.nan, np.float32), camera, K, vehicles
    )
    result = {"single_box": {}, "compound": {}}
    for key, track, pose, half, center, parts in (
        ("ego", EGO_VEHICLE_ID, ego, CHASSIS_HALF_EXTENTS, CHASSIS_CENTER, car.ego_parts),
        ("traffic", FRONT_VEHICLE_ID, actor, other["half_extents"], (0, 0, 0), car.obstacle_parts[0]),
    ):
        mask = ids == track
        result["single_box"][key] = silhouette(mask, polygon(box(track, pose, half, center), camera, K))
        if car.collider_model == "compound":
            item = compound_box(track, pose, parts)
            result["compound"][key] = silhouette(mask, compound_polygons(item, camera, K))
    return result


def run(case, gpu=False):
    vertices, faces = road(case)
    scanner = LidarRenderer(VisibleGeometry(vertices=vertices, faces=faces), LidarConfig.preview(8))
    rows = []
    with PhysXVehicle(vertices, faces, obstacles=[((8, 3, 0.67), FRONT_HALF_EXTENTS)]) as car:
        for tick in range(1, 501):
            elapsed = tick / 100
            x = (-10 + 7 * elapsed) if case == "pass" else (8 + 4 * elapsed)
            car.set_obstacle_target(0, (x, 3, 0.67 + (0.07 * max(0, x - 5) if case == "ramp" else 0)))
            hold = tick <= 100 or (case == "brake" and tick > 350)
            state = car.step(
                throttle=0 if hold else (0.3 if case == "curb" else 0.65),
                brake=1 if hold else 0,
                steer=-0.18 if case == "curb" and tick > 100 else 0,
            )
            if tick % 10 or tick < 100 or (case == "brake" and tick < 350):
                continue
            data = errors(state, scanner)
            data.update(
                time_s=elapsed,
                speed_mps=state["speed"],
                x_m=state["position"][0],
                relative_x_m=state["obstacles"][0]["position"][0] - state["position"][0],
                curb_contact=case == "curb"
                and any(
                    w["contact"] and w["contact_position"] and w["contact_position"][2] > 0.105
                    for w in state["wheels"]
                ),
            )
            if tick % 50 == 0:
                data["visual"] = visual(state, car, gpu)
            rows.append(data)
    peaks = {
        mode: {k: max(row[mode][k] for row in rows) for k in rows[0][mode]}
        for mode in ("coupled", "planar")
    }
    models = {name: summarize(rows, name) for name in ("single_box", "compound")}
    return dict(peaks=peaks, collider_model=car.collider_model, collider_shapes_ego=len(car.ego_parts),
                silhouette={**models[car.collider_model], **models}, samples=rows)


def summarize(rows, model):
    stats = {}
    for kind in ("ego", "traffic"):
        samples = [(r["time_s"], r["visual"][model][kind]) for r in rows if r.get("visual", {}).get(model, {}).get(kind)]
        values = [v["iou"] for _, v in samples]
        edges = [v["edge_p95_px"] for _, v in samples if v["edge_p95_px"] is not None]
        if samples:
            stats[kind] = dict(
                n=len(samples),
                mean_iou=float(np.mean(values)),
                min_iou=min(values),
                worst_s=samples[int(np.argmin(values))][0],
                edge_frames=len(edges),
                max_edge_p95_px=max(edges, default=None),
            )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="use the task GPU vehicle pass instead of reference rasterization",
    )
    args = parser.parse_args()
    report = dict(
        physx_sha256=file_sha256(library_path()),
        raster="gpu" if args.gpu else "reference",
        K=K.tolist(),
        camera_mount=MOUNT.tolist(),
        silhouette_mount=OBSERVER.tolist(),
        cases={key: run(key, args.gpu) for key in ("brake", "ramp", "curb", "pass")},
    )
    report["collider_model"] = report["cases"]["pass"]["collider_model"]
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2))
    for case, data in report["cases"].items():
        print(case, data["peaks"], data["silhouette"])


if __name__ == "__main__":
    main()
