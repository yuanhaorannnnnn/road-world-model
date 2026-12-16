#!/usr/bin/env python3
"""Fit a local two-lane Waymo 002 corridor to FRONT marks and replay a host-driven cut-in.

--marks is local JSON: frames_sha256 maps frame numbers to PNG hashes. Each of
fit/check maps disjoint frame numbers to left/divider/right arrays of native
[u, v] pixels. Left and right are the outer marks of the two-lane subset.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.optimize import brentq
from scenariogeneration import xodr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadworld.scene import RoadSurface, file_sha256
from tools import verify_esmini_cutin as cutin

# S starts near the beginning of the mesh. Keep the 20 m initial gap and the
# e6mini experiment's controls, distance threshold, times, and NPC speed.
CONFIG = dict(cutin.DEFAULT_CUTIN, ego_lane=-2, npc_lane=-1, ego_s_m=10., npc_s_m=30.)
START_X, LENGTH = 5., 90.
EDGES = ("left", "divider", "right")


def intersect(surface, camera, frame, pixel):
    """Intersect an undistorted FRONT ray with supported contact triangles only."""
    pose = np.asarray(camera["world_from_camera"][frame])
    uv = cv2.undistortPoints(np.array([[pixel]], float), np.asarray(camera["K"]),
                             np.asarray(camera["distortion_k1_k2_p1_p2_k3"]))
    ray = pose[:3, :3] @ np.r_[uv.ravel(), 1.]

    def point(depth):
        return pose[:3, 3] + np.asarray(depth)[..., None] * ray

    def delta(depth):
        xyz = point(depth)
        return xyz[..., 2] - surface.heights(xyz[..., :2])[0]

    # The first downward bracket must have support at both ends. Don't
    # extrapolate the road through the incomplete shoulder or past its end.
    depths = np.arange(0., 100., .05)
    dz = delta(depths)
    hits = np.flatnonzero((dz[1:] <= 0) & (dz[:-1] > 0))
    if not len(hits):
        return None
    i = hits[0]
    return point(brentq(delta, depths[i], depths[i + 1])).tolist()


def fit_edges(samples):
    # Shared heading, independent intercept for each of the three painted lines.
    fit = [r for r in samples if r["group"] == "fit" and r["xyz_m"] is not None]
    matrix = [[r["xyz_m"][0], *(r["edge"] == e for e in EDGES)] for r in fit]
    values = [r["xyz_m"][1] for r in fit]
    if len(matrix) < 4:
        raise ValueError("insufficient lane observations")
    solution, _, rank, _ = np.linalg.lstsq(matrix, values, rcond=None)
    slope, *intercepts = solution
    if rank != 4 or not (intercepts[0] > intercepts[1] > intercepts[2]):
        raise ValueError("insufficient or reversed lane observations")
    return math.atan(slope), dict(zip(EDGES, intercepts))


def register(package, manifest, surface, marks):
    camera = json.loads((package / manifest["calibration"]).read_text())["cameras"][0]
    frames, samples = {}, []
    for group in ("fit", "check"):
        for frame, lines in marks[group].items():
            frame = int(frame)
            if not 0 <= frame < len(camera["world_from_camera"]):
                raise ValueError("frame outside camera sequence")
            if frame in frames:
                raise ValueError("frame reused across fit and check")
            source = Path(manifest["source"]["path"]) / camera["image_path_template"].format(frame=frame)
            frames[frame] = file_sha256(source)
            if frames[frame] != marks["frames_sha256"][str(frame)]:
                raise ValueError(f"FRONT image checksum mismatch: {frame}")
            for edge in EDGES:
                for uv in lines[edge]:
                    if not (0 <= uv[0] < camera["width"] and 0 <= uv[1] < camera["height"]):
                        raise ValueError(f"mark outside image: {frame}, {uv}")
                    xyz = intersect(surface, camera, frame, uv)
                    samples.append(dict(group=group, frame=frame, edge=edge, uv=uv, xyz_m=xyz))
    heading, edges = fit_edges(samples)
    for row in samples:
        if row["xyz_m"] is not None:
            x, y, _ = row["xyz_m"]
            row["error_m"] = (y - edges[row["edge"]]) * math.cos(heading) - x * math.sin(heading)
    checks = [r for r in samples if r["group"] == "check" and r["xyz_m"] is not None]
    if {r["edge"] for r in checks} != set(EDGES):
        raise ValueError("missing validation for one or more boundaries")
    errors = np.array([r["error_m"] for r in checks])
    return dict(heading_rad=heading, intercepts_m=edges, frames_sha256=frames, samples=samples,
                held_out_points=len(checks), unsupported_points=sum(r["xyz_m"] is None for r in samples),
                held_out_abs_p95_m=np.percentile(abs(errors), 95),
                shifted_left_1m_abs_p95_m=np.percentile(abs(errors - 1.), 95),
                held_out_by_edge={e: stats([r["error_m"] for r in checks if r["edge"] == e]) for e in EDGES})


def stats(data):
    errors = np.abs(data)
    return dict(n=len(data), abs_median_m=np.median(errors), abs_p95_m=np.percentile(errors, 95),
                abs_max_m=np.max(errors))


def export_road(reg, surface, destination):
    heading, edges = reg["heading_rad"], reg["intercepts_m"]
    c, s = math.cos(heading), math.sin(heading)
    y0 = edges["left"] + START_X * math.tan(heading)
    plan = xodr.PlanView()
    plan.add_fixed_geometry(xodr.Line(LENGTH), START_X, y0, heading)
    section = xodr.LaneSection(0, xodr.Lane(xodr.LaneType.none))
    w1, w2 = -np.diff([edges[e] for e in EDGES]) * c
    section.add_right_lane(xodr.Lane(a=w1).add_roadmark(xodr.RoadMark(xodr.RoadMarkType.broken)))
    section.add_right_lane(xodr.Lane(a=w2))
    road = xodr.Road(0, plan, xodr.Lanes().add_lanesection(section), name="Local two-lane estimate")

    # Approximate the slope between lane centres. PhysX always uses the original mesh.
    station = np.arange(0., LENGTH + 1., 5.)
    offsets = np.array([-w1 / 2, -w1 - w2 / 2])
    x = START_X + station[:, None] * c - offsets * s
    y = y0 + station[:, None] * s + offsets * c
    heights = surface.heights(np.stack([x, y], axis=-1))[0]
    if not np.isfinite(heights).all():
        raise ValueError("unsupported lane centre in elevation profile")
    slope = (heights[:, 1] - heights[:, 0]) / (offsets[1] - offsets[0])
    elevation = heights[:, 0] - slope * offsets[0]
    for values, add in [(elevation, road.add_elevation), (np.arctan(slope), road.add_superelevation)]:
        for pos, start, gradient in zip(station[:-1], values[:-1], np.diff(values) / np.diff(station)):
            add(pos, start, gradient, 0., 0.)
    network = xodr.OpenDrive("waymo002-local", revMinor="7").add_road(road)
    network.adjust_roads_and_lanes()
    root = network.get_element()
    root.find("header").attrib.pop("date", None)  # omit the generator wall clock
    ET.indent(root)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    return [w1, w2]


def inspect_trace(path, reg, surface, result):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))

    def col(key):
        return np.array([float(r[key]) for r in rows])

    def height(x, y):
        values = surface.heights(np.stack([x, y], axis=-1))[0]
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: unsupported contact surface")
        return values

    # Invert the catalog offset using the actual PhysX proxy, independently
    # of the target position reported by esmini.
    bx, by = col("npc_box_x_m"), col("npc_box_y_m")
    yaw = col("npc_box_yaw_rad")
    c, s = np.cos(yaw), np.sin(yaw)
    ax = bx - c * col("npc_center_x_m") + s * col("npc_center_y_m")
    ay = by - s * col("npc_center_x_m") - c * col("npc_center_y_m")
    rear_error = np.hypot(ax - col("npc_x_m"), ay - col("npc_y_m"))
    corners = []
    for i, j in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        dx, dy = i * col("npc_half_length_m"), j * col("npc_half_width_m")
        corners.append(col("npc_box_bottom_m") - height(bx + c * dx - s * dy, by + s * dx + c * dy))

    heading = reg["heading_rad"]
    # Both rear axles after the same PhysX step, unlike the esmini feed
    # gap (previous host sample vs current NPC). Road s is linear here.
    gap = ((ax - col("ego_after_x_m")) * math.cos(heading)
           + (ay - col("ego_after_y_m")) * math.sin(heading))
    same_tick_below = np.flatnonzero(gap < CONFIG["threshold_m"])
    distance = (ay - reg["intercepts_m"]["divider"]) * math.cos(heading) - ax * math.sin(heading)
    crosses = np.flatnonzero(np.diff(distance < 0)) + 1
    changes = np.flatnonzero(np.diff(col("npc_lane_id"))) + 1
    below = np.flatnonzero(col("gap_m") < CONFIG["threshold_m"])
    attitude = []
    for angle in ("pitch", "roll"):
        diff = col(f"ego_synced_{angle}_rad") - col(f"ego_{angle}_rad")
        attitude.append(np.max(np.abs(np.arctan2(np.sin(diff), np.cos(diff)))))
    result.update(
        min_same_tick_gap_m=min(gap),
        first_same_tick_below_tick=int(same_tick_below[0] + 1) if len(same_tick_below) else None,
        ticks=len(rows), first_feed_gap_below_tick=int(below[0] + 1) if len(below) else None,
        lane_change_ticks=(changes + 1).tolist(), physical_rear_crossing_ticks=(crosses + 1).tolist(),
        min_ego_wheels_in_contact=int(min(col("ego_contact_count"))),
        ego_max_lane_offset_m=max(abs(col("ego_lane_offset_m"))),
        ego_lanes=np.unique(col("ego_lane_id")).astype(int).tolist(),
        max_pitch_roll_error_rad=max(attitude),
        max_npc_rear_xy_error_m=max(rear_error),
        ego_road_minus_mesh=stats(col("ego_road_z_m") - height(col("ego_host_x_m"), col("ego_host_y_m"))),
        npc_road_minus_mesh=stats(col("npc_road_z_m") - height(ax, ay)),
        npc_box_bottom_minus_mesh_at_center=stats(col("npc_box_bottom_m") - height(bx, by)),
        npc_box_corners_gap_range_m=[np.min(corners), np.max(corners)],
    )
    if result["triggers_s"]:
        tick = round(result["triggers_s"][0] / cutin.FIXED_DT)
        result["same_tick_gap_at_trigger_m"] = gap[tick - 1]
        if len(same_tick_below):
            result["trigger_lag_s"] = float(tick - same_tick_below[0] - 1) * cutin.FIXED_DT
    if len(crosses):
        k = crosses[0]
        check = sorted(r["xyz_m"][:2] for r in reg["samples"]
                       if r["group"] == "check" and r["edge"] == "divider" and r["xyz_m"])
        if not check[0][0] <= ax[k] <= check[-1][0]:
            raise ValueError("no held-out divider observations bracketing crossing")
        # For a dashed line this is an interpolated boundary, not a measured paint hit.
        result["crossing"] = dict(x_m=ax[k], y_m=ay[k], time_s=col("time_s")[k],
                                  signed_distance_before_after_m=distance[k-1:k+1].tolist(),
                                  y_minus_interpolated_check_m=ay[k] - np.interp(ax[k], *zip(*check)))


def verify(report):
    reg = report["registration"]
    assert reg["held_out_abs_p95_m"] < reg["shifted_left_1m_abs_p95_m"]
    shifted = report["shifted_left_1m_control"]["crossing"]
    nominal = report["approach"]["crossing"]
    assert abs(nominal["y_minus_interpolated_check_m"]) < abs(shifted["y_minus_interpolated_check_m"])
    assert report["same_before_braking"] and all(report["exact_repeats"].values())
    for mode in ("approach", "early_brake"):
        r = report[mode]
        assert r["ticks"] == round(CONFIG["duration_s"] / cutin.FIXED_DT)
        assert r["ego_lanes"] == [-2] and r["min_ego_wheels_in_contact"] == 4
        assert not r["collision"] and r["initial_npc_lane"] == -1
        assert r["max_ego_position_error_m"] < 1e-7 and r["max_ego_speed_error_mps"] < 1e-7
        assert r["max_ego_yaw_error_rad"] < 1e-7 and r["max_pitch_roll_error_rad"] < 1e-7
        assert r["max_clock_error_s"] < 1e-8 and r["max_npc_position_error_m"] < 1e-4
        assert r["max_npc_rear_xy_error_m"] < 1e-4
        assert r["physical_rear_crossing_ticks"] == r["lane_change_ticks"]
        if mode == "approach":
            assert len(r["triggers_s"]) == len(r["lane_change_ticks"]) == 1
            assert r["first_feed_gap_below_tick"] == round(r["triggers_s"][0] / cutin.FIXED_DT)
            assert r["first_same_tick_below_tick"] <= r["first_feed_gap_below_tick"]
            assert [event[3] for event in r["cut_in_action_states"]] == [2, 3]
            start, end = [event[0] for event in r["cut_in_action_states"]]
            assert start < r["crossing"]["time_s"] < end and r["final_npc_lane"] == -2
            assert abs(r["final_lane_offset_m"]) < .05
        else:
            assert not r["triggers_s"] and not r["lane_change_ticks"] and not r["cut_in_action_states"]
            assert r["final_npc_lane"] == -1 and r["min_same_tick_gap_m"] > CONFIG["threshold_m"]
            assert r["speed_at_4s_mps"] < report["approach"]["speed_at_4s_mps"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marks", type=Path, required=True, help="local manual FRONT pixel observations")
    parser.add_argument("--output", type=Path, required=True, help="new directory for XML, traces and summary")
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires enabled assertions")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    package = ROOT / "assets/waymo002-v1"
    manifest = json.loads((package / "manifest.json").read_text())
    mesh = package / manifest["contact"]["mesh"]
    coverage = package / manifest["contact"]["coverage"]
    inputs = {}
    for path in (mesh, coverage, package / manifest["calibration"]):
        inputs[path.name] = file_sha256(path)
        if inputs[path.name] != manifest["derived_sha256"][path.name]:
            raise ValueError(f"road package checksum mismatch: {path.name}")
    surface = RoadSurface(coverage)
    reg = register(package, manifest, surface, json.loads(args.marks.read_text()))
    road, scenario = out / "waymo002.xodr", out / "cutin.xosc"
    reg["lane_widths_m"] = export_road(reg, surface, road)
    source = cutin.PACKAGE / "resources/xosc/cut-in.xosc"
    library = cutin.PACKAGE / "bin/libesminiLib.so"
    physx = Path(os.environ.get("ROADWORLD_PHYSX_LIB", ROOT / ".deps/roadworld-physx-build/libroadworld_physx.so"))
    cutin.derivative(source, scenario, CONFIG, road=road)
    for path in (source, library, physx, args.marks, package / "manifest.json",
                 Path(__file__), Path(cutin.__file__), ROOT / "roadworld/esmini_runtime.py",
                 source.parent / "Catalogs/Vehicles/VehicleCatalog.xosc"):
        inputs[path.name] = file_sha256(path)
    report = dict(scope="Same-drive manual marks, local straight corridor; no independent survey or rendering",
                  config=CONFIG, dt_s=cutin.FIXED_DT, sha256=inputs, registration=reg, exact_repeats={})

    def replay(name, brake=False, host=True, xml=scenario):
        return cutin.run(library, xml, early_brake=brake, trace_path=out / f"{name}.csv",
                         config=CONFIG, contact_mesh=mesh, host_attitude=host)

    report["road_aligned_pitch_roll_control"] = replay("road-aligned", host=False)
    for name in ("approach", "early_brake"):
        result = replay(name, brake=name == "early_brake")
        repeat = replay(name + "-repeat", brake=name == "early_brake")
        path = out / f"{name}.csv"
        report["exact_repeats"][name] = result == repeat and path.read_bytes() == (out / f"{name}-repeat.csv").read_bytes()
        inspect_trace(path, reg, surface, result)
        report[name] = result
    # Deliberately translate only the OpenDRIVE plan. Even a wrong map
    # may trigger correctly and agree internally with the physics proxy.
    shifted = ET.parse(road)
    geometry = shifted.find(".//planView/geometry")
    delta = 1. / math.cos(reg["heading_rad"])
    geometry.set("y", str(float(geometry.get("y")) + delta))
    shifted_road, shifted_xml = out / "shifted.xodr", out / "shifted.xosc"
    shifted.write(shifted_road, encoding="utf-8", xml_declaration=True)
    cutin.derivative(source, shifted_xml, CONFIG, road=shifted_road)
    shifted_reg = dict(reg, intercepts_m={e: y + delta for e, y in reg["intercepts_m"].items()})
    control = replay("shifted", xml=shifted_xml)
    inspect_trace(out / "shifted.csv", shifted_reg, surface, control)
    report["shifted_left_1m_control"] = control

    count = round(CONFIG["early_brake_s"] / cutin.FIXED_DT)
    with (out / "approach.csv").open() as a, (out / "early_brake.csv").open() as b:
        report["same_before_braking"] = all(next(a) == next(b) for _ in range(count + 1))
    for path in sorted(out.iterdir()):
        if path.suffix in {".csv", ".xosc", ".xodr"}:
            inputs[path.name] = file_sha256(path)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    verify(report)
    print(out / "summary.json")


if __name__ == "__main__":
    main()
