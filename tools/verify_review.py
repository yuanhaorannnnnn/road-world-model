#!/usr/bin/env python3
"""Verify a local Roadworld HTML or ZIP without running any embedded JavaScript.

The default checks the two timelines, one camera sample, all composited pixels,
and the arithmetic of an included registration. --world also checks the road
geometry, projections, supported lane marks and interpolated crossings.
--repeat explicitly starts the built-in CPU simulation on a trusted road.
It never loads a controller, checkpoint or path from a report.
"""

import argparse
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.crossings import crossing_report
from roadworld.evidence import validate_alignment, validate_registered_comparison
from roadworld.feedback import scan_report
from roadworld.maneuver import longitudinal, maneuver_document
from roadworld.mark_rays import check_world_pixels, registered_cameras, reproduce
from roadworld.scene import file_sha256
from roadworld.replay import compare, gap_basis
from roadworld.review import GEOMETRY, MAX_ARCHIVE, SCHEMA, description, geometry, render
from roadworld.route import reference_route
from roadworld.worlds import World, read_package
from tools.verify_paired_view import check, verify as verify_pair


FIELD = b'<script id="evidence" type="application/octet-stream" data-sha256="'


def embedded_zip(page):
    if page.startswith(b"PK\x03\x04"):
        data = page
    else:
        check(page.count(FIELD) == 1, "expected one embedded review")
        start = page.index(FIELD) + len(FIELD)
        digest = page[start : start + 64]
        check(page[start + 64 : start + 66] == b'">', "invalid data header")
        end = page.index(b"</script>", start + 66)
        data = b64decode(page[start + 66 : end], validate=True)
        check(sha256(data).hexdigest().encode() == digest, "embedded archive digest mismatch")
    check(0 < len(data) <= MAX_ARCHIVE, "invalid archive size")
    return data


def unpack(page):
    data = embedded_zip(page)
    with ZipFile(BytesIO(data)) as package:
        names = package.namelist()
        check(len(names) <= 9 and len(set(names)) == len(names), "duplicate or extra files")
        check(
            all(
                f.compress_type == ZIP_STORED and f.file_size == f.compress_size and not f.flag_bits
                for f in package.infolist()
            )
            and sum(f.file_size for f in package.infolist()) <= len(data),
            "unexpected review encoding",
        )
        check(package.getinfo("index.json").file_size < 65536, "oversized index")
        index = read_json(package.read("index.json"))
        check(index["schema"] == SCHEMA and type(index["spatial"]) is bool, "unknown review schema")
        required = {"comparison.json", "pair.zip"}
        if index["spatial"]:
            required.update(GEOMETRY)
        if "alignment.json" in names and index["kind"] == "local":
            required.update(("alignment.json", "crossings.json"))
        if "cameras.json" in names and index["kind"] == "registered":
            required.add("cameras.json")
        check(
            set(names) == required | {"index.json"} and set(index["sha256"]) == required,
            "missing or extra report files",
        )
        parts = {}
        for name in required:
            blob = package.read(name)
            check(sha256(blob).hexdigest() == index["sha256"][name], name + " digest mismatch")
            parts[name] = blob
    return data, index, parts


def read_json(raw):
    def fields(items):
        values = dict(items)
        check(len(values) == len(items), "duplicate JSON field")
        return values

    data = json.loads(raw, object_pairs_hook=fields)
    json.dumps(data, allow_nan=False)
    return data


def same(a, b):
    return math.isclose(a, b, abs_tol=1e-8, rel_tol=0)


def validate_local(run, doc):
    frames = run["frames"]
    threshold = doc["trigger_m"]
    first = next((row for row in frames if row["gap"] < threshold), None)
    done = next((row for row in frames if first and row["t"] - first["t"] >= doc["change_s"] - 1e-9), None)
    field = "route_center_gap_m" if doc.get("path") == "route" else "projected_center_gap_m"
    for label, point in [("cutin_trigger", first), ("cutin_complete", done)]:
        entries = [e for e in run["events"] if e["type"] == label]
        check(
            len(entries) == int(point is not None)
            and (
                not point
                or (same(entries[0]["time_s"], point["t"]) and same(entries[0][field], point["gap"]))
            ),
            "event disagrees with measured gaps: " + label,
        )


def validate_scan(report):
    evidence = report["evidence"]
    cases = evidence["cases"]
    checks = evidence["checks"]
    check(
        set(cases) == {"delivered", "withheld", "solo", "repeat"}
        and evidence["all_observed"] == all(checks.values()),
        "inconsistent scan controls",
    )
    for name, run in report["runs"].items():
        case = cases[name]
        first = case["first_brake"]
        collisions = [e["time_s"] for e in run["events"] if e["type"] == "chassis_collision"]
        check(
            case["physics_sha256"] == run["trajectory_sha256"]
            and collisions == case["chassis_contacts_s"]
            and case["input_frames"] == len(run["observations"]),
            "scan summary disagrees with trial",
        )
        if first:
            observation = first["observation"]
            check(
                observation in run["observations"]
                and any(
                    e["type"] == "brake_command" and e["time_s"] == observation["time_s"]
                    for e in run["events"]
                ),
                "first brake not observed",
            )
    check(
        checks["solo_no_brake"] == (cases["solo"]["first_brake"] is None)
        and checks["withheld_no_brake"] == (cases["withheld"]["first_brake"] is None)
        and checks["withheld_contact"] == bool(cases["withheld"]["chassis_contacts_s"])
        and checks["observed_no_contact"] == (not cases["delivered"]["chassis_contacts_s"]),
        "incorrect contact or negative control summary",
    )
    if checks["repeated"]:
        check(cases["repeat"] == cases["delivered"], "repeat summary differs")


def trace_checks(report, index, world):
    check(
        report["schema"] == "roadworld.comparison.v1"
        and all(report[k] == index[k] for k in ("kind", "world", "version"))
        and re.fullmatch(r"[0-9a-f]{64}", index["version"]),
        "report or version mismatch",
    )
    if report["kind"] == "registered":
        validate_registered_comparison(report)
        return
    scan = report["kind"] == "scan"
    check(scan or report["kind"] == "local", "unknown trial kind")
    keys = ("delivered", "withheld") if scan else ("approach", "early_brake")
    check(set(report["runs"]) == set(keys), "wrong trial arms")
    doc = report["inputs"] if scan else maneuver_document(report["inputs"])
    dt = report["dt"]
    check(
        0 < dt <= 1 and dt == report["physics_step_s"] and report["gap_basis"] == gap_basis(doc),
        "inconsistent physical clock or distance metric",
    )
    route = doc.get("path") == "route"
    reference = None
    if route and world:
        rig = read_json(world.read_asset(world.manifest["calibration"]).read())
        reference = reference_route(rig, world.manifest["spawn"])
        check(reference is not None, "route missing from road package")
    yaw = index["spawn"]["yaw_rad"]
    a, b = (report["runs"][k]["frames"] for k in keys)
    check(
        a and len(a) == len(b) and 0 <= a[-1]["t"] - doc["duration_s"] + 1e-9 <= dt + 1e-9,
        "expected two complete traces",
    )
    for name in keys:
        run = report["runs"][name]
        check(
            run["termination"] == ("time_limit" if scan else "scenario_complete")
            and re.fullmatch(r"[0-9a-f]{64}", run["trajectory_sha256"]),
            "missing end condition or digest",
        )
        prev = -1
        for e in run["events"]:
            check(prev <= e["time_s"] <= a[-1]["t"], "event order or duration")
            prev = e["time_s"]
        rows = run["frames"]
        check(same(min(f["gap"] for f in rows), run["min_gap"]), "wrong minimum gap")
        for i, f in enumerate(rows):
            check(same(f["t"], i * dt) and len(f["ego"]) == len(f["npc"]) == 7, "invalid time or pose")
            if route:
                if reference:
                    for role in ("ego", "npc"):
                        foot = reference.project(f[role])
                        check(
                            foot
                            and same(foot.station, f[role + "_station_m"])
                            and same(foot.offset, f[role + "_offset_m"]),
                            "pose differs from route projection",
                        )
                value = f["npc_station_m"] - f["ego_station_m"]
            else:
                value = longitudinal(f["ego"], f["npc"], yaw)
            check(same(f["gap"], value), "physical gap differs")
        if not scan:
            validate_local(run, doc)
    count = 0
    for x, y in zip(a, b):
        if (not scan and x["t"] > doc["early_brake_s"]) or x != y:
            break
        count += 1
    check(count == report["matched_prefix_samples"], "common prefix differs")
    if scan:
        validate_scan(report)


def repeat_trial(world, report, appearance):
    from roadworld.engines import open_dynamics, open_engines

    scan = report["kind"] == "scan"
    check(scan or report["kind"] == "local", "registered experiments require the original esmini inputs")
    if scan:
        camera = report["inputs"]["camera"]
        width = camera["width"]
        beams = report["inputs"]["beams"]
        provider = camera["provider"]
        check(
            type(width) is int
            and type(beams) is int
            and beams % 8 == 0
            and provider in ("projective", "points"),
            "expected a built-in CPU scan configuration",
        )
        if provider == "projective":
            check(appearance, "pass --appearance-dir to reproduce this projective camera")
        engines, status = open_engines(
            world.package,
            None,
            None,
            width,
            beams // 8,
            components={"renderer": {"provider": provider}},
            appearance_dir=appearance,
        )
        check(engines is not None, status.get("error") or "CPU simulator unavailable")
        check(status["road"]["manifest_sha256"] == world.version, "road changed while loading")
    else:
        engines = open_dynamics(world.package, expected_version=world.version)
    active = World(world.key, engines.status, engines)
    rerun = (
        scan_report(active, {})
        if scan
        else compare(active, {"maneuver": report["inputs"], "name": report["name"]})
    )
    actual = read_json(json.dumps(rerun))
    check(actual == {k: v for k, v in report.items() if k != "id"}, "repeated simulation differs")


def contact_triangles(data):
    # Only the fixed binary layout emitted by World.geometry. Bound both
    # counts by the actual bytes before building views into the payload.
    header = re.match(
        rb"ply\nformat binary_little_endian 1.0\nelement vertex ([0-9]+)\n"
        rb"property float x\nproperty float y\nproperty float z\nelement face ([0-9]+)\n"
        rb"property list uchar int vertex_indices\nend_header\n",
        data[:512],
    )
    check(header, "unexpected contact PLY format")
    n, m = map(int, header.groups())
    check(n and m and header.end() + 12 * n + 13 * m == len(data), "invalid contact PLY size")
    v = np.frombuffer(data, dtype="<f4", offset=header.end(), count=3 * n).reshape(n, 3)
    f = np.frombuffer(
        data, dtype=[("size", "u1"), ("points", "<i4", 3)], offset=header.end() + 12 * n, count=m
    )
    ids = f["points"]
    check(
        np.isfinite(v).all() and np.all(f["size"] == 3) and ids.min() >= 0 and ids.max() < n,
        "invalid contact triangles",
    )
    return v, ids


def image_checks(paths, frames):
    from PIL import Image

    matches = {}
    for path in paths:
        digest = file_sha256(path)
        with Image.open(path) as image:
            matches[digest] = list(image.size)
    for frame in frames.values():
        check(matches.get(frame["image_sha256"]) == frame["size"], "missing or changed marked exposure")
    return len(frames)


def verify(path, folder=None, *, repeat=False, appearance=None, current=False, save=None, images=None):
    check(path.stat().st_size <= 132 * 1024**2, "report too large")
    page = path.read_bytes()
    raw, index, parts = unpack(page)
    if current:
        check(page != raw, "a data ZIP contains no HTML viewer")
        check(
            render(ROOT / "web", raw, index["spatial"]) == page, "HTML differs from the current local viewer"
        )
    report = read_json(parts["comparison.json"])
    world = read_package(folder.resolve(), None) if folder else None
    if world:
        check(
            world.key == index["world"]
            and world.version == index["version"]
            and all(index[k] == v for k, v in description(world).items()),
            "road package differs",
        )
        if index["spatial"]:
            for name, blob in geometry(world, report):
                check(blob == parts[name], name + " differs from local geometry")
    trace_checks(report, index, world)
    pair = verify_pair(BytesIO(parts["pair.zip"]), report)
    checked = None
    cameras, samples, rays = None, None, None
    grid = report["kind"] == "registered"
    if grid:
        marks = report["evidence"]["registration"]
        samples = marks["samples"]
        if "cameras.json" in parts:
            cameras = read_json(parts["cameras.json"])
            check(
                {k: c["image_sha256"] for k, c in cameras.items()} == marks["frames_sha256"],
                "registered exposure digests differ",
            )
        if world and any("uv" in sample for sample in samples):
            original = registered_cameras(world, marks)
            check(cameras is None or cameras == original, "registered cameras differ from the source road")
            cameras = original
    if "alignment.json" in parts:
        alignment = read_json(parts["alignment.json"])
        crossings = read_json(parts["crossings.json"])
        check(
            all(
                doc["version"] == index["version"]
                and doc["world"] == index["world"]
                and doc["schema"] == "roadworld." + name + ".v1"
                for name, doc in [("alignment", alignment), ("crossings", crossings)]
            ),
            "lane records differ",
        )
        checked = False
        cameras, samples = alignment["frames"], alignment["samples"]
        if world:
            rays = {}
            validate_alignment(alignment, world, ray_result=rays)
            check(crossing_report(world, report, alignment) == crossings, "crossing arithmetic differs")
            checked = True
    if cameras and rays is None:
        if world:
            rays = check_world_pixels(world, cameras, samples, grid=grid)
        elif index["spatial"]:
            rays = reproduce(*contact_triangles(parts["mesh.ply"]), cameras, samples, grid=grid)
    if images:
        check(cameras, "no calibrated marking exposures in this review")
    exposures = image_checks(images, cameras) if images else None
    if repeat:
        check(world is not None, "--repeat requires a local --world")
        repeat_trial(world, report, appearance)
    if save:
        with save.open("xb") as target:
            target.write(raw)
    return dict(
        schema=SCHEMA,
        archive_sha256=sha256(raw).hexdigest(),
        kind=report["kind"],
        samples=len(next(iter(report["runs"].values()))["frames"]),
        pair=pair,
        registration_checked=report["kind"] == "registered",
        crossings_checked=checked,
        pixel_rays=rays,
        source_exposures_checked=exposures,
        spatial=index["spatial"],
        geometry_checked=bool(world and index["spatial"]),
        world_checked=bool(world),
        simulation_repeated=repeat,
        current_viewer_checked=current,
        scan_expectations_met=report.get("evidence", {}).get("all_observed"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True, help="offline HTML or complete review ZIP")
    parser.add_argument("--world", type=Path, help="trusted local world package")
    parser.add_argument("--repeat", action="store_true", help="rerun local cut-in or CPU scan comparison")
    parser.add_argument("--appearance-dir", type=Path, help="local calibrated image packages for scan reruns")
    parser.add_argument(
        "--require-current-viewer", action="store_true", help="also match the current HTML bytes"
    )
    parser.add_argument("--save-zip", type=Path, help="write the validated record to a new ZIP")
    parser.add_argument(
        "--images", type=Path, nargs="+", help="original marked exposures; check image hashes and sizes"
    )
    a = parser.parse_args()
    try:
        result = verify(
            a.review,
            a.world,
            repeat=a.repeat,
            appearance=a.appearance_dir,
            current=a.require_current_viewer,
            save=a.save_zip,
            images=a.images,
        )
    except (
        OSError,
        BadZipFile,
        KeyError,
        TypeError,
        IndexError,
        ValueError,
        RuntimeError,
        AttributeError,
        ArithmeticError,
    ) as error:
        parser.exit(1, f"Cannot verify review: {error}\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
