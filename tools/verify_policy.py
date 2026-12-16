"""Exercise a trusted local controller or check a saved intervention without running code.

Run with --world, --components and --out. The controller factory is called
in a fresh simulation for each condition. --check never imports a controller
named by an archive. Supply --against only to repeat with explicit local code.
"""

import argparse
from io import BytesIO
import json
from math import hypot, isclose
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile, ZIP_STORED, ZIP_DEFLATED

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.components import component_config
from roadworld.camera import _rigid_transform
from roadworld.engines import open_engines
from roadworld.policy_check import (
    SCHEMA,
    CASES,
    GPU_BACKENDS,
    identity,
    policy_sources,
    DURATION_MS,
    collect,
    archive,
    encode,
    digest,
    render,
    observation_record,
    summarize,
)
from roadworld.protocol import control_request, sensor_header, PROTOCOL_VERSION, WORLD_FRAME_ID
from roadworld.review import MAX_ARCHIVE
from roadworld.runtime import (
    SENSOR_TIMING_MS,
    CAMERA_PERIOD_MS,
    CONTROL_MS,
    PHYSICS_MS,
    ACTUATOR_DELAY_MS,
    pose_matrix,
)
from tools.verify_review import embedded_zip, read_json, check


def run(world, components, appearance=None, *, signals_only=False, camera_width=384, azimuth_steps=60):
    config = component_config(components)
    if set(config) != {"control_source"}:
        raise ValueError("supply a controller-only configuration file for this controlled comparison")
    engines, status = open_engines(
        world, None, None, camera_width, azimuth_steps, components=config, appearance_dir=appearance
    )
    if not engines:
        raise ValueError(status["error"])
    return archive(*collect(engines, identity(engines, config), signals_only=signals_only))


def _files(raw):
    required = {"policy.json", "pictures.bin", "inputs.zip"}
    with ZipFile(BytesIO(raw)) as z:
        check(
            len(z.namelist()) == 4
            and set(z.namelist()) == required | {"index.json"}
            and all(
                x.compress_type == ZIP_STORED and x.file_size == x.compress_size and not x.flag_bits
                for x in z.infolist()
            )
            and sum(x.file_size for x in z.infolist()) <= len(raw)
            and z.getinfo("index.json").file_size <= 65536
            and z.getinfo("policy.json").file_size <= 8 * 1024**2,
            "invalid controller evidence layout",
        )
        index = read_json(z.read("index.json"))
        check(index["schema"] == SCHEMA and set(index["sha256"]) == required, "wrong record type")
        parts = {name: z.read(name) for name in required}
    check(all(digest(blob) == index["sha256"][key] for key, blob in parts.items()), "record digest mismatch")
    return index, parts


def _images(data, index, report):
    size = report["camera"]["width"], report["camera"]["height"]
    check(
        all(type(n) is int and n > 0 for n in size)
        and (max(size) <= 4096 if report["identity"].get("source_inventory") == 3
             else size[0] * size[1] <= 4096 * 2160)
        and len(index["images"]) <= 1 + len(CASES) * DURATION_MS // CAMERA_PERIOD_MS,
        "invalid camera size",
    )
    cursor = 0
    for key, (at, n) in sorted(index["images"].items(), key=lambda item: item[1][0]):
        check(
            type(at) is int and type(n) is int and n > 0 and at == cursor and at + n <= len(data),
            "invalid JPEG span",
        )
        jpeg = data[at : at + n]
        cursor += n
        check(digest(jpeg) == key, "JPEG digest mismatch")
        with Image.open(BytesIO(jpeg), formats=("JPEG",)) as image:
            check(image.size == size, "camera dimensions changed")
            image.load()
            if key == report["black_sha256"]:
                check(image.convert("L").getextrema() == (0, 0), "replacement was not black")
    check(cursor == len(data), "unused image bytes")


def _packets(raw):
    with ZipFile(BytesIO(raw)) as z:
        files = z.infolist()
        check(
            len(files) <= len(CASES) * DURATION_MS // CAMERA_PERIOD_MS
            and len(set(z.namelist())) == len(files)
            and all(
                re.fullmatch(r"[a-f0-9]{64}\.json", item.filename)
                and item.compress_type == ZIP_DEFLATED
                and not item.flag_bits
                and item.file_size <= 2048**2
                for item in files
            )
            and sum(i.file_size for i in files) <= 256 * 1024**2,
            "unexpected input archive",
        )
        packets = {}
        for item in files:
            data = z.read(item)
            key = item.filename[:-5]
            check(key == digest(data), "input hash mismatch")
            packets[key] = data
    return packets


def _clock(stamp, kind, n):
    period, duration, delay = SENSOR_TIMING_MS[kind]
    start = (n - 1) * period
    header = sensor_header("", "", kind, n, start, start + duration, start + duration + delay)
    del header["session_id"], header["run_id"]
    check(
        encode({k: stamp[k] for k in header}) == encode(header),
        "invalid sensor timing or header",
    )


def _sensor_pose(recorded, pose):
    # Exposures and scan starts lie exactly on the physics grid.
    expected = pose_matrix(**pose)
    check(
        len(recorded) == 4
        and all(len(row) == 4 for row in recorded)
        and all(
            isclose(x, y, abs_tol=1e-12, rel_tol=0)
            for row, ref in zip(recorded, expected)
            for x, y in zip(row, ref)
        ),
        "sensor pose does not match the physics timeline",
    )


def _scan(scan, profile, poses, i):
    beams = len(profile.ring)
    _clock(scan, "lidar", i)
    start, end = scan["sample_start_s"], scan["sample_end_s"]
    _sensor_pose(scan["world_from_ego_at_start"], poses[round(start * 1000 / PHYSICS_MS)]["vehicle"])
    check(
        all(
            isinstance(scan[k], list) and len(scan[k]) == beams
            for k in (
                "beam_times_s",
                "status",
                "ranges_m",
                "azimuth_rad",
                "elevation_rad",
                "ring",
                "intensities",
                "intensity_valid",
                "hit_actor_ids",
                "points_world_m",
                "directions_world",
                "origins_world_m",
            )
        ),
        "inconsistent number of scan beams",
    )
    check(
        scan["max_range_m"] == profile.max_range_m
        and scan["ring"] == profile.ring.tolist()
        and np.allclose(scan["azimuth_rad"], profile.azimuth_rad, rtol=0, atol=1e-12)
        and np.allclose(scan["elevation_rad"], profile.elevation_rad, rtol=0, atol=1e-12),
        "unexpected scan profile",
    )
    origins = np.asarray(scan["origins_world_m"], float)
    directions = np.asarray(scan["directions_world"], float)
    check(
        origins.shape == directions.shape == (beams, 3)
        and np.isfinite(origins).all()
        and np.allclose(np.linalg.norm(directions, axis=1), 1, rtol=0, atol=1e-12),
        "invalid beam geometry",
    )
    hits = []
    for j, status in enumerate(scan["status"]):
        distance = scan["ranges_m"][j]
        valid = type(distance) in (int, float) and profile.min_range_m <= distance <= scan["max_range_m"]
        check(
            scan["ring"][j] == j % 8
            and isclose(
                scan["beam_times_s"][j], start + (j / beams) * (end - start), abs_tol=1e-12, rel_tol=0
            )
            and status in {"hit", "no_return", "outside_valid_domain", "unknown_coverage", "below_min_range"}
            and (valid if status == "hit" else distance is None)
            and (scan["points_world_m"][j] is not None) == (status == "hit")
            and scan["intensity_valid"][j] is (scan["intensities"][j] is not None),
            "invalid beam or emission time",
        )
        if valid:
            hits.append(j)
    if hits:
        points = np.asarray([scan["points_world_m"][j] for j in hits], float)
        projected = origins[hits] + directions[hits] * np.asarray(scan["ranges_m"], float)[hits, None]
        check(
            points.shape == projected.shape and np.allclose(points, projected, rtol=1e-12, atol=1e-12),
            "scan hit position differs from measured range",
        )


def _packet(packet, report, poses, t, i, profile, rig):
    vehicle = packet["vehicle"]
    check(
        packet["protocol_version"] == PROTOCOL_VERSION
        and packet["frame_id"] == WORLD_FRAME_ID
        and vehicle["tick"] == t // PHYSICS_MS
        and isclose(vehicle["time"], t / 1000, abs_tol=1e-6, rel_tol=0)
        and vehicle["speed"] == vehicle["bus"]["speed_mps"] >= 0
        and {key: vehicle[key] for key in ("position", "orientation")} == poses[t // PHYSICS_MS]["vehicle"],
        "vehicle feedback does not match the physical state",
    )
    stamp = packet["camera"]["stamp"]
    _clock(stamp, "camera", i + 1)
    mid = i * CAMERA_PERIOD_MS + SENSOR_TIMING_MS["camera"][1] // 2
    check(
        stamp["width"] == report["camera"]["width"]
        and stamp["height"] == report["camera"]["height"]
        and stamp["pose_time_s"] == mid / 1000
        and stamp["view"] == "cockpit"
        and stamp["exposure_model"] == "midpoint_global",
        "inconsistent camera header",
    )
    _sensor_pose(stamp["world_from_ego"], poses[mid // PHYSICS_MS]["vehicle"])
    _sensor_pose(stamp["world_from_front_actor"], poses[mid // PHYSICS_MS]["actor"])
    K = np.asarray(stamp["K"], float)
    check(
        K.shape == (3, 3)
        and K[0, 0] > 0
        and K[1, 1] > 0
        and np.isfinite(K).all()
        and np.array_equal(K[2], [0, 0, 1]),
        "invalid calibration",
    )
    pose = _rigid_transform(stamp["world_from_camera"], "camera")
    mount = np.linalg.solve(stamp["world_from_ego"], pose)
    if not rig:
        rig.update(K=K, mount=mount)
    check(
        np.array_equal(K, rig["K"]) and np.allclose(mount, rig["mount"], rtol=0, atol=1e-8),
        "camera calibration changed during the trial",
    )
    check((packet["lidar"] is None) == (i == 0), "missing or unexpected scan")
    if i:
        _scan(packet["lidar"], profile, poses, i)


def _trace(run, case, report, packets, used, images, profile, rig):
    poses, items, commands = run["poses"], run["observations"], run["commands"]
    check(
        0 < len(poses) <= 1 + DURATION_MS // PHYSICS_MS
        and len(items) == len(commands) + int(run["terminal"] == "controller_failure")
        and len(items) <= DURATION_MS // CAMERA_PERIOD_MS
        and run["terminal"]
        in (None, "outside_contact_domain", "sensor_failure", "physics_failure", "controller_failure"),
        "inconsistent history size",
    )
    if run["terminal"] is None:
        check(
            len(poses) == 1 + DURATION_MS // PHYSICS_MS
            and len(commands) == len(items) == DURATION_MS // CAMERA_PERIOD_MS,
            "incomplete unmarked run",
        )
    elif run["terminal"] == "controller_failure":
        check(len(items) > 0 and items[-1]["time_s"] == poses[-1]["time_s"], "missing failed callback")
    else:
        elapsed = (len(poses) - 1) * PHYSICS_MS
        due = sum(i * CAMERA_PERIOD_MS + CONTROL_MS < elapsed for i in range(DURATION_MS // CAMERA_PERIOD_MS))
        check(
            len(items) == due or (run["terminal"] == "physics_failure" and len(items) == due + 1),
            "missing callback before termination",
        )
    for i, s in enumerate(poses):
        check(s["time_s"] == i * PHYSICS_MS / 1000, "irregular pose timeline")
        for actor in ("vehicle", "actor"):
            p = s[actor]
            check(
                len(p["position"]) == 3
                and len(p["orientation"]) == 4
                and all(type(x) in (int, float) for x in p["position"] + p["orientation"])
                and isclose(hypot(*p["orientation"]), 1.0, abs_tol=1e-4),
                "invalid pose",
            )
    check(
        run["contacts_s"] == sorted(run["contacts_s"])
        and set(run["contacts_s"]) <= {p["time_s"] for p in poses[1:]},
        "invalid contact time",
    )
    for i, item in enumerate(items):
        key = item["packet_sha256"]
        packet = read_json(packets[key])
        used.add(key)
        computed = observation_record(packet, report["black_sha256"], case, report["signals_only"])
        check(
            encode(computed) == encode(item),
            "reported input differs from the delivered packet or intervention",
        )
        t = i * CAMERA_PERIOD_MS + CONTROL_MS
        check(
            item["time_s"] == t / 1000
            and item["tick"] == t // CONTROL_MS
            and t / 1000 <= poses[-1]["time_s"],
            "invalid decision time",
        )
        _packet(packet, report, poses, t, i, profile, rig)
        check(max(item["camera_delivery_s"], item["scan_delivery_s"] or 0) <= item["time_s"], "future input")
        images.update([item["camera_sha256"], item["supplied_camera"]])
        if i >= len(commands):
            continue
        command = commands[i]
        check(control_request(command["value"]).as_dict() == command["value"], "incomplete control")
        effect = (t + ACTUATOR_DELAY_MS) / 1000
        check(
            command["generated_time_s"] == t / 1000
            and command["request_tick"] == item["tick"]
            and command["available_time_s"] == t / 1000
            and command["scheduled_effective_time_s"] == effect
            and command["sequence"] == i + 1
            and command["source"] == "controller"
            and command["input_sequences"] == dict(camera=i + 1, lidar=i or None),
            "command cannot be associated with its observation",
        )
        if effect < poses[-1]["time_s"] or (
            effect == poses[-1]["time_s"]
            and run["terminal"] == "physics_failure"
            and command["effective_time_s"] is not None
        ):
            check(
                command["effective_time_s"] == command["processed_time_s"] == effect
                and command["result"] == "applied",
                "wrong actuator time",
            )
        else:
            check(
                command["effective_time_s"] is None
                and command["result"] == "queued"
                and "processed_time_s" not in command,
                "command applied beyond the recorded window",
            )


def verify(raw):
    check(0 < len(raw) <= MAX_ARCHIVE, "invalid size")
    index, parts = _files(raw)
    report = read_json(parts["policy.json"])
    identity = report["identity"]
    hashes = [
        report["version"],
        identity["config_sha256"],
        identity["physx_sha256"],
        *identity["code_sha256"].values(),
    ]
    if identity["provider_module_sha256"] is not None:
        hashes.append(identity["provider_module_sha256"])
    camera = report["camera"]
    gpu = identity.get("source_inventory") == 3
    if gpu:
        provider = camera["provider"]
        check(
            provider in GPU_BACKENDS and camera.get("runtime") == "gpu"
            and camera.get("backend") == f"roadworld.gpu.{GPU_BACKENDS[provider]}.v1"
            and camera.get("codec") == "nvJPEG"
            and all(isinstance(camera.get(k), str) and camera[k].strip() for k in ("gpu", "opengl"))
            and all(type(camera.get(k)) is int and camera[k] > 0 for k in ("cuda_driver", "cuda_toolkit")),
            "incomplete GPU camera identity",
        )
        keys = ["source_sha256", "binary_sha256"]
        if provider in ("district", "scenery"):
            check(type(camera.get("mesh_color_samples")) is int and camera["mesh_color_samples"] in (1, 4),
                  "missing GPU surface sampling mode")
        if provider in ("streetcrafter", "layered"):
            check(
                (camera.get("field_input"), camera.get("rasterize_mode"))
                in (("checkpoint", "classic"), ("ply", "gsplat_classic"))
                and (provider == "layered" or camera["field_input"] == "checkpoint")
                and all(isinstance(camera.get(k), str) and camera[k] for k in ("gsplat", "torch")),
                "incomplete Gaussian runtime identity",
            )
            keys.append("checkpoint_sha256")
        if provider in ("projective", "layered"):
            keys.append("appearance_sha256")
        if provider in ("points", "scenery") or camera.get("field_input") == "ply":
            keys.append("asset_sha256")
        check(all(isinstance(camera.get(k), str) for k in keys), "incomplete GPU hashes")
        hashes.extend(camera[k] for k in keys)
    else:
        check(not any(k in camera for k in ("runtime", "binary_sha256", "source_sha256")) and
              not str(camera.get("backend", "")).startswith("roadworld.gpu."),
              "GPU evidence requires the GPU source inventory")
    if report["camera"]["provider"] == "scenery":
        hashes.append(report["camera"]["scenery_sha256"])
    if report["camera"]["provider"] == "district":
        camera = report["camera"]
        check(
            isinstance(camera.get("asset_sha256"), str)
            and isinstance(camera.get("backend"), str)
            and (gpu or re.fullmatch(r"roadworld\.district\.cpu\.v[1-9][0-9]*", camera["backend"])),
            "incomplete district camera identity",
        )
        hashes.append(camera["asset_sha256"])
    check(
        set(identity["code_sha256"])
        == set(
            policy_sources(
                report["camera"]["provider"],
                report["camera"].get("rasterize_mode"),
                revision=identity.get("source_inventory", 1),
            )
        )
        and all(re.fullmatch("[a-f0-9]{64}", v) for v in hashes),
        "incomplete code or asset identity",
    )
    check(
        report["schema"] == SCHEMA
        and set(report["runs"]) == set(CASES)
        and type(report["beams"]) is int
        and 64 <= report["beams"] <= 5760
        and report["beams"] % 8 == 0
        and type(report["synthetic"]) is bool
        and type(report["signals_only"]) is bool
        and report["duration_s"] == DURATION_MS / 1000
        and report["dt"] == PHYSICS_MS / 1000
        and report["delay_s"] == ACTUATOR_DELAY_MS / 1000
        and report["control_step_s"] == CONTROL_MS / 1000,
        "invalid condition or clock",
    )
    _images(parts["pictures.bin"], index, report)
    packets = _packets(parts["inputs.zip"])
    used, images = set(), {report["black_sha256"]}
    from roadworld.lidar import LidarConfig

    profile = LidarConfig.preview(report["beams"] // 8)
    rig = {}
    for case in CASES:
        _trace(report["runs"][case], case, report, packets, used, images, profile, rig)
    check(used == set(packets) and images == set(index["images"]), "unused or missing inputs")
    check(
        encode(summarize(report["runs"])) == encode(report["summary"]), "summary differs from recorded trials"
    )
    return report


def read(path, current=False):
    check(path.stat().st_size <= 2 * MAX_ARCHIVE, "oversized controller evidence")
    page = path.read_bytes()
    raw = embedded_zip(page)
    report = verify(raw)
    if current:
        check(page == render(ROOT / "web", raw), "file differs from this version of the viewer")
    return raw, report


def difference(previous, current):
    """Localize the first disagreement without relaxing exact replay or exposing packets."""

    def changed(a, b):
        return sorted(
            key
            for key in a.keys() | b.keys()
            if key not in a or key not in b or encode(a[key]) != encode(b[key])
        )

    def first(a, b, field, clock):
        def stamp(row):
            return row.get(clock) if row else None

        for index in range(max(len(a), len(b))):
            left = a[index] if index < len(a) else None
            right = b[index] if index < len(b) else None
            if (
                left is None
                or right is None
                or encode(left[field] if field else left) != encode(right[field] if field else right)
            ):
                return dict(index=index, previous_s=stamp(left), current_s=stamp(right))
        return None

    differences = {}
    for case in CASES:
        a, b = previous["runs"][case], current["runs"][case]
        sections = changed(a, b)
        if not sections:
            continue
        # The unfiltered simulator packet may change well before a controller
        # receives a different input. Do not conflate these times.
        times = {}
        for field in ("packet_sha256", "supplied_packet_sha256", "supplied_camera", "supplied_scan"):
            times[field] = first(a["observations"], b["observations"], field, "time_s")
        times["command"] = first(a["commands"], b["commands"], "value", "generated_time_s")
        times["applied"] = first(
            [v for v in a["commands"] if v["result"] == "applied"],
            [v for v in b["commands"] if v["result"] == "applied"],
            "value",
            "effective_time_s",
        )
        times["pose"] = first(a["poses"], b["poses"], None, "time_s")
        differences[case] = dict(sections=sections, first={k: v for k, v in times.items() if v})
    sections = changed(previous, current)
    return dict(
        sections=sections,
        identity_only=sections == ["identity"],
        identity=changed(previous["identity"], current["identity"]),
        source_files=changed(previous["identity"]["code_sha256"], current["identity"]["code_sha256"]),
        cases=differences,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--world", type=Path, help="trusted local world")
    group.add_argument("--check", type=Path, help="verify an HTML or ZIP without executing any supplied code")
    parser.add_argument("--components", type=Path, help="trusted local controller-only configuration")
    parser.add_argument(
        "--signals-only", action="store_true", help="strip simulator annotations before the callback"
    )
    parser.add_argument("--appearance-dir", type=Path)
    parser.add_argument("--camera-width", type=int, help="camera width (default 384)")
    parser.add_argument("--lidar-azimuth-steps", type=int, help="preview columns (default 60)")
    parser.add_argument("--out", type=Path, help="write records to a new directory")
    parser.add_argument("--against", type=Path, help="compare with an existing HTML or ZIP")
    parser.add_argument("--require-current-viewer", action="store_true")
    opt = parser.parse_args()
    if opt.world and (not opt.components or not opt.out or opt.require_current_viewer):
        parser.error("a run requires --components and --out; --require-current-viewer is for --check")
    if opt.check and (
        opt.components
        or opt.appearance_dir
        or opt.signals_only
        or opt.camera_width is not None
        or opt.lidar_azimuth_steps is not None
    ):
        parser.error("an offline check takes no controller, appearance options or intervention flags")
    try:
        if opt.out and opt.out.exists():
            raise FileExistsError("choose a new output directory")
        expected = read(opt.against)[1] if opt.against else None
        if opt.check:
            raw, report = read(opt.check, opt.require_current_viewer)
        else:
            raw = run(
                opt.world,
                opt.components,
                opt.appearance_dir,
                signals_only=opt.signals_only,
                camera_width=384 if opt.camera_width is None else opt.camera_width,
                azimuth_steps=60 if opt.lidar_azimuth_steps is None else opt.lidar_azimuth_steps,
            )
            report = verify(raw)
        same = encode(report) == encode(expected) if expected is not None else None
        summary = dict(
            world=report["world"],
            policy=report["name"],
            signals_only=report["signals_only"],
            archive_sha256=digest(raw),
            matches_previous=same,
            **report["summary"],
        )
        if same is False:
            summary["difference"] = difference(expected, report)
        if opt.out:
            opt.out.mkdir(parents=True)
            (opt.out / "policy.zip").write_bytes(raw)
            (opt.out / "summary.json").write_bytes(encode(summary) + b"\n")
            (opt.out / "policy.html").write_bytes(render(ROOT / "web", raw))
        print(json.dumps(summary, allow_nan=False))
        if same is False:
            return 1
        return 0 if summary["complete"] and summary["repeated"] else 2
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        ImportError,
        RuntimeError,
        AssertionError,
        BadZipFile,
        OverflowError,
        RecursionError,
        Image.DecompressionBombError,
    ) as exc:
        parser.exit(1, f"Cannot check controller: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
