"""Intervene only at a configured controller's observation boundary.

A fresh controller and simulator are created per condition. Keep the original,
delivered signals separate from their replacements and from later feedback.
This module never resolves a provider, path or URL from an imported report.
"""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image

from .protocol import RequestError, choice, finite_number, normalize_navigation
from .signals import STATES
from .runtime import Session, PHYSICS_MS, CONTROL_MS, ACTUATOR_DELAY_MS, CAMERA_PERIOD_MS
from .review import MAX_ARCHIVE, standalone
from .scene import file_sha256


SCHEMA = "roadworld.controller-check.v1"
CASES = ("reference", "repeat", "black", "withheld", "both")
DURATION_MS = 3000
VOLATILE = {"session_id", "run_id", "url", "preview_url"}
TIMING = ("sensor", "sequence", "sample_start_s", "sample_end_s", "delivery_time_s")
CAMERA = (*TIMING, "width", "height", "K", "exposure_model", "camera_axes", "encoding", "pixel_format")
SCAN = (
    *TIMING,
    "beam_times_s",
    "ring",
    "azimuth_rad",
    "elevation_rad",
    "status",
    "ranges_m",
    "max_range_m",
    "intensities",
    "intensity_valid",
    "coordinate_units",
)
BUS = (
    "brake",
    "front_steer_rad",
    "gear",
    "longitudinal_speed_mps",
    "speed_mps",
    "steer",
    "throttle",
    "wheel_contact",
    "wheel_speed_rad_s",
    "yaw_rate_rad_s",
)
SOURCES = (
    "engines.py",
    "policy_check.py",
    "runtime.py",
    "lidar.py",
    "physx_adapter.py",
    "scene.py",
    "physics.py",
    "components.py",
    "protocol.py",
    "scenarios.py",
    "camera.py",
    "point_camera.py",
    "appearance.py",
    "composite.py",
    "composite_mesh.py",
)


def encode(item):
    return json.dumps(
        item, sort_keys=True, allow_nan=False, separators=(",", ":"), ensure_ascii=False
    ).encode()


def digest(data):
    return sha256(data).hexdigest()


GPU_BACKENDS = {
    "points": "oriented-discs",
    "projective": "projective",
    "layered": "guided-gsplat",
    "streetcrafter": "gsplat",
    "district": "district",
    "scenery": "landscape",
}


def policy_sources(provider, mode=None, *, revision=3):
    # Legacy archives predate batched per-beam interpolation and the shared
    # render worker. Select from local constants only, never imported filenames.
    if type(revision) is not int or revision not in (1, 2, 3):
        raise ValueError("unknown source inventory")
    if revision == 3:
        if provider not in GPU_BACKENDS:
            raise ValueError("unknown task camera provider")
        # The compiled library and its complete native/GLSL source tree have
        # separate digests. Preserve older Python inventories byte for byte.
        base = (*SOURCES, "beam_motion.py", "scheduling.py", "gpu/driver.py", "gpu/camera.py",
                "gpu/vehicles.py", "gpu/projective.py", "gpu/objects.py", "actor_projection.py")
        if provider == "district":
            return (*base, "gpu/stream.py", "gpu/district.py", "gpu/surfaces.py",
                    "scenery/light.py", "district/camera.py", "district/geometry.py",
                    "district/package.py", "district/lod.py")
        if provider == "scenery":
            return (*base, "gpu/landscape.py", "gpu/surfaces.py", "road_design.py",
                    "scenery/package.py", "scenery/geometry.py", "scenery/light.py")
        if provider in ("projective", "layered"):
            base = (*base, "parallax.py")
        if provider == "layered":
            base = (*base, "layered_camera.py")
        if provider in ("layered", "streetcrafter"):
            base = (*base, "cpu_gaussian.py", "gsplat_camera.py")
            if mode != "gsplat_classic":
                base = (*base, "gpu/checkpoint.py", "gaussian.py")
        return base
    base = SOURCES
    if revision == 2:
        base = (*base, "beam_motion.py", "render_worker.py")
        if provider == "projective":
            return (*base, "parallax.py")
        if provider == "district":
            return (
                *base,
                "scenery/raster.py",
                "district/camera.py",
                "district/geometry.py",
                "district/package.py",
                "district/filaments.py",
                "district/sampling.py",
                "district/raster.py",
                "district/lod.py",
            )
        if provider == "scenery":
            return (
                *base,
                "road_design.py",
                "scenery/package.py",
                "scenery/geometry.py",
                "scenery/light.py",
                "scenery/raster.py",
            )
    elif provider in ("scenery", "district"):
        raise ValueError(f"{provider} requires a versioned source inventory")
    if provider == "layered":
        base = (*base, "layered_camera.py", "parallax.py")
        if mode == "gsplat_classic":
            return (*base, "cpu_gaussian.py", "gsplat_camera.py")
        return (*base, "cpu_gaussian.py") if mode == "cpu_classic" else base
    return base


def identity(engines, config):
    """Identify the selected code, not the filesystem or potentially sensitive options."""
    from .physics import library_path

    if engines.status["physics"]["provider"] != "physx" or engines.status["camera"]["provider"] not in (
        "points",
        "projective",
        "layered",
        "scenery",
        "district",
        "streetcrafter",
    ):
        raise ValueError("本实验需要内置 PhysX 和内置相机。")
    module = sys.modules.get(engines.controller.partition(":")[0])
    entry = getattr(module, "__file__", None)
    return dict(
        source_inventory=3,
        config_sha256=digest(encode(config)),
        provider_module_sha256=file_sha256(Path(entry)) if entry and Path(entry).is_file() else None,
        physx_sha256=file_sha256(library_path()),
        code_sha256={
            name: file_sha256(Path(__file__).resolve().parent / name)
            for name in policy_sources(
                engines.status["camera"]["provider"], engines.status["camera"].get("rasterize_mode")
            )
        },
    )


def stable(stamp):
    # Only remove volatile identifiers in the saved record. The controller
    # still receives its actual protocol-v1 metadata and vehicle feedback.
    return {k: v for k, v in stamp.items() if k not in VOLATILE}


def supply(source, case, black, *, signals_only=False, recorded=False):
    """One filter for actual inputs and normalized, content-addressed receipts.

    Restrict signals by allowlist so a new field cannot silently leak a world
    pose or actor label. Trusted plugins execute locally, outside a sandbox.
    """

    def subset(obj, names):
        return {k: obj[k] for k in names if k in obj}

    key = "jpeg_sha256" if recorded else "jpeg"
    camera = source["camera"]
    jpeg = black if case in ("black", "both") else camera[key]
    scan = None if case in ("withheld", "both") else source["lidar"]
    if not signals_only:
        return {**source, "camera": {**camera, key: jpeg}, "lidar": scan}
    packet = {
        **subset(source, ("protocol_version", "time_s", "tick")),
        "vehicle": {"bus": subset(source["vehicle"]["bus"], BUS)},
        "camera": {"stamp": subset(camera["stamp"], CAMERA), key: jpeg},
        "lidar": None if scan is None else subset(scan, SCAN),
    }
    if source.get("navigation") is not None:
        if not isinstance(source["navigation"], dict):
            raise RequestError("invalid navigation")
        packet["navigation"] = normalize_navigation(subset(source["navigation"], ("command", "target_point_m")))
    if source.get("signals") is not None:
        if not isinstance(source["signals"], dict):
            raise RequestError("invalid signal snapshot")
        packet["signals"] = {}
        for group, phase in source["signals"].items():
            if not isinstance(phase, dict) or "state" not in phase or "remaining_s" not in phase:
                continue
            remaining = finite_number(phase["remaining_s"], "remaining_s")
            if remaining < 0 or not isinstance(group, str):
                raise RequestError("invalid signal snapshot")
            packet["signals"][group] = dict(state=choice(phase["state"], "state", STATES), remaining_s=remaining)
    return packet


def observation_record(packet, black, case, signals_only=False):
    camera = packet["camera"]
    stamp = camera["stamp"]
    scan = packet["lidar"]
    supplied = supply(packet, case, black, signals_only=signals_only, recorded=True)
    scan_content = None
    if scan:
        # A changed simulation pose is not itself a changed measured return.
        scan_content = digest(encode({k: scan[k] for k in ("status", "ranges_m", "intensities")}))
    return dict(
        tick=packet["tick"],
        time_s=packet["time_s"],
        packet_sha256=digest(encode(packet)),
        camera_sequence=stamp["sequence"],
        camera_start_s=stamp["sample_start_s"],
        camera_delivery_s=stamp["delivery_time_s"],
        camera_sha256=camera["jpeg_sha256"],
        scan_sequence=scan["sequence"] if scan else None,
        scan_start_s=scan["sample_start_s"] if scan else None,
        scan_delivery_s=scan["delivery_time_s"] if scan else None,
        scan_sha256=scan_content,
        supplied_packet_sha256=digest(encode(supplied)),
        supplied_camera=supplied["camera"]["jpeg_sha256"],
        supplied_scan=None if supplied["lidar"] is None else scan_content,
        speed_mps=packet["vehicle"]["bus"]["speed_mps"],
    )


def _trial(engines, case, black, pictures, packets, signals_only):
    calls = []

    def factory():
        planner = engines.controller_factory()
        if not callable(planner):
            raise ValueError("the configured factory did not return a callable")

        def observe(observation):
            camera = observation["camera"]
            jpeg = camera["jpeg"]
            key = digest(jpeg)
            pictures.setdefault(key, jpeg)
            packet = stable(observation)
            packet["camera"] = dict(stamp=stable(camera["stamp"]), jpeg_sha256=key)
            if packet["lidar"] is not None:
                packet["lidar"] = stable(packet["lidar"])
            receipt = observation_record(packet, digest(black), case, signals_only)
            calls.append(receipt)
            packets.setdefault(receipt["packet_sha256"], encode(packet))
            return planner(supply(observation, case, black, signals_only=signals_only))

        return observe

    session = Session(replace(engines, controller_factory=factory), "collision", "cockpit")
    try:
        for _ in range(DURATION_MS // CONTROL_MS):
            session.advance({})
            if session.terminal:
                break
        trace = session.trace()
        return dict(
            observations=calls,
            commands=trace["actuation"],
            poses=trace["physics_samples"],
            terminal=session.terminal,
            contacts_s=[ev["time_s"] for ev in trace["events"] if ev["type"] == "chassis_collision"],
        )
    finally:
        session.close()


def _complete(run):
    return (
        run["terminal"] is None
        and len(run["poses"]) == 1 + DURATION_MS // PHYSICS_MS
        and len(run["commands"]) == len(run["observations"]) == DURATION_MS // CAMERA_PERIOD_MS
    )


def compare_input(reference, other, repeated):
    """Distinguish a changed command from changed motion and returned data."""
    frames = list(zip(reference["observations"], other["observations"]))
    commands = list(zip(reference["commands"], other["commands"]))
    positions = list(zip(reference["poses"], other["poses"]))
    complete = _complete(reference) and _complete(other)
    first_input = next(
        (
            a["time_s"]
            for a, b in frames
            if (a["supplied_camera"], a["supplied_scan"]) != (b["supplied_camera"], b["supplied_scan"])
        ),
        None,
    )
    decision = next(((a, b) for a, b in commands if a["value"] != b["value"]), None)
    requested = applied = None
    if decision:
        x, y = decision
        requested = x["generated_time_s"]
        if x["effective_time_s"] == y["effective_time_s"]:
            applied = x["effective_time_s"]
    pose = next((a["time_s"] for a, b in positions if a != b), None)
    n = len(frames) if requested is None else sum(a["time_s"] <= requested for a, _ in frames)
    prefix = n > 0 and all(a["packet_sha256"] == b["packet_sha256"] for a, b in frames[:n])
    if requested is not None and pose is not None and pose <= requested:
        prefix = False

    def later(channel):
        if pose is None:
            return None
        time, signature = channel + "_start_s", channel + "_sha256"
        return next(
            (
                a[channel + "_delivery_s"]
                for a, b in frames
                if a[time] is not None
                and a[time] >= pose
                and a[time] == b[time]
                and a[signature] != b[signature]
            ),
            None,
        )

    picture = later("camera")
    scan = later("scan")
    if not complete:
        kind = "incomplete"
    elif not repeated:
        kind = "unstable"
    elif not prefix or first_input is None or (requested is not None and first_input > requested):
        kind = "inconclusive"
    elif requested is None:
        kind = "same_commands" if pose is None else "inconclusive"
    elif applied is None or pose is None:
        kind = "commands_only" if pose is None else "inconclusive"
    elif pose <= applied:
        kind = "inconclusive"
    else:
        kind = "feedback_seen" if picture is not None or scan is not None else "pose_only"
    return dict(
        result=kind,
        complete=complete,
        common_deliveries=prefix,
        compared_decisions=n,
        changed_input_s=first_input,
        first_command_s=requested,
        effective_s=applied,
        first_pose_s=pose,
        later_camera_delivery_s=picture,
        later_scan_delivery_s=scan,
    )


def summarize(runs):
    reference = runs["reference"]
    repeated = _complete(reference) and reference == runs["repeat"]
    conditions = {name: compare_input(reference, runs[name], repeated) for name in CASES[2:]}
    return dict(
        repeated=repeated, complete=all(_complete(run) for run in runs.values()), conditions=conditions
    )


def collect(engines, identity, *, signals_only=False):
    if engines.controller_factory is None:
        raise ValueError("choose a trusted in-process controller")
    if engines.front_spawn is None:
        raise ValueError("no supported stationary lead vehicle position")
    status = engines.status
    camera = status["camera"]
    size = camera["width"], camera["height"]
    f = BytesIO()
    Image.new("RGB", size).save(f, "JPEG", quality=90)
    black = f.getvalue()
    pictures = {digest(black): black}
    packets = {}
    runs = {case: _trial(engines, case, black, pictures, packets, signals_only) for case in CASES}
    source = status["road"].get("source")
    report = dict(
        schema=SCHEMA,
        world=status["road"]["id"],
        version=status["road"]["manifest_sha256"],
        synthetic=isinstance(source, dict) and bool(source.get("synthetic")),
        name=engines.controller,
        identity=identity,
        signals_only=signals_only,
        simulator=status["physics"]["backend"],
        camera={
            k: camera[k]
            for k in (
                "provider",
                "width",
                "height",
                "appearance_sha256",
                "asset_sha256",
                "checkpoint_sha256",
                "rasterize_mode",
                "scenery_sha256",
                "backend", "runtime", "codec", "gpu", "source_sha256", "binary_sha256",
                "cuda_driver", "cuda_toolkit", "opengl", "checkpoint_format", "field_input",
                "gsplat", "torch", "mesh_color_samples",
            )
            if k in camera
        },
        beams=status["lidar"]["beams"],
        black_sha256=digest(black),
        duration_s=DURATION_MS / 1000,
        dt=PHYSICS_MS / 1000,
        control_step_s=CONTROL_MS / 1000,
        delay_s=ACTUATOR_DELAY_MS / 1000,
        runs=runs,
        summary=summarize(runs),
    )
    return report, pictures, packets


def archive(report, pictures, packets):
    """Deduplicate bytes by content. Operators can inspect records without running HTML."""
    joined = BytesIO()
    index = {}
    for key, raw in sorted(pictures.items()):
        index[key] = [joined.tell(), len(raw)]
        joined.write(raw)
    buffer = BytesIO()
    with ZipFile(buffer, "w") as inputs:
        for key, raw in sorted(packets.items()):
            inputs.writestr(ZipInfo(key + ".json"), raw, compress_type=ZIP_DEFLATED)
    files = {
        "policy.json": encode(report),
        "pictures.bin": joined.getvalue(),
        "inputs.zip": buffer.getvalue(),
    }
    files["index.json"] = encode(
        dict(schema=SCHEMA, images=index, sha256={n: digest(v) for n, v in files.items()})
    )
    if sum(map(len, files.values())) + 1024 > MAX_ARCHIVE:
        raise ValueError("controller evidence too large, reduce the camera resolution")
    result = BytesIO()
    with ZipFile(result, "w") as out:
        for path, value in files.items():
            out.writestr(ZipInfo(path), value)
    return result.getvalue()


def render(web, raw):
    return standalone(web, raw, "policy", ["world.js", "review-io.js", "policy-io.js", "policy.js"])
