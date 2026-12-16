"""Measure a real task from request to controller delivery, without a browser.

The pressure on wall time is independent of simulated sensor time. Each request
advances one camera period including the configured physics and laser samples.
There is no frame coalescing or dropped work to catch up to a requested rate.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import gc
import platform
import re
from io import BytesIO
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from roadworld.engines import (
    _camera_calibration,
    open_engines,
    REFERENCE_CHASSIS_CLEARANCE_M,
)
from roadworld.protocol import VehicleControl
from roadworld.runtime import (
    Session,
    CAMERA_PERIOD_MS,
    CAMERA_EXPOSURE_MS,
    CAMERA_DELAY_MS,
    CONTROL_MS,
    PHYSICS_MS,
)
from roadworld.scene import file_sha256
from roadworld.scheduling import sensor_batches

SCHEMA = "roadworld.camera-benchmark.v1"


def optics(package, width):
    """Same 90 degree horizontal FoV at each size, original pose on the vehicle."""
    manifest = json.loads((package / "manifest.json").read_bytes())
    spawn = manifest["spawn"]
    offset = spawn["road_z_m"] + REFERENCE_CHASSIS_CLEARANCE_M - spawn["recorded_ego_origin_z_m"]
    config, _ = _camera_calibration(manifest, package, None, width, offset)
    height = width * 9 // 16
    config.update(
        height=height,
        K=[
            [width * 0.5, 0.0, width * 0.5],
            [0.0, width * 0.5, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
    )
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in config.items()}


def distribution(values):
    if not values or not np.isfinite(values).all():
        raise ValueError("expected a complete timing series")
    p50, p95, p99, peak = np.percentile(values, [50, 95, 99, 100], method="linear")
    return dict(
        median_ms=float(p50),
        p95_ms=float(p95),
        p99_ms=float(p99),
        max_ms=float(peak),
        floor_p95_ms=sorted(values)[math.floor(0.95 * (len(values) - 1))],
    )


def summarize(rows, count, hz):
    if len(rows) != count:
        raise ValueError("incomplete camera benchmark")
    ids = [r["sequence"] for r in rows]
    callback = [r["arrived_ms"] for r in rows]
    elapsed = rows[-1]["completed_ms"] - rows[0]["start_ms"]
    if elapsed <= 0:
        raise ValueError("missing end of measured window")
    latency = [r["arrived_ms"] - r["start_ms"] for r in rows]
    positions = np.array([r["position_m"] for r in rows])
    return dict(
        requests=count,
        received=len(set(ids)),
        duplicates=count - len(set(ids)),
        gaps=sum(max(0, b - a - 1) for a, b in zip(ids, ids[1:])),
        inversions=sum(b < a for a, b in zip(ids, ids[1:])),
        unique_images=len({r["sha256"] for r in rows}),
        request_hz=count * 1000 / elapsed,
        tick_hz=(count - 1) * 1000 / (rows[-1]["start_ms"] - rows[0]["start_ms"]),
        elapsed_ms=elapsed,
        arrivals_in_window=sum(rows[0]["start_ms"] <= t < rows[-1]["completed_ms"] for t in callback),
        callback_hz=(count - 1) * 1000 / (callback[-1] - callback[0]),
        within_target_period=sum(0 <= v <= 1000 / hz for v in latency) if hz else None,
        within_50ms=sum(0 <= v <= 50 for v in latency),
        within_30hz=sum(0 <= v <= 1000 / 30 for v in latency),
        displacement_m=float(np.linalg.norm(positions[-1] - positions[0])),
        camera=distribution([r["camera_ms"] for r in rows]),
        callback=distribution(latency),
        advance=distribution([r["returned_ms"] - r["start_ms"] for r in rows]),
    )


def _wait(deadline):
    # Relative pacing, no catch-up bursts. Keep the final scheduling guard
    # under 500 microseconds (at most 1.5% of one logical CPU at 30 Hz).
    delta = deadline - time.perf_counter()
    if delta > 0.0005:
        time.sleep(delta - 0.0005)
    while time.perf_counter() < deadline:
        pass


def window(engine, out, *, moving, warm, count, hz, validate=True):
    """Time callback entry, before reading the JPEG. Never advance from a worker."""
    if not 2 <= count <= 10000 or not 0 <= warm <= 1000 or not 0 <= hz <= 1000:
        raise ValueError("bad measurement size or rate")
    if CAMERA_PERIOD_MS % CONTROL_MS:
        raise ValueError("expected integral control periods")
    fixed = None if moving else engine.inspect_camera()
    host = engine.status["camera"]
    size = host["width"], host["height"]
    results = []
    delivered = []
    timings = []
    integral = 0.0

    def capture(stamp, ego, actor, view, wheels, **options):
        start = time.perf_counter()
        data = engine.render_camera(stamp, ego, actor, view if moving else fixed, wheels, **options)
        timings.append((time.perf_counter() - start) * 1000)
        return data

    def receive(signal):
        nonlocal integral
        delivered.append((time.perf_counter(), signal["camera"], signal["time_s"]))
        if not moving:
            return VehicleControl(brake=1.0)
        # Keep a short moving window even on compact roads. This tests the
        # sensor/consumer path, not image-based lane keeping.
        error = 1.5 - signal["vehicle"]["bus"]["longitudinal_speed_mps"]
        integral = min(0.56, max(-0.15, integral + 0.08 * error))
        effort = 0.35 * error + integral
        return VehicleControl(
            throttle=min(0.69, max(0.0, effort)),
            brake=min(0.43, max(0.0, -effort)),
        )

    run = replace(
        engine,
        controller="camera-benchmark",
        controller_factory=lambda: receive,
        render_camera=capture,
    )
    session = Session(run, "solo", "cockpit")
    origin = time.perf_counter()
    period = 1 / hz if hz else 0.0

    def ms(t):
        return (t - origin) * 1000

    try:
        for i in range(warm + count):
            start = time.perf_counter()
            state = session.advance(dict(steps=CAMERA_PERIOD_MS // CONTROL_MS, observations="all"))
            end = time.perf_counter()
            if session.terminal or len(timings) != 1 or len(delivered) != 1:
                raise RuntimeError(f"frame {i} did not reach controller exactly once: {state['status']}")
            when, packet, tick_s = delivered.pop()
            data = packet["jpeg"]
            stamp = packet["stamp"]
            if stamp["sequence"] != i + 1 or (stamp["width"], stamp["height"]) != size:
                raise ValueError("unexpected camera sequence or size")
            if stamp["delivery_time_s"] > tick_s or not start <= when <= end:
                raise ValueError("camera data arrived outside its time window")
            if not moving and not np.array_equal(stamp["world_from_camera"], fixed):
                raise ValueError("fixed viewpoint moved")
            if validate:
                with Image.open(BytesIO(data), formats=("JPEG",)) as image:
                    if image.size != size:
                        raise ValueError("JPEG dimensions changed")
                    image.verify()
            row = dict(
                sequence=stamp["sequence"],
                camera_ms=timings.pop(),
                start_ms=ms(start),
                arrived_ms=ms(when),
                returned_ms=ms(end),
                simulation_s=tick_s,
                delivered_s=stamp["delivery_time_s"],
                position_m=np.asarray(stamp["world_from_camera"])[:3, 3].tolist(),
                world_from_camera=stamp["world_from_camera"],
                visible=stamp["actor_visible_pixels"],
                sha256=hashlib.sha256(data).hexdigest(),
                size=len(data),
            )
            results.append(row)
            if i == warm:
                (out / "first.jpg").write_bytes(data)
            if i == warm + count - 1:
                (out / "last.jpg").write_bytes(data)
            if hz:
                _wait(start + period)
            row["completed_ms"] = ms(time.perf_counter())
    finally:
        session.close()
        (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    summary = summarize(results[warm:], count, hz)
    if moving and summary["displacement_m"] <= 0:
        raise ValueError("vehicle never moved")
    return dict(
        mode="moving" if moving else "fixed",
        wall_target_hz=hz,
        warmup=warm,
        initial_request_ms=results[0]["returned_ms"] - results[0]["start_ms"],
        **summary,
    )


def measure(
    world,
    out,
    *,
    width=1920,
    moving=False,
    hz=20.0,
    warm=48,
    count=160,
    appearance_dir=None,
    azimuth_steps=60,
):
    out.mkdir(parents=True, exist_ok=False)
    config = out / "pinhole.json"
    config.write_text(json.dumps(optics(world, width), indent=2) + "\n")
    started = time.perf_counter()
    engine, status = open_engines(world, None, config, width, azimuth_steps, appearance_dir=appearance_dir)
    ready = (time.perf_counter() - started) * 1000
    if engine is None:
        raise RuntimeError(status.get("error", "camera failed to load"))
    info = dict(
        schema=SCHEMA,
        world=status["road"]["id"],
        version=status["road"]["manifest_sha256"],
        sensor=status["camera"],
        benchmark_sha256=file_sha256(Path(__file__)),
        load_and_smoke_ms=ready,
        physics_ms=PHYSICS_MS,
        simulated_camera_period_ms=CAMERA_PERIOD_MS,
        control_ms=CONTROL_MS,
        scanner_columns=azimuth_steps,
        scanner_beams=status["lidar"]["beams"],
        python=platform.python_version(),
        cyclic_gc=gc.isenabled(),
        cadence="relative periods, 500 us wakeup guard" if hz else "unpaced",
        calibration_sha256=file_sha256(config),
        consumer="in-process Python controller, JPEG before decoding",
        scene="single ego, cockpit" if moving else "fixed optical pose, ego held on brakes",
    )
    info["sensor"] = {k: v for k, v in info["sensor"].items() if k != "checkpoint"}
    (out / "setup.json").write_text(json.dumps(info, indent=2) + "\n")
    with sensor_batches(status["lidar"]["beams"]) as limits:
        result = window(engine, out, moving=moving, warm=warm, count=count, hz=hz)
    report = dict(info, **result, gc_thresholds=limits, frames_sha256=file_sha256(out / "frames.jsonl"))
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def check(folder):
    """Recompute stored measurements without loading a model, controller or GPU."""
    from roadworld.camera import _rigid_transform

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    summary = json.loads((folder / "summary.json").read_bytes())
    setup = json.loads((folder / "setup.json").read_bytes())
    require(setup["schema"] == SCHEMA and all(summary[k] == v for k, v in setup.items()), "setup mismatch")
    cam = setup["sensor"]
    require(
        cam["runtime"] == "gpu" and cam["codec"] == "nvJPEG" and cam["ready"] is True,
        "expected a live GPU sensor",
    )
    require(
        all(
            re.fullmatch("[0-9a-f]{64}", v)
            for v in (
                cam["binary_sha256"],
                cam["source_sha256"],
                setup["version"],
                setup["benchmark_sha256"],
            )
        ),
        "missing source identity",
    )
    k = json.loads((folder / "pinhole.json").read_bytes())
    w, h = cam["width"], cam["height"]
    require(
        w in (960, 1920, 3840)
        and h == w * 9 // 16
        and (w, h) == (k["width"], k["height"])
        and k["K"] == [[w / 2, 0, w / 2], [0, w / 2, h / 2], [0, 0, 1]],
        "expected the 90-degree benchmark camera",
    )
    require(summary["calibration_sha256"] == file_sha256(folder / "pinhole.json"), "camera changed")
    path = folder / "frames.jsonl"
    require(summary["frames_sha256"] == file_sha256(path), "receipts changed")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    warm = summary["warmup"]
    count = summary["requests"]
    hz = summary["wall_target_hz"]
    require(
        0 <= warm <= 1000 and 2 <= count <= 10000 and 0 <= hz <= 1000 and len(rows) == warm + count,
        "invalid sample window",
    )
    require(
        setup["simulated_camera_period_ms"] == CAMERA_PERIOD_MS
        and setup["physics_ms"] == PHYSICS_MS
        and setup["control_ms"] == CONTROL_MS
        and setup["scanner_beams"] == 8 * setup["scanner_columns"],
        "sensor timing or configuration changed",
    )
    require(summary["mode"] in ("moving", "fixed"), "unknown mode")
    for i, row in enumerate(rows):
        start, end = row["start_ms"], row["completed_ms"]
        require(
            row["sequence"] == i + 1
            and 0 <= start < row["arrived_ms"] <= row["returned_ms"] <= end
            and (not i or rows[i - 1]["completed_ms"] <= start)
            and 0 < row["camera_ms"] <= row["arrived_ms"] - start + 1e-6,
            "invalid or out-of-order measurement",
        )
        require(not hz or end - start >= 1000 / hz - 1e-6, "early catch-up request")
        require(
            math.isclose(
                row["delivered_s"], (i * CAMERA_PERIOD_MS + CAMERA_EXPOSURE_MS + CAMERA_DELAY_MS) / 1000
            )
            and math.isclose(row["simulation_s"], (i * CAMERA_PERIOD_MS + CONTROL_MS) / 1000),
            "incorrect sensor or controller time",
        )
        pose = _rigid_transform(row["world_from_camera"], "camera pose")
        require(np.array_equal(pose[:3, 3], row["position_m"]), "incorrect camera position")
        require(
            summary["mode"] == "moving" or row["world_from_camera"] == rows[0]["world_from_camera"],
            "fixed camera moved",
        )
        require(row["size"] > 0 and re.fullmatch("[a-f0-9]{64}", row["sha256"]), "bad delivery receipt")
    for stem, row in (("first", rows[warm]), ("last", rows[-1])):
        frame = folder / (stem + ".jpg")
        require(
            file_sha256(frame) == row["sha256"] and frame.stat().st_size == row["size"], "sample changed"
        )
        with Image.open(frame, formats=("JPEG",)) as im:
            require(im.size == (w, h), "invalid JPEG size")
            im.load()
    results = summarize(rows[warm:], count, hz)
    require(summary["mode"] != "moving" or results["displacement_m"] > 0, "vehicle never moved")
    require(
        all(summary[k] == v for k, v in results.items())
        and summary["initial_request_ms"] == rows[0]["returned_ms"] - rows[0]["start_ms"],
        "summary differs from the original receipts",
    )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--world", type=Path)
    target.add_argument("--check", type=Path, help="audit an existing output directory offline")
    p.add_argument("--out", type=Path, help="new directory for --world")
    p.add_argument("--appearance-dir", type=Path)
    p.add_argument("--width", type=int, choices=(960, 1920, 3840), default=3840)
    view = p.add_mutually_exclusive_group()
    view.add_argument("--moving", action="store_true", default=True, help="drive with the cockpit camera (default)")
    view.add_argument("--fixed", action="store_false", dest="moving", help="stationary camera diagnostics")
    p.add_argument(
        "--hz",
        type=float,
        default=30.0,
        help="wall-clock requests per second, 0 for unpaced",
    )
    p.add_argument("--warm", type=int, default=35)
    p.add_argument("--count", type=int, default=90)
    p.add_argument("--azimuth-steps", type=int, default=60)
    options = vars(p.parse_args())
    path = options.pop("check")
    if path is not None and options["out"] is not None:
        p.error("--check does not write any files")
    if path is None and options["out"] is None:
        p.error("specify --out with --world")
    try:
        result = check(path) if path is not None else measure(**options)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        p.exit(1, f"Camera benchmark failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
