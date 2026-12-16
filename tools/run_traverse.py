"""Run one complete unteleported, state-feedback traversal through a road package."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from roadworld.engines import open_dynamics
from roadworld.path_driver import PathDriver
from roadworld.runtime import ACTUATOR_DELAY_MS, CONTROL_MS, PHYSICS_MS, Session
from roadworld.scene import RoadSurface, file_sha256
from roadworld.traversal import DECISION_COLUMNS, SAMPLE_COLUMNS, decision, initialise, sample


def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def ranges(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [[int(i), int(j)] for i, j in zip(np.flatnonzero(edges > 0), np.flatnonzero(edges < 0))]


def run(engines, start, end, speed, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    route = engines.route
    driver = PathDriver(route, end_m=end, cruise_mps=speed)
    local = initialise(engines, start, end)
    samples, decisions, wheels = [], [], []
    trail = output / "progress.txt"

    def capture(session):
        state, centres = sample(session)
        samples.append(state)
        wheels.append(centres)

    begin = time.monotonic()
    session = Session(local, "solo", sensors=False, on_physics_sample=capture)
    limit = math.ceil((max(45., (end-start)/min(3., speed*.45) + 30.)) * 1000/CONTROL_MS)
    finish = "time_limit"
    with trail.open("w") as events:
        try:
            for i in range(limit):
                p = driver.measure(session.vehicle["position"])
                command = driver.drive(session.vehicle, p)
                decisions.append(decision(session.elapsed_ms, p, command))
                if i % 500 == 0:
                    print(i, f"{session.elapsed_ms/1000:.2f} s", f"{p.metres:.2f} m",
                          f"offset {p.lateral_m:.3f} m", f"speed {session.vehicle['speed']:.2f} m/s",
                          file=events, flush=True)
                if p.metres >= end and session.vehicle["speed"] < .06:
                    finish = "stopped_after_end"
                    break
                session.advance({"control": command})
                if session.terminal:
                    finish = session.terminal
                    break
        except (ValueError, RuntimeError) as exc:
            finish = str(exc)
        finally:
            session.close()
    if not decisions or not samples:
        raise ValueError(f"Traversal produced no trajectory: {finish}")

    s = np.asarray(samples, "<f8")
    d = np.asarray(decisions, "<f8")
    w = np.asarray(wheels, "<f8")
    np.savez_compressed(output/"trace.npz", physics=s, decisions=d, wheel_centres=w)
    ground = getattr(engines.height_at, "__self__", None)
    validity = {}
    if isinstance(ground, RoadSurface):
        z, _ = ground.heights(s[:,1:3])
        wz, _ = ground.heights(w[:,:,:2])
        validity = dict(
            no_centre_support=ranges(~np.isfinite(z)),
            no_wheel_centre_support=[ranges(~np.isfinite(wh)) for wh in wz.T],
        )
    j = int(np.argmax(np.abs(d[:,2])))
    clock = np.searchsorted(d[:,0] + ACTUATOR_DELAY_MS, s[1:,0] - PHYSICS_MS, side="right")
    nominal = np.vstack([np.zeros((1,3)), d[:,[6,7,5]]])
    report = dict(
        schema="roadworld.traverse.v1", finish=finish,
        world=local.status.get("road", {}).get("id"),
        world_version=local.status.get("road", {}).get("manifest_sha256"),
        start_m=start, target_m=end, requested_cruise_mps=speed, stopped_station_m=float(d[-1,1]),
        travelled_xy_m=float(np.linalg.norm(np.diff(s[:,1:3], axis=0), axis=1).sum()),
        simulation_s=float(s[-1,0]/1000), wall_s=time.monotonic()-begin,
        timing_ms=dict(physics=PHYSICS_MS, control=CONTROL_MS, actuation=ACTUATOR_DELAY_MS),
        unexpected_actuation_samples=int(np.any(s[1:,12:15]!=nominal[clock],axis=1).sum()),
        max_abs_crosstrack_m=float(abs(d[j,2])), worst_station_m=float(d[j,1]),
        p95_abs_crosstrack_m=float(np.percentile(abs(d[:,2]),95)),
        max_mps=float(s[:,8].max()), end_mps=float(s[-1,8]),
        physics_samples=len(s), decisions=len(d),
        physics_columns=SAMPLE_COLUMNS, decision_columns=DECISION_COLUMNS,
        wheel_order=["front_left", "front_right", "rear_left", "rear_right"],
        wheel_query_miss=ranges((s[:,15]!=15) & (s[:,0] > 0)),
        wheel_separation=ranges((s[:,16]!=15) & (s[:,0] > 0)),
        chassis_contacts=ranges(s[:,17]>0),
        step_anomalies=ranges(np.diff(s[:,0]) != PHYSICS_MS),
        physics_sha256=checksum(s), decisions_sha256=checksum(d), wheel_centres_sha256=checksum(w),
        trace_sha256=file_sha256(output/"trace.npz"),
        **validity,
    )
    (output/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("world", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--speed", type=float, default=10.0)
    args = p.parse_args()
    engines = open_dynamics(args.world)
    if engines.route is None:
        p.error("A directed reference route is required")
    start = args.start if args.start is not None else float(engines.route.s[0])
    end = args.end if args.end is not None else engines.route.end
    result = run(engines, start, end, args.speed, args.out)
    print(json.dumps(result, indent=2))
    if result["finish"] != "stopped_after_end":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
