"""Bind a local, verified esmini run pair and registration control to one specific road version."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.engines import _check_road_files
from roadworld.scene import RoadSurface, file_sha256


def convert(directory, package):
    raw = (package / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    verified = _check_road_files(package.resolve(), manifest)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    digests = summary["sha256"]
    if digests["manifest.json"] != sha256(raw).hexdigest():
        raise ValueError("world manifest differs from the verified package")
    for key in (manifest["calibration"], manifest["contact"]["mesh"], manifest["contact"]["coverage"]):
        if verified[key] != digests[key]:
            raise ValueError(f"road mismatch: {key}")
    for name in ("approach", "early_brake", "shifted", "approach-repeat", "early_brake-repeat"):
        path = directory / (name + ".csv")
        if digests[path.name] != file_sha256(path):
            raise ValueError(f"modified trajectory: {name}")
    for name in ("approach", "early_brake"):
        if digests[f"{name}.csv"] != digests[f"{name}-repeat.csv"]:
            raise ValueError("repeat differs from primary trace")
    reg = summary["registration"]
    heading = reg["heading_rad"]
    surface = RoadSurface(package / manifest["contact"]["coverage"])
    dt = summary["dt_s"]
    e = [math.cos(heading), math.sin(heading)]

    def series(key, result):
        with (directory / (key + ".csv")).open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))

        def col(k):
            return np.array([float(row[k]) for row in rows])

        t = np.arange(1, len(rows) + 1) * dt
        if len(rows) != result["ticks"] or not np.allclose(t, col("time_s"), atol=1e-8, rtol=0.0):
            raise ValueError(f"inconsistent clock: {key}")

        # The row's host orientation/feedback precede the completed physics step.
        # The last available attitude is held for the final display sample only.
        def after(k):
            return np.r_[col(k)[1:], col(k)[-1]]

        rotations = Rotation.from_euler(
            "ZYX", np.c_[after("ego_yaw_rad"), after("ego_pitch_rad"), after("ego_roll_rad")]
        )
        ax, ay = col("ego_after_x_m"), col("ego_after_y_m")
        xy = np.c_[ax, ay] + rotations.as_matrix()[:, :2, 0] * 1.59
        ground = surface.heights(xy)[0]
        if not np.isfinite(ground).all():
            raise ValueError("missing support for replay vehicle")
        ego = np.c_[xy, ground + 0.54, rotations.as_quat()]
        b = Rotation.from_euler("z", col("npc_box_yaw_rad"))
        center = np.c_[col("npc_box_x_m"), col("npc_box_y_m"), col("npc_box_bottom_m")]
        rear = center - b.apply(np.c_[col("npc_center_x_m"), col("npc_center_y_m"), np.zeros(len(rows))])
        gap = (rear[:, :2] - np.c_[ax, ay]) @ e
        if not math.isclose(float(min(gap)), result["min_same_tick_gap_m"], abs_tol=1e-7):
            raise ValueError("gap did not reproduce")
        npc = np.c_[center + [0, 0, half[2]], b.as_quat()]
        events = []
        if key == "early_brake":
            events.append(dict(type="brake_applied", time_s=summary["config"]["early_brake_s"]))
        if result["triggers_s"]:
            events.extend(
                [
                    dict(type="below", time_s=result["first_same_tick_below_tick"] * dt),
                    dict(type="cutin_trigger", time_s=round(result["triggers_s"][0], 8)),
                    dict(type="cross", time_s=round(result["crossing"]["time_s"], 8)),
                    dict(type="cutin_complete", time_s=round(result["cut_in_action_states"][-1][0], 8)),
                ]
            )
        frames = [
            dict(
                t=round(at, 8),
                ego=a.tolist(),
                npc=n.tolist(),
                gap=d,
                speed=v,
                brake=brake,
                throttle=throttle,
                contacts=int(wheels),
            )
            for at, a, n, d, v, brake, throttle, wheels in zip(
                t,
                ego,
                npc,
                gap,
                after("ego_host_speed_mps"),
                col("brake"),
                col("throttle"),
                col("ego_contact_count"),
            )
        ]
        if result.get("collision"):
            raise ValueError("the imported format does not include full collision events")
        # Preserve what the host actually sent and the completed-step
        # measurements. Never reconstruct an axle from a display mesh.
        for i, frame in enumerate(frames):
            frame.update(
                ego_rear_xy=[ax[i], ay[i]],
                npc_rear_xy=rear[i, :2].tolist(),
                feed_gap_m=float(rows[i]["gap_m"]),
                steering_rad=float(rows[i]["steering_rad"]),
            )
        return dict(
            frames=frames,
            events=events,
            min_gap=min(gap),
            trajectory_sha256=digests[key + ".csv"],
            termination="scenario_complete",
        )

    with (directory / "approach.csv").open(encoding="utf-8") as stream:
        initial = next(csv.DictReader(stream))
    half = [float(initial["npc_half_length_m"]), float(initial["npc_half_width_m"]), 0.75]
    runs = {key: series(key, summary[key]) for key in ("approach", "early_brake")}
    control = summary["shifted_left_1m_control"]
    shifted = series("shifted", control)
    prefix = round(summary["config"]["early_brake_s"] / dt)
    if not summary["same_before_braking"] or not all(
        a["ego"] == b["ego"] and a["npc"] == b["npc"]
        for a, b in zip(runs["approach"]["frames"][:prefix], runs["early_brake"]["frames"][:prefix])
    ):
        raise ValueError("different pre-braking states")
    return dict(
        schema="roadworld.comparison.v1",
        world=manifest["id"],
        version=sha256(raw).hexdigest(),
        kind="registered",
        scenario="cutin",
        simulator="PhysX + esmini",
        policy="host",
        inputs=summary["config"],
        matched_prefix_samples=prefix,
        dt=dt,
        physics_step_s=dt,
        gap_basis="rear_axles",
        actor_half_extents=half,
        runs=runs,
        evidence=dict(
            registration=reg,
            summary_sha256=file_sha256(directory / "summary.json"),
            digests=digests,
            original=summary["approach"]["crossing"],
            shifted=control["crossing"],
            trigger_lag_s=summary["approach"]["trigger_lag_s"],
            shifted_trigger_s=control["triggers_s"][0],
            shift_m=1.0,
            shifted_track=[[f["t"], *f["npc"][:3]] for f in shifted["frames"]],
            shifted_measurements=[
                dict(
                    t=f["t"],
                    ego_rear_xy=f["ego_rear_xy"],
                    npc_rear_xy=f["npc_rear_xy"],
                    gap=f["gap"],
                    feed_gap_m=f["feed_gap_m"],
                )
                for f in shifted["frames"]
            ],
            shifted_lag_s=control["trigger_lag_s"],
            pose="Ego XY from rear axle plus 1.59 m, Z from mesh + 0.54 m. Last attitude held. "
            "NPC height 1.50 m from the reference vehicle. Display poses only.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--verified", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("assets/generated/evidence"))
    opts = parser.parse_args()
    doc = convert(opts.verified, opts.world)
    opts.out.mkdir(parents=True, exist_ok=True)
    target = opts.out / (doc["version"] + ".json")
    blob = json.dumps(doc, allow_nan=False, separators=(",", ":"))
    if not target.exists():
        target.write_text(blob, encoding="utf-8")
    elif target.read_text(encoding="utf-8") != blob:
        raise FileExistsError(f"another report is registered at {target}")
    print(target)
