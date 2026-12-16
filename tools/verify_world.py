"""Run the same two state-feedback policies twice in independent local processes.

No HTTP server or raw driving corpus is required. Only open trusted packages.
Use --world assets/generated/worlds/test-range for the CPU fixture.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(world_path, override, *, dynamics_only=False):
    from roadworld.engines import open_dynamics, open_engines
    from roadworld.protocol import RequestError
    from roadworld.replay import ComparisonStopped, compare
    from roadworld.worlds import World

    if dynamics_only:
        engines = open_dynamics(world_path)
        status = engines.status
    else:
        engines, status = open_engines(world_path, None, None, None, 60)
        if not status["ready"]:
            raise RuntimeError(status["error"])
    world = World(status["road"]["id"], status, engines)
    settings = dict(override)
    try:
        settings = {**world.proposed(override.get("path")), **override}
        return compare(world, {"maneuver": settings})
    except ComparisonStopped as error:
        return error.report
    except RequestError as error:
        return dict(
            schema="roadworld.failed_comparison.v1",
            world=world.key,
            version=world.version,
            inputs=settings,
            error=str(error),
            status=error.status,
        )


def verify(world, directory, settings, *, dynamics_only=False):
    from roadworld.scene import file_sha256
    from roadworld.physics import library_path

    directory.mkdir(parents=True, exist_ok=False)
    conditions = dict(
        world_manifest_sha256=file_sha256(world / "manifest.json"),
        physx_library_sha256=file_sha256(library_path()),
        dynamics_only=dynamics_only,
        overrides=settings,
        code_sha256={
            name: file_sha256(ROOT / name)
            for name in (
                "tools/verify_world.py",
                "roadworld/engines.py",
                "roadworld/scene.py",
                "roadworld/maneuver.py",
                "roadworld/route.py",
                "roadworld/runtime.py",
                "roadworld/replay.py",
                "roadworld/physx_adapter.py",
                "roadworld/physics.py",
            )
        },
    )
    (directory / "input.json").write_text(json.dumps(conditions, indent=2) + "\n", encoding="utf-8")
    outputs = []
    for index in (1, 2):
        destination = directory / f"run-{index}.json"
        with (directory / f"run-{index}.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--world",
                    str(world),
                    "--out",
                    str(destination),
                    "--worker",
                    *(["--dynamics-only"] if dynamics_only else []),
                    "--params",
                    json.dumps(settings, allow_nan=False),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        outputs.append(destination.read_bytes())
    report = json.loads(outputs[0])
    same = outputs[0] == outputs[1]
    summary = {
        **conditions,
        "output_sha256": [sha256(r).hexdigest() for r in outputs],
        "identical": same,
        "world": report["world"],
        "inputs": report["inputs"],
        "completed": "error" not in report,
    }
    if "error" in report:
        summary.update(error=report["error"], status=report["status"])
        if "failed_case" in report:
            trial = report["runs"][report["failed_case"]]
            summary.update(
                failed_case=report["failed_case"],
                termination=report["termination"],
                time_s=report["time_s"],
                samples=len(trial["frames"]),
                events=trial["events"],
                trajectory_sha256=trial["trajectory_sha256"],
            )
    else:
        summary.update(
            matched_prefix_samples=report["matched_prefix_samples"],
            gap_basis=report["gap_basis"],
        )
        summary["runs"] = {}
        for key, result in report["runs"].items():
            frames = result["frames"]
            summary["runs"][key] = {k: v for k, v in result.items() if k != "frames"}
            summary["runs"][key].update(samples=len(frames), time_s=[frames[0]["t"], frames[-1]["t"]])
            if not all(abs(f["t"] - i * report["dt"]) < 1e-7 for i, f in enumerate(frames)):
                raise ValueError("irregular time base")
            if not all(
                abs(event["time_s"] - frames[round(event["time_s"] / report["dt"])]["t"]) < 1e-7
                for event in result["events"]
            ):
                raise ValueError("event missing from the physics timeline")
    blob = json.dumps(summary, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    (directory / "summary.json").write_text(blob, encoding="utf-8")
    print(blob)
    if not same or conditions["world_manifest_sha256"] != report["version"]:
        raise RuntimeError("the repetitions or road package identity differ")
    return summary["completed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory, never overwritten")
    parser.add_argument(
        "--dynamics-only",
        action="store_true",
        help="validate the road and run the state policies without loading cameras, weights or a scanner",
    )
    parser.add_argument(
        "--params",
        default="{}",
        help='parameter overrides as JSON, for example {"offset_m":3.5}',
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    opts = parser.parse_args()
    settings = json.loads(opts.params)
    if not isinstance(settings, dict):
        parser.error("--params must be a JSON object")
    if opts.worker:
        report = run(opts.world, settings, dynamics_only=opts.dynamics_only)
        with opts.out.open("x", encoding="utf-8") as out:
            json.dump(report, out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    elif not verify(opts.world, opts.out, settings, dynamics_only=opts.dynamics_only):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
