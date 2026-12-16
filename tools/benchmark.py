"""Run, resume, audit or independently replay a versioned traffic evaluation.

Examples:
  python -m tools.benchmark run --scene traffic.json --worlds-dir library --out experiment --mirror --scan
  python -m tools.benchmark resume experiment --worlds-dir library
  python -m tools.benchmark audit experiment/evidence.zip [--worlds-dir library]
"""

import argparse
from pathlib import Path
import json
import signal
import sys
from zipfile import BadZipFile

from roadworld.bench_audit import audit
from roadworld.bench_plan import SCHEMA, reference
from roadworld.bench_store import Store, read
from roadworld.components import resolve_component
from roadworld.protocol import fields
from roadworld.scan_example import controller
from roadworld.tracks import SCENE
from tools.verify_transfer import inventory


def plan_for(args, packages):
    if args.plan:
        if args.mirror or args.scan or args.repeats or args.world:
            raise ValueError("Use the exact world list, layouts, repeats and scan settings from --plan")
        return read(args.plan)
    doc = read(args.scene)
    fields(doc, ("schema", "world", "version", "traffic"))
    if doc.get("schema") != SCENE:
        raise ValueError("Choose a scene exported by the traffic editor")
    return dict(
        schema=SCHEMA,
        origin=dict(id=doc["world"], version=doc["version"]),
        traffic=doc["traffic"],
        worlds=[reference(packages[key]) for key in (args.world or sorted(packages))],
        mirror=args.mirror,
        scan=args.scan,
        repeats=args.repeats if args.repeats is not None else 2,
    )


def run(args):
    # Explicit trust boundary. A file, archive or browser request cannot ask
    # the program to import its provider. No source code is bundled.
    factory = controller
    if args.range_controller:
        if not args.worlds_dir:
            raise ValueError("Provider selection only applies to native runs")
        config = {"control_source": {"provider": args.range_controller}}
        _, factory, _ = resolve_component(config, "control_source")
        if not factory:
            raise ValueError("Use a module:factory provider")
    packages = inventory(args.worlds_dir) if args.worlds_dir else None
    if args.task == "audit":
        return audit(args.archive, packages, factory=factory)
    resume = args.task == "resume"
    plan = read(args.out / "plan.json") if resume else plan_for(args, packages)
    if args.range_controller and not plan.get("scan"):
        raise ValueError("An explicit range controller requires --scan or a range-enabled plan")
    store = Store(args.out, plan, packages, factory=factory, resume=resume)

    def report(row):
        print(
            f"[{len(store.records)}/{len(store.jobs)}]",
            store.spec["scenarios"][row["row"]]["road"],
            "mirror" if store.spec["scenarios"][row["row"]]["reflected"] else "original",
            store.spec["conditions"][row["column"]]["name"],
            row["status"],
            row.get("end_ms", "-"),
            file=sys.stderr,
            flush=True,
        )

    interrupted = False

    def pause(*_):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, pause)
    try:
        store.run(pause=lambda: interrupted, on_result=report)
    finally:
        signal.signal(signal.SIGINT, previous)
    if len(store.records) < len(store.jobs):
        return dict(paused=True, finished=len(store.records), total=len(store.jobs))
    path = store.root / "evidence.zip"
    if not path.exists():
        tmp = store.root / "evidence.tmp"
        if tmp.exists() and resume and tmp.is_file() and not tmp.is_symlink():
            # Do not overwrite even an incomplete prior export.
            from uuid import uuid4

            tmp = store.root / (uuid4().hex + ".tmp")
        store.archive(tmp)
        path.hardlink_to(tmp)
        tmp.unlink()
    result = audit(path)
    if result["plan_sha256"] != store.spec["plan_sha256"]:
        raise ValueError("Archive belongs to a different run")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    start = sub.add_parser("run")
    source = start.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", type=Path)
    source.add_argument("--plan", type=Path)
    start.add_argument("--out", type=Path, required=True, help="new local directory")
    start.add_argument("--world", action="append", help="target ID; repeat for a subset, otherwise all")
    start.add_argument("--mirror", action="store_true")
    start.add_argument("--scan", action="store_true", help="include a matched masked-input condition")
    start.add_argument("--repeats", type=int, choices=range(1, 6))
    resume = sub.add_parser("resume")
    resume.add_argument("out", type=Path)
    verify = sub.add_parser("audit")
    verify.add_argument("archive", type=Path)
    for operation in (start, resume, verify):
        operation.add_argument(
            "--worlds-dir",
            type=Path,
            required=operation is not verify,
            help="trusted local packages; with audit, rerun every trial",
        )
        operation.add_argument(
            "--range-controller",
            help="explicitly trusted module:factory returning an observation -> VehicleControl function",
        )
    try:
        result = run(parser.parse_args())
    except (
        ValueError,
        KeyError,
        OSError,
        IndexError,
        TypeError,
        RuntimeError,
        AttributeError,
        ImportError,
        RecursionError,
        OverflowError,
        BadZipFile,
    ) as e:
        parser.exit(1, "Benchmark error: " + str(e) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 130 if result.get("paused") else 2 if result["mismatches"] or result["counts"]["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
