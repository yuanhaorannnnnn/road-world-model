"""Headless closed-loop matrix and offline evidence verification."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from roadworld.eval_matrix import generate, grid
from roadworld.eval_evidence import verify, pack
from roadworld.model_hub import ModelHub, endpoint
from roadworld.worlds import read_package


def catalog(spec, roots):
    keys = {row[0]["id"] for row in grid(spec)}
    worlds = {}
    for root in roots:
        root = Path(root).resolve()
        for p in sorted(root.glob("*/manifest.json")):
            if not p.resolve().is_relative_to(root):
                continue
            try:
                key = json.loads(p.read_bytes())["id"]
            except (KeyError, TypeError, ValueError):
                continue
            if isinstance(key, str) and key in keys and key not in worlds:
                worlds[key] = read_package(p.parent, None)
    return worlds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--spec", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lidar-mode", choices=("geometric", "physical"))
    parser.add_argument("--library", action="append")
    parser.add_argument(
        "--appearance", default=os.getenv("ROADWORLD_APPEARANCE", "assets/generated/appearance")
    )
    parser.add_argument("--model-endpoint", type=endpoint, action="append", default=[])
    parser.add_argument(
        "--register",
        type=Path,
        action="append",
        default=[],
        help="one trusted ModelHub registration JSON file per flag",
    )
    args = parser.parse_args(argv)
    if args.spec:
        if not args.out:
            parser.error("--out required")
        hub = ModelHub(args.model_endpoint)
        for p in args.register:
            hub.register(json.loads(p.read_bytes()))
        spec = json.loads(args.spec.read_bytes())
        if args.lidar_mode:
            spec["lidar_mode"] = args.lidar_mode
        worlds = catalog(
            spec,
            args.library
            or [
                os.getenv("ROADWORLD_LIBRARY", "assets/generated/worlds"),
                "assets/generated/examples",
                "assets/generated/lab/worlds",
                "assets/generated/landscapes",
                "assets/generated/districts",
                "assets/generated/layers",
                "assets/generated/lab/layers",
                "assets",
            ],
        )
        if args.out.suffix == ".zip":
            with TemporaryDirectory() as tmp:
                generate(spec, worlds, hub, tmp, appearance=args.appearance)
                pack(Path(tmp), args.out)
        else:
            generate(spec, worlds, hub, args.out, appearance=args.appearance)
    print(json.dumps(verify(args.verify or args.out)))


if __name__ == "__main__":
    main()
