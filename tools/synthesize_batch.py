"""Headless dataset generation and independent on-disk verification."""

import argparse
import json
import os
from pathlib import Path

from roadworld.synthesize import generate, variants, verify
from roadworld.worlds import read_package


def catalog(recipe, roots):
    grid = variants(recipe)
    keys = {recipe["world_id"]} | {v["appearance"]["world_id"] for v in grid if v["appearance"]}
    result = {}
    for folder in roots:
        root = Path(folder).resolve()
        for path in sorted(root.glob("*/manifest.json")):
            if not path.resolve().is_relative_to(root):
                continue
            try:
                key = json.loads(path.read_bytes())["id"]
            except (ValueError, KeyError, TypeError):
                continue
            if key in keys and key not in result:
                world = read_package(path.parent, None)
                result[key] = world
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--recipe", type=Path)
    actions.add_argument("--verify", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lidar-mode", choices=("geometric", "physical"))
    parser.add_argument(
        "--library", action="append", help="operator world root, repeat for layers/galleries"
    )
    parser.add_argument(
        "--appearance", default=os.getenv("ROADWORLD_APPEARANCE", "assets/generated/appearance")
    )
    args = parser.parse_args(argv)
    if args.verify:
        print(json.dumps(verify(args.verify)))
        return
    if not args.out:
        parser.error("--out is required for generation")
    recipe = json.loads(args.recipe.read_bytes())
    if args.lidar_mode:
        recipe["lidar_mode"] = args.lidar_mode
    roots = args.library or [
        os.getenv("ROADWORLD_LIBRARY", "assets/generated/worlds"),
        "assets/generated/examples",
        "assets/generated/lab/worlds",
        "assets/generated/landscapes",
        "assets/generated/districts",
        "assets/generated/layers",
        "assets/generated/lab/layers",
        "assets",
    ]
    report = generate(recipe, catalog(recipe, roots), args.out, appearance=args.appearance)
    print(json.dumps({k: report[k] for k in ("samples", "elapsed_s", "samples_per_s", "recipe_sha256")}))


if __name__ == "__main__":
    main()
