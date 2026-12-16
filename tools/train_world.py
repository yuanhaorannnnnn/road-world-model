"""Fit calibrated imagery to a v1 point road, producing a new local Gaussian checkpoint.

The fit directory holds a registration descriptor for tools/bind_gaussian.py.
Ctrl+C requests a pause at the next optimizer step. To resume, pass the same
arguments plus --resume. Do not use an untrusted working directory.
"""

import argparse
import json
from pathlib import Path
import signal
import sys
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.photographs import Recipe
from roadworld.scene import file_sha256
from roadworld.splat_fit import FitPaused, save_json, train


def main():
    defaults = Recipe()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument(
        "--appearance",
        type=Path,
        default=Path("assets/generated/appearance"),
        help="directory containing version/index.json",
    )
    parser.add_argument("--out", type=Path, required=True)
    for key in ("steps", "width", "primitives", "degree", "seed"):
        parser.add_argument("--" + key, type=int, default=getattr(defaults, key))
    parser.add_argument("--duty", type=float, default=0.25)
    parser.add_argument("--memory-fraction", type=float, default=0.23)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gsplat", action="store_true", help="standalone gsplat and PyTorch sky sampling")
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    if args.progress and args.progress.resolve().is_relative_to(args.world.resolve()):
        parser.error("keep progress files outside the source world")
    recipe = Recipe(**{name: getattr(args, name) for name in vars(defaults)})
    paused = Event()
    signal.signal(signal.SIGINT, lambda *_: paused.set())
    signal.signal(signal.SIGTERM, lambda *_: paused.set())
    directory = args.appearance / file_sha256(args.world / "manifest.json")

    def report(phase, current, total):
        status = dict(phase=phase, current=current, total=total)
        if args.progress:
            save_json(args.progress, status)
        else:
            print(json.dumps(status), flush=True)

    try:
        r = train(
            args.world,
            directory,
            args.out,
            recipe,
            resume=args.resume,
            notify=report,
            paused=paused.is_set,
            duty=args.duty,
            memory_fraction=args.memory_fraction,
            direct=args.gsplat,
        )
    except FitPaused:
        print("paused", file=sys.stderr)
        return 75
    print(r["primitives"], r["checkpoint_sha256"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
