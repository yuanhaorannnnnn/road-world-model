"""Create a local drivable photo world from one calibrated Roadworld capture ZIP.

For a GPU refinement of the result, run tools/train_world.py on its world and
appearance directories. The source bundle and output remain on this computer.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.reconstruction import bake_capture, inspect_capture


def build(capture, out, options, notify=lambda *args: None):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    notify("inspect", 0, 1)
    inspect_capture(capture, out)
    notify("inspect", 1, 1)
    return bake_capture(out, options, notify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--spawn-m", type=float, default=10.0)
    parser.add_argument("--radius-m", type=float, default=7.0)
    parser.add_argument("--follow-route", action=argparse.BooleanOptionalAction, default=True)
    options = vars(parser.parse_args())
    if options["title"] is None:
        del options["title"]
    r = build(options.pop("capture"), options.pop("out"), options, lambda *v: print(*v, flush=True))
    print(
        json.dumps(
            dict(world=r["world"], version=r["version"], checks=r["checks"], mae=r["comparison"]["mae"])
        )
    )


if __name__ == "__main__":
    main()
