"""Replay the shipped, observation-driven example with input-level controls.

Use a trusted local point package. No weights, recorded datasets or network
are required to run on the sample worlds. The example is a protocol exercise.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadworld.components import component_config
from roadworld.engines import open_engines
from roadworld.feedback import trial, summarize, CASES
from roadworld.physics import library_path
from roadworld.scene import file_sha256

CONFIG = ROOT / "examples/scan-feedback.json"


def verify(world, directory, appearance=None):
    directory.mkdir(parents=True, exist_ok=False)
    engines, status = open_engines(
        world, None, None, 384, 60, components=component_config(CONFIG), appearance_dir=appearance
    )
    if not engines:
        raise RuntimeError(status["error"])
    inputs = dict(
        world=status["road"]["id"],
        version=status["road"]["manifest_sha256"],
        config_sha256=file_sha256(CONFIG),
        physx_library_sha256=file_sha256(library_path()),
        renderer=status["camera"]["provider"],
        appearance=status["camera"].get("appearance_sha256"),
        control_source=engines.controller,
        simulator=status["physics"]["backend"],
        camera_width=384,
        azimuth_steps=60,
        requested_time_s=3.0,
        code_sha256={
            str(p.relative_to(ROOT)): file_sha256(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "roadworld/runtime.py",
                ROOT / "roadworld/scan_example.py",
                ROOT / "roadworld/feedback.py",
                ROOT / "roadworld/lidar.py",
                ROOT / "roadworld/engines.py",
                ROOT / "roadworld/scene.py",
                ROOT / "roadworld/physics.py",
                ROOT / "roadworld/physx_adapter.py",
            ]
        },
    )

    def write(name, doc):
        (directory / (name + ".json")).write_text(
            json.dumps(doc, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    write("input", inputs)
    reports = {}
    for name in CASES:
        reports[name] = trial(engines, name)
        write(name, reports[name])
    result = dict(**inputs, **summarize(reports))
    write("summary", result)
    print(json.dumps(result["checks"], allow_nan=False))
    return result["all_observed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--appearance-dir", type=Path)
    args = parser.parse_args()
    sys.exit(0 if verify(args.world, args.out, args.appearance_dir) else 2)
