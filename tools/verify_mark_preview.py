"""Re-read original images and calibration and audit a saved lane preview.

The embedded trajectory is numerical evidence. With --repeat, its full
local comparison is run again using the built-in simulator only. Imported
fields never select a module, filename or external service.
"""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadworld.crossings import crossing_report
from roadworld.evidence import validate_alignment
from roadworld.marking import PREVIEW, _curves, frame_digest
from roadworld.worlds import read_package
from tools.measure_lanes import check_camera_marks
from tools.verify_review import check, read_json, repeat_trial


def verify(path, folder, *, rig_path=None, converted=None, repeat=False):
    check(path.stat().st_size <= 32 * 1024**2, "oversized preview")
    data = read_json(path.read_bytes())
    world = read_package(folder, None)
    check(
        data["schema"] == PREVIEW
        and data["source_verified"] is False
        and data["world"] == world.key
        and data["version"] == world.version,
        "expected a preview for this exact road",
    )
    marks = data["marks"]
    serialized = json.dumps(marks, ensure_ascii=False, separators=(",", ":")).encode()
    check(len(serialized) <= 65536 and marks["camera_sha256"] == data["camera_sha256"], "invalid mark set")
    with TemporaryDirectory(prefix="rwm-marks-") as tmp:
        original = Path(tmp) / "observations.json"
        original.write_bytes(serialized)
        full = check_camera_marks(world.package, original, rig_path=rig_path, converted=converted)
    check(frame_digest(full["frames"]) == data["camera_sha256"], "calibration or grouping mismatch")
    validate_alignment(full, world)
    # Include the full set of fields, including rejected observations. Extra
    # provenance fields produced by the original-file reader stay out of previews.
    ignored = {"frames", "schema", "marks_sha256", "calibration_sha256", "method", "independent_survey"}
    doc = {k: v for k, v in full.items() if k not in ignored}
    check(doc == data["alignment"], "marking preview differs from measurements on the original files")
    check(_curves(world, doc) == data["curves"], "displayed world lines differ")
    trial = data.get("trial")
    if trial is not None:
        check(
            trial["kind"] == "local" and data["run"] == {key: trial[key] for key in ("id", "name", "inputs")},
            "unexpected embedded experiment",
        )
        check(crossing_report(world, trial, doc) == data["crossings"], "crossings or trace hashes differ")
        if repeat:
            repeat_trial(world, trial, None)
    else:
        check("run" not in data and "crossings" not in data and not repeat, "missing embedded trial")
    return dict(
        world=world.key,
        version=world.version,
        exposures=len(full["frames"]),
        images_matched=True,
        points=len(doc["samples"]),
        fit=doc["fitted_points"],
        held=doc["reference"]["n"],
        excluded=len(doc["samples"]) - doc["fitted_points"] - doc["reference"]["n"],
        p95_m={k: doc[k].get("abs_p95_m") for k in ("reference", "left", "right")},
        crossings_checked=trial is not None,
        repeated=repeat,
        independent_survey=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--rig", type=Path)
    g.add_argument("--converted-front", type=Path)
    parser.add_argument("--repeat", action="store_true")
    a = parser.parse_args()
    try:
        print(
            json.dumps(
                verify(a.preview, a.world, rig_path=a.rig, converted=a.converted_front, repeat=a.repeat),
                allow_nan=False,
            )
        )
    except (
        KeyError,
        IndexError,
        ValueError,
        OSError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
    ) as e:
        parser.exit(1, f"Cannot verify preview: {e}\n")


if __name__ == "__main__":
    main()
