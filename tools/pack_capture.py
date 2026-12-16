"""Pack local rig frames and a metric static survey, then validate through Studio's actual importer.

The exported ZIP contains photographs. It stays on the local filesystem.
"""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.capture_bundle import SCHEMA, CALIBRATION, FILES, unpack
from roadworld.scene import file_sha256


def pack(root, out, *, survey="survey.json", checks=None, synthetic=False):
    root = Path(root).resolve(strict=True)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)

    def inside(path):
        item = (root / path).resolve(strict=True)
        if not item.is_relative_to(root) or not item.is_file():
            raise ValueError("capture asset must be a regular file inside its root")
        return item

    frames = {}
    references = {}
    for split, rig in (("fit", survey), ("check", checks)):
        if not rig:
            continue
        doc = json.loads(inside(rig).read_bytes())
        for name, view in doc["frames"].items():
            if name in frames:
                raise ValueError("frame names must be unique across splits")
            record = {key: view[key] for key in CALIBRATION}
            record.update(
                capture_id=str(view.get("capture_id", name)),
                camera_id=str(view.get("camera_id", "0")),
                split=split,
            )
            for key in FILES:
                path = inside(view[key])
                code = references.setdefault(path, "images/" + f"{len(references):04d}" + path.suffix.lower())
                record[key] = code
            frames[name] = record
    description = dict(
        schema=SCHEMA, unit="m", camera_axes="right-down-forward", synthetic=synthetic, frames=frames
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp) / "capture.zip"
        with ZipFile(work, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
            archive.writestr("capture.json", json.dumps(description, indent=2, allow_nan=False) + "\n")
            archive.writestr("road.npz", inside("road.npz").read_bytes())
            for path, code in references.items():
                archive.writestr(code, path.read_bytes())
        data = unpack(work, Path(tmp) / "readback")
        # Link only if the destination still does not exist.
        out.hardlink_to(work)
    return dict(
        fit=len(data.train),
        checks=len(data.checks),
        points=data.points,
        size=out.stat().st_size,
        sha256=file_sha256(out),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--survey", default="survey.json")
    parser.add_argument("--checks")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(pack(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
