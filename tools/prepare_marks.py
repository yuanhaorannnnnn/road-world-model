"""Pack a small selection of original calibrated images for local annotation.

Lock the fit and check exposures before inspecting residuals. The kit holds
image bytes and camera matrices. It contains no paths, masks or point files.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roadworld.engines import _check_road_files
from roadworld.marking import MAX_KIT, MAX_FRAMES, make_kit, require
from tools.measure_lanes import original_frame


def prepare(world, fit, check, *, rig_path=None, converted=None):
    require(
        bool(fit) and bool(check) and len(fit) + len(check) <= MAX_FRAMES,
        "select up to 24 frames across two nonempty groups",
    )
    require((rig_path is None) != (converted is None), "select exactly one source of original cameras")
    world = world.resolve()
    meta = (world / "manifest.json").read_bytes()
    manifest = json.loads(meta)
    _check_road_files(world, manifest)
    version = sha256(meta).hexdigest()
    rig_digest = rig = None
    if rig_path:
        data = rig_path.read_bytes()
        rig_digest = sha256(data).hexdigest()
        rig = json.loads(data)
        require(
            rig["schema"] == "roadworld.rig.v1"
            and rig["world"] == manifest["id"]
            and rig["version"] == version,
            "rig/world mismatch",
        )
    frames = {}
    photos = BytesIO()
    inputs = {}
    for group, names in (("fit", fit), ("check", check)):
        for frame in names:
            require(frame not in frames, "repeated exposure ID")
            path, camera = original_frame(manifest, frame, inputs, rig_path, rig, converted)
            require(photos.tell() + path.stat().st_size < MAX_KIT, "select fewer original images")
            image = path.read_bytes()
            with Image.open(BytesIO(image), formats=("PNG", "JPEG")) as photo:
                require(
                    list(photo.size) == camera["size"]
                    and photo.width * photo.height <= 24_000_000
                    and not getattr(photo, "is_animated", False)
                    and photo.getexif().get(274, 1) == 1,
                    "expected a single unrotated native image matching the camera",
                )
                photo.load()
                kind = photo.format.lower()
            frames[frame] = dict(
                **camera,
                group=group,
                image_sha256=sha256(image).hexdigest(),
                mime="image/" + kind,
                start=photos.tell(),
                length=len(image),
            )
            photos.write(image)
    return make_kit(manifest["id"], version, frames, photos.getvalue(), rig_digest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--rig", type=Path)
    g.add_argument("--converted-front", type=Path)
    p.add_argument("--fit", required=True, help="comma-separated frame IDs")
    p.add_argument("--check", required=True, help="disjoint comma-separated held-out IDs")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    try:
        raw = prepare(
            a.world, a.fit.split(","), a.check.split(","), rig_path=a.rig, converted=a.converted_front
        )
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.exists():
            require(
                a.out.stat().st_size == len(raw) and a.out.read_bytes() == raw,
                "target differs, use a new file",
            )
        else:
            with a.out.open("xb") as output:
                output.write(raw)
        print(
            json.dumps(
                dict(path=str(a.out), bytes=len(raw), sha256=sha256(raw).hexdigest()), ensure_ascii=False
            )
        )
    except (
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
        OSError,
        IndexError,
        OverflowError,
        Image.DecompressionBombError,
    ) as e:
        p.exit(1, f"Cannot create annotation kit: {e}\n")


if __name__ == "__main__":
    main()
