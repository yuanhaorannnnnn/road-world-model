"""Build the bundled synthetic roads or regenerate Studio's four style samples on CPU.

Invoke as python -m tools.build_scenic_worlds. No Blender or training runtime needed.
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from roadworld.point_camera import PointCamera
from roadworld.point_import import construct, specification
from roadworld.road_design import DEFAULTS
from roadworld.scene import file_sha256
from roadworld.scenery.geometry import Alignment
from roadworld.scenery.layout import assemble
from roadworld.scenery.light import Landscape, unit
from roadworld.scenery.package import STYLES
from roadworld.scenery.raster import render

# Geometry, visual context and seed are independent inputs to the same
# authoring API. These are editable examples, not exceptions in the renderer.
EXAMPLES = (
    ("inner-sound", "群岛引桥", "sound", 47, 172, 13, 33, 0.5),
    ("spruce-pass", "雪岭松林", "alpine", 29, 154, 12.5, -60, 3),
    ("quayside", "滨水城区", "harbor", 83, 181, 14.5, 14, -1.5),
)


def examples():
    for name, title, style, seed, length, width, turn, grade in EXAMPLES:
        yield specification(
            dict(
                id=name,
                title=title,
                design=dict(length_m=length, width_m=width, turn_deg=turn, grade_pct=grade),
                scenery=dict(style=style, seed=seed),
            )
        )


def swatches(output):
    """One common oblique view, from the same metric route with and without scenery."""
    from PIL import features

    fmt = "WEBP"
    if not features.check("webp"):
        raise RuntimeError("Pillow needs WebP support to rebuild the Studio thumbnails")
    r = Alignment(DEFAULTS)
    eye, target = r.point(32, -22, 12), r.point(61, 4, 1.8)
    forward = unit(target - eye)
    right = unit(np.cross(forward, [0, 0, 1]))
    pose = np.eye(4)
    pose[:3, :3] = np.stack((right, np.cross(forward, right), forward), axis=1)
    pose[:3, 3] = eye
    w, h = 384, 256
    f = 0.5 * w / math.tan(math.radians(32.5))
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "sample"
        construct(package, specification(dict(id="sample", design=DEFAULTS)))
        cfg = dict(width=w, height=h, K=k, ego_from_camera=np.eye(4))
        camera = PointCamera(package / "visible_surface.npz", cfg)
        for key in (*STYLES, "survey"):
            if key == "survey":
                image = camera.draw(np.eye(4), 0, world_from_camera=pose).rgb
            else:
                mesh = assemble(DEFAULTS, key, 17)
                image = render(Landscape.prepare(mesh, DEFAULTS, key), pose, k, w, h, quality=2)
            with (output / (key + ".webp")).open("xb") as dest:
                Image.fromarray(image).save(dest, fmt, quality=93, method=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new destination directory")
    parser.add_argument("--swatches", action="store_true", help="render the selector images only")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.swatches:
        swatches(args.out)
        return
    for spec in examples():
        path = args.out / spec["id"]
        construct(path, spec)
        print(spec["id"], file_sha256(path / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()
