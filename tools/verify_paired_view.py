#!/usr/bin/env python3
"""Recompose a common-camera pair locally from its lossless background and Z.

New pairs use the same GPU vehicle pass as the driver. Older archives retain
their own CPU projection. No world, physics, model or live server is required.
With --report, also match the two poses against an exported comparison.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.paired_view import SCHEMA, FILENAME, LABELS, PROJECTION, CPU_PROJECTION, compose, observer, snapshot
from roadworld.protocol import CAMERA_AXES, RequestError


def check(ok, problem):
    if not ok:
        raise ValueError(problem)


def numeric(values, shape):
    a = np.asarray(values, dtype=float)
    check(a.shape == shape and np.isfinite(a).all(), "invalid shape or nonfinite input")
    return a


def verify(path, report=None):
    expected = {"background.png", "occlusion.f32", "first.png", "first.u8", "second.png", "second.u8"}
    with ZipFile(path) as archive:
        if "additional.u16" in archive.namelist():
            expected.add("additional.u16")
        check(
            set(archive.namelist()) == expected | {"pair.json"}
            and len(archive.infolist()) == len(expected) + 1,
            "missing, unexpected or duplicate files",
        )
        check(archive.getinfo("pair.json").file_size <= 16 * 1024**2, "metadata too large")
        info = json.loads(archive.read("pair.json"))
        check(
            info["schema"] == SCHEMA
            and info["order"] == list(FILENAME)
            and info["actor_ids"] == {str(k): v for k, v in LABELS.items()},
            "unrecognized archive",
        )
        w, h = info["width"], info["height"]
        check(type(w) is int and type(h) is int and ((0 < w <= 4096 and 0 < h <= 4096) or (0 < w <= 1920 and 0 < h <= 8192)), "invalid dimensions")
        n = w * h
        buffers = {}
        check(set(info["sha256"]) == expected, "wrong hash table")
        for name in expected:
            size = archive.getinfo(name).file_size
            if name.endswith(".png"):
                check(size <= 4 * n + 65536, "oversized png")
            else:
                check(size == n * {"occlusion.f32": 4, "additional.u16": 2}.get(name, 1), "wrong plane size")
            raw = archive.read(name)
            check(sha256(raw).hexdigest() == info["sha256"][name], name + " digest mismatch")
            buffers[name] = raw
    if "additional.u16" in buffers or "additional_views" in info:
        from roadworld.view import validate_additional

        validate_additional(info, np.frombuffer(buffers["additional.u16"], dtype="<u2").reshape(h, w))

    def picture(name):
        with Image.open(BytesIO(buffers[name]), formats=("PNG",)) as im:
            check(im.mode == "RGB" and im.size == (w, h), name + " dimensions")
            return np.asarray(im)

    t, i = info["time_s"], info["frame"]
    check(np.isfinite(t) and type(i) is int and i >= 0 and t >= 0, "invalid sample index")
    if report is not None:
        data = snapshot(report, i)
        check(
            all(value == info[key] for key, value in data.items()), "reported poses or sample metadata differ"
        )
    check(
        info["camera_axes"] == CAMERA_AXES
        and info["background"] == "one_static_draw"
        and info["viewpoint"] == "chase_at_trailing_ego",
        "wrong projection convention",
    )
    k = numeric(info["K"], (3, 3))
    check(k[0, 0] > 0 and k[1, 1] > 0 and np.array_equal(k[2], [0, 0, 1]), "invalid calibration")
    pose = numeric(info["world_from_camera"], (4, 4))
    half = numeric(info["actor_half_extents"], (3,))
    check((half > 0).all(), "nonpositive actor half extents")
    samples = info["samples"]
    expected_cases = ["delivered", "withheld"] if info["kind"] == "scan" else ["approach", "early_brake"]
    check(
        info["kind"] in ("local", "registered", "scan") and [s["case"] for s in samples] == expected_cases,
        "unknown case or order",
    )
    for sample in samples:
        for obj in ("ego", "npc"):
            p = numeric(sample[obj], (7,))
            check(np.linalg.norm(p[3:]) > 1e-8, "zero quaternion")
    camera, anchor = observer(samples)
    check(
        anchor == info["anchor"] and np.allclose(camera, pose, rtol=0, atol=1e-5),
        "observer does not match poses",
    )
    # A pre-versioned pair used the BLAS implementation of its original host.
    # Do not try multiple kernels until one matches a changed payload.
    projection = info.get("vehicle_projection")
    check("vehicle_projection" not in info or projection in (PROJECTION, CPU_PROJECTION), "unknown vehicle projection")
    if projection == PROJECTION:
        import re
        assets = info["assets"]
        check(w <= 4096 and h <= 4096 and
              all(re.fullmatch("[0-9a-f]{64}", assets.get(name, "")) for name in ("source_sha256", "binary_sha256")) and
              assets.get("backend", "").startswith("roadworld.gpu."), "invalid GPU camera identity")
    bg = picture("background.png")
    depth = np.frombuffer(buffers["occlusion.f32"], "<f4").reshape(h, w)
    masks = []
    rgb_changed = None
    for stem, item, visible in zip(FILENAME, samples, info["visible_pixels"], strict=True):
        rgb, mask = compose(bg, depth, pose, k, item, half, projection=projection)
        check(mask.tobytes() == buffers[stem + ".u8"], stem + " actor IDs differ")
        check(np.bincount(mask.ravel(), minlength=3).tolist() == visible, stem + " actor counts differ")
        check(np.array_equal(rgb, picture(stem + ".png")), stem + " RGB differs")
        masks.append(mask)
        if stem == FILENAME[0]:
            previous = rgb
        else:
            rgb_changed = int(np.count_nonzero(np.any(previous != rgb, axis=-1)))
    changed = int(np.count_nonzero(masks[0] != masks[1]))
    check(changed == info["changed_ids"], "label changes differ")
    return dict(
        world=info["world"],
        version=info["version"],
        time_s=t,
        frame=i,
        anchor=anchor,
        pixels_per_view=n,
        changed_ids=changed,
        changed_rgb=rgb_changed,
        recomposed=True,
        report_checked=report is not None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.pair, json.loads(args.report.read_bytes()) if args.report else None)
    except (OSError, BadZipFile, ValueError, TypeError, KeyError, IndexError, RequestError, RuntimeError) as e:
        parser.exit(1, f"Cannot verify paired view: {e}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
