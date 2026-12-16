"""Check a Studio sweep ZIP without a renderer, live session or GPU."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image

from roadworld.novel_view import complete, map_stats, CODE_SHA, METHOD
from roadworld.view import capture_pose

FORMAT = "roadworld.sweep.v1"


def archive(data, limit=96 * 1024**2):
    with ZipFile(BytesIO(data)) as z:
        if (
            len(set(z.namelist())) != len(z.filelist)
            or len(z.filelist) > 20
            or sum(e.file_size for e in z.infolist()) > limit
        ):
            raise ValueError("unexpected file count, duplicate name, or excessive data")
        return {key: z.read(key) for key in z.namelist()}


def check_frame(data):
    files = archive(data)
    info = json.loads(files.pop("frame.json"))
    if (
        info["schema"] != "roadworld.sweep-view.v1"
        or info["method"] != METHOD
        or info["code_sha256"] != CODE_SHA
    ):
        raise ValueError("unrecognised frame or completion recipe")
    if {k: sha256(v).hexdigest() for k, v in files.items()} != info["sha256"]:
        raise ValueError("sweep layer digest mismatch")
    w, h = info["width"], info["height"]
    if type(w) != int or type(h) != int or not 1 <= w * h <= 4096 * 4096:
        raise ValueError("unexpected image extent")

    def rgba(name):
        with Image.open(BytesIO(files[name + ".png"]), formats=("PNG",)) as im:
            if im.size != (w, h) or im.mode != "RGB":
                raise ValueError("expected a matching RGB frame")
            return np.asarray(im)

    def plane(name, extension="u8"):
        kind = {"u8": "u1", "u16": "<u2", "f32": "<f4"}[extension]
        return np.frombuffer(files[name + "." + extension], dtype=kind).reshape(h, w)

    original = rgba("original")
    display = rgba("display")
    source = plane("support")
    actors = plane("actors", "u16")
    z, bg = (plane(k, "f32") for k in ("depth", "background"))
    if not np.array_equal(np.isfinite(bg), ~np.isin(source, (0, 3, 8))):
        raise ValueError("invalid background depth")
    if (
        not np.array_equal(z[actors == 0], bg[actors == 0], equal_nan=True)
        or not np.isfinite(z[actors != 0]).all()
    ):
        raise ValueError("vehicle/background mask mismatch")
    pose = np.asarray(info["world_from_camera"])
    expected = capture_pose(
        np.asarray(info["source_pose"]), info["fallback_yaw_rad"], dict(left_m=info["left_m"])
    )
    if not np.allclose(pose, expected, atol=1e-5, rtol=0):
        raise ValueError("camera pose and rail position differ")
    guided, codes, flags = complete(
        original,
        source,
        np.asarray(info["K"]),
        pose,
        actors=actors,
        blend=plane("blend") if "blend.u8" in files else None,
        fill=plane("fill") if "fill.u8" in files else None,
        neural=info["renderer"].get("provider") == "streetcrafter",
    )
    if (
        not np.array_equal(guided, display)
        or not np.array_equal(codes, plane("sources"))
        or not np.array_equal(flags, plane("completion"))
    ):
        raise ValueError("visual completion does not reproduce")
    stats = map_stats(codes, flags, z)
    stats["changed_pixels"] = int(np.any(original != display, axis=2).sum())
    if stats != info["stats"]:
        raise ValueError("support summary mismatch")
    return info


def group(data):
    files = archive(data, limit=800 * 1024**2)
    if "frame.json" in files:
        return [check_frame(data)]
    index = json.loads(files.pop("sweep.json"))
    if index["schema"] != FORMAT or not 1 <= len(index["frames"]) <= 13 or len(files) != len(index["frames"]):
        raise ValueError("unexpected sweep length")
    seen = set()
    output = []
    for entry in index["frames"]:
        src = files.pop(entry["file"])
        if sha256(src).hexdigest() != entry["sha256"]:
            raise ValueError("frame digest mismatch")
        info = check_frame(src)
        if (
            info["world"] != index["world"]
            or info["version"] != index["version"]
            or info["left_m"] != entry["left_m"]
            or info["left_m"] in seen
            or info["stats"] != entry["stats"]
        ):
            raise ValueError("frame not part of this sweep")
        seen.add(info["left_m"])
        if output:
            first = output[0]
            if not all(
                info[k] == first[k]
                for k in ("source_pose", "width", "height", "K", "sample_time_s", "renderer")
            ):
                raise ValueError("optical inputs changed")
            if (info["branch"] or {}).get("state_sha256") != (first["branch"] or {}).get("state_sha256"):
                raise ValueError("vehicle state changed")
        output.append(info)
    return output


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    args = cli.parse_args()
    for view in group(args.file.read_bytes()):
        stat = view["stats"]
        print(
            f"{view['world']}  {view['left_m']:+.2f} m  background {stat['background']}  no depth {stat['no_background_depth']}  display only {stat['display_inferred']}  left blank {stat['left_blank']}"
        )


if __name__ == "__main__":
    main()
