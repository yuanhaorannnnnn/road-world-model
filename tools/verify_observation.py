"""Recompute the exported point positions from the associated observation ZIP.

The PLY stores one float32 world coordinate per finite ray. Compare to a
separate inverse-intrinsics calculation in double precision, then project
the exported points back to their original native pixel centres. The numeric
allowance is for storing a float32, never a claim about depth accuracy.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.camera import _rigid_transform
from roadworld.protocol import CAMERA_AXES
from tools.verify_measurement import read_observation


FIELDS = (
    ("float", "x"),
    ("float", "y"),
    ("float", "z"),
    ("uchar", "red"),
    ("uchar", "green"),
    ("uchar", "blue"),
    ("ushort", "u"),
    ("ushort", "v"),
    ("uchar", "support"),
    ("float", "optical_z_m"),
    ("uchar", "sensitivity"),
    ("uchar", "contributors"),
    ("ushort", "additional"),
)
TYPES = {"float": "<f4", "ushort": "<u2", "uchar": "u1"}
VERTEX = np.dtype([(name, TYPES[kind]) for kind, name in FIELDS])


def read_vertices(path, digest, count):
    with path.open("rb") as f:
        fields = []
        comments = []
        for _ in range(24):
            text = f.readline(240).decode("ascii").strip()
            if text == "end_header":
                break
            if text.startswith("comment "):
                comments.append(text)
            else:
                fields.append(text)
        else:
            raise ValueError("missing end_header")
        expected = ["ply", "format binary_little_endian 1.0", "element vertex " + str(count)]
        expected.extend("property " + kind + " " + label for kind, label in FIELDS)
        if fields != expected or comments[:2] != [
            "comment roadworld.observation-points.v1",
            "comment view_json_sha256 " + digest,
        ]:
            raise ValueError("point schema, count or view digest differs")
        start = f.tell()
        if not count or path.stat().st_size != start + VERTEX.itemsize * count:
            raise ValueError("empty or truncated point buffer")
    return np.memmap(path, dtype=VERTEX, mode="r", offset=start, shape=(count,))


@dataclass
class View:
    info: dict
    manifest: str
    k: np.ndarray
    pose: np.ndarray
    z: np.ndarray
    rgb: np.ndarray
    planes: dict | None = None
    jpeg: bytes | None = None


def read_view(view):
    """One trusted optical convention for PLY, surface and cross-camera checks."""
    m, planes = read_observation(view)
    w, h = m["width"], m["height"]
    if w * h >= 2**24 or max(w, h) > 65535 or m["camera_axes"] != CAMERA_AXES:
        raise ValueError("unsupported imager dimensions or axes")
    with ZipFile(view) as z:
        metadata = z.read("view.json")
        jpeg = z.read("color.jpg")
    if m != json.loads(metadata) or sha256(jpeg).hexdigest() != m["sha256"]["color.jpg"]:
        raise ValueError("observation changed")
    with Image.open(BytesIO(jpeg), formats=("JPEG",)) as src:
        if src.size != (w, h):
            raise ValueError("image dimensions disagree")
        rgb = np.asarray(src.convert("RGB"))
    pose = _rigid_transform(m["world_from_camera"], "world_from_camera")
    k = np.asarray(m["K"], float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.array_equal(k[2], [0, 0, 1])
        or abs(np.linalg.det(k)) < 1e-12
    ):
        raise ValueError("expected invertible pinhole intrinsics")
    return View(m, sha256(metadata).hexdigest(), k, pose, planes["depth.f32"], rgb, planes, jpeg)


def verify(view, cloud):
    observed = read_view(view)
    m, planes = observed.info, observed.planes
    w, h = m["width"], m["height"]
    pose, k = observed.pose, observed.k
    rgb = observed.rgb.reshape(-1, 3)
    rotation = pose[:3, :3]
    eye = pose[:3, 3]
    inverse = np.linalg.inv(k)
    world_to_optical = np.linalg.inv(rotation)
    z = planes["depth.f32"].ravel()
    indices = np.flatnonzero(np.isfinite(z))
    rows = read_vertices(cloud, observed.manifest, len(indices))
    worst_m = worst_px = worst_rgb = total_rgb = rgb_pixels = 0
    for start in range(0, len(rows), 65536):
        block = rows[start : start + 65536]
        idx = indices[start : start + len(block)]
        y, x = np.divmod(idx, w)
        if not (np.array_equal(block["u"], x) and np.array_equal(block["v"], y)):
            raise ValueError("missing, reordered or incorrect pixel")
        for label, src, missing in (
            ("optical_z_m", "depth.f32", 0),
            ("support", "support.u8", 0),
            ("sensitivity", "sensitivity.u8", 255),
            ("contributors", "contributors.u8", 0),
            ("additional", "additional.u16", 0),
        ):
            actual = planes[src].ravel()[idx] if src in planes else missing
            if not np.all(block[label] == actual):
                raise ValueError(label + " differs from the observation")
        uv = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x))))
        expected = eye + ((uv @ inverse.T) * z[idx, None]) @ rotation.T
        actual = np.column_stack([block[name] for name in "xyz"]).astype(float)
        delta = np.abs(expected - actual)
        budget = 2 * np.spacing(np.maximum(1.0, np.abs(expected)).astype("f4")).astype(float)
        if not np.isfinite(actual).all() or not np.isfinite(expected).all() or not np.all(delta <= budget):
            raise ValueError("wrong 3D coordinates for pixel or optical depth")
        worst_m = max(worst_m, float(np.linalg.norm(delta, axis=1).max()))
        rays = (actual - eye) @ world_to_optical.T @ k.T
        if not np.all(rays[:, 2] > 0):
            raise ValueError("point behind optical camera")
        image_error = np.linalg.norm(rays[:, :2] / rays[:, 2:3] - uv[:, :2], axis=1)
        worst_px = max(worst_px, float(image_error.max()))
        rgb_block = np.column_stack([block[name] for name in ("red", "green", "blue")])
        diff = np.abs(rgb_block.astype(np.int16) - rgb[idx])
        worst_rgb = max(worst_rgb, int(diff.max()))
        total_rgb += int(diff.sum())
        rgb_pixels += int(np.count_nonzero(diff.any(axis=1)))
    return dict(
        world=m["world"],
        version=m["version"],
        points=len(rows),
        omitted=w * h - len(rows),
        positions_checked=True,
        sources_checked=True,
        max_roundtrip_m=worst_m,
        max_roundtrip_px=worst_px,
        # JPEG decoders may round chroma upsampling differently.
        decoded_rgb_differences=rgb_pixels,
        decoded_rgb_max=worst_rgb,
        decoded_rgb_mae=total_rgb / (3 * len(rows)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--cloud", type=Path, required=True)
    parser.add_argument(
        "--exact-rgb", action="store_true", help="also require byte-identical Pillow JPEG decoding"
    )
    a = parser.parse_args()
    try:
        result = verify(a.view, a.cloud)
    except (OSError, ValueError, BadZipFile, TypeError, KeyError, IndexError, RuntimeError) as error:
        parser.exit(1, f"Cannot verify observation cloud: {error}\n")
    print(json.dumps(result, allow_nan=False))
    if a.exact_rgb and result["decoded_rgb_differences"]:
        parser.exit(2, "RGB bytes differ from the local JPEG decoder.\n")


if __name__ == "__main__":
    main()
