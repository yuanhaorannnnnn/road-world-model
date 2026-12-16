"""Recompute a Studio measurement from its exported observation, offline.

Pass --world only for a trusted road package to also check the contact height.
Files need no CUDA, PhysX, renderer or HTTP service. This verifies consistency,
not sensor accuracy or the authenticity of a pair of operator-provided files.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.camera import _rigid_transform
from roadworld.scene import file_sha256, RoadSurface


def numeric(actual, expected, field, tolerance=1e-8):
    # The browser works in double precision from the same little-endian Z
    # file. These tolerances cover arithmetic only, never measurement error.
    a, b = np.asarray(actual), np.asarray(expected)
    if (
        a.shape != b.shape
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or not np.allclose(a, b, rtol=0, atol=tolerance)
    ):
        raise ValueError("measurement mismatch: " + field)


def read_observation(path):
    with ZipFile(path) as archive:
        files = set(archive.namelist())
        required = {"view.json", "color.jpg", "depth.f32", "support.u8"}
        if (
            not required <= files
            or files - required - {"sensitivity.u8", "contributors.u8", "additional.u16"}
            or len(files) != len(archive.namelist())
            or sum(f.file_size for f in archive.infolist()) > 256 * 1024**2
        ):
            raise ValueError("expected a single view ZIP")
        meta = json.loads(archive.read("view.json"))
        if meta.get("schema") != "roadworld.view.v1" or set(meta["sha256"]) != files - {"view.json"}:
            raise ValueError("wrong observation schema or incomplete file list")
        raw = {}
        for key, digest in meta["sha256"].items():
            data = archive.read(key)
            if sha256(data).hexdigest() != digest:
                raise ValueError("observation bytes changed: " + key)
            raw[key] = data
    shape = meta["height"], meta["width"]
    if not all(type(n) is int and n > 0 for n in shape):
        raise ValueError("bad view dimensions")
    arrays = {
        k: np.frombuffer(v, dtype={"depth.f32": "<f4", "additional.u16": "<u2"}.get(k, "u1")).reshape(shape)
        for k, v in raw.items()
        if k != "color.jpg"
    }
    support = arrays["support.u8"]
    if "additional.u16" in arrays or "additional_views" in meta:
        from roadworld.view import validate_additional

        extra = arrays["additional.u16"]
        validate_additional(meta, extra)
        added = extra != 0
        if np.any(arrays["contributors.u8"][added]) or not np.isin(support[added], (2, 5, 7)).all():
            raise ValueError("invalid extended donor mask")
    z = arrays["depth.f32"]
    if (
        support.max() > 8
        or not np.array_equal(np.isfinite(z), np.isin(support, [1, 2, 4, 5, 6, 7]))
        or np.any(z[np.isfinite(z)] <= 0)
        or np.isinf(z).any()
        or np.bincount(support.ravel(), minlength=9).tolist() != meta["counts"]
    ):
        raise ValueError("depth and support disagree")
    return meta, arrays


def verify(receipt, archive, world=None):
    if receipt.get("schema") != "roadworld.measurement.v1" or receipt.get("pixel_centres") != "u+0.5, v+0.5":
        raise ValueError("expected a Studio measurement JSON")
    meta, arrays = read_observation(archive)
    for k in ("world", "version", "renderer", "width", "height", "world_from_camera", "K", "sha256"):
        if receipt[k] != meta[k]:
            raise ValueError("view identity mismatch: " + k)
    surface = None
    if world is not None:
        world = Path(world).resolve()
        manifest = world / "manifest.json"
        if file_sha256(manifest) != meta["version"]:
            raise ValueError("world version mismatch")
        m = json.loads(manifest.read_text(encoding="utf-8"))
        name = m["contact"]["coverage"]
        path = (world / name).resolve()
        if (
            not path.is_relative_to(world)
            or m["id"] != meta["world"]
            or file_sha256(path) != m["derived_sha256"][name]
        ):
            raise ValueError("contact surface mismatch")
        surface = RoadSurface(path)
    pose = _rigid_transform(meta["world_from_camera"], "world_from_camera")
    k = np.array(meta["K"], float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or abs(np.linalg.det(k)) < 1e-9:
        raise ValueError("invalid calibration")
    xyz = []
    points = receipt["points"]
    if not isinstance(points, list) or len(points) not in (1, 2):
        raise ValueError("expected one or two samples")
    for sample in points:
        x, y = sample["pixel"]
        if (
            type(x) is not int
            or type(y) is not int
            or not (0 <= x < meta["width"] and 0 <= y < meta["height"])
        ):
            raise ValueError("pixel outside view")
        z = float(arrays["depth.f32"][y, x])
        if not math.isfinite(z):
            raise ValueError("pixel has no finite depth")
        numeric(sample["optical_z_m"], z, "optical_z_m")
        direction = np.linalg.solve(k, [x + 0.5, y + 0.5, 1])
        if abs(direction[2]) < 1e-12:
            raise ValueError("ray is parallel to the camera plane")
        point = pose[:3, :3] @ (direction * (z / direction[2])) + pose[:3, 3]
        numeric(sample["xyz_m"], point, "xyz_m")
        numeric(sample["range_m"], np.linalg.norm(point - pose[:3, 3]), "range_m")
        xyz.append(point)
        if sample["source"] != int(arrays["support.u8"][y, x]):
            raise ValueError("source mismatch")
        risk = arrays.get("sensitivity.u8")
        if sample["sensitivity"] != (int(risk[y, x]) if risk is not None else None):
            raise ValueError("sensitivity mismatch")
        donors = []
        if "contributors.u8" in arrays:
            views = meta["reprojection"]["views"]
            mask = int(arrays["contributors.u8"][y, x])
            if mask >> len(views):
                raise ValueError("unknown source view")
            donors = [v for i, v in enumerate(views) if mask & (1 << i)]
        if "additional.u16" in arrays and (extra := int(arrays["additional.u16"][y, x])):
            donors = [meta["additional_views"][extra - 1]]
        if donors != sample["donors"]:
            raise ValueError("contributing views mismatch")
        if surface is not None:
            h, _ = surface.heights(point[:2])
            if np.isfinite(h):
                # Browser triangles have float32 coordinates. Height queries
                # here use the original grid with a higher precision origin.
                numeric(sample["ground_z_m"], float(h), "ground_z_m", 1e-4)
            elif sample["ground_z_m"] is not None:
                raise ValueError("no underlying ground")
    distance = None
    if len(xyz) == 2:
        delta = xyz[1] - xyz[0]
        distance = float(np.linalg.norm(delta))
        numeric(receipt["delta_m"], delta, "delta_m")
        numeric(receipt["distance_m"], distance, "distance_m")
    elif receipt["distance_m"] is not None or receipt["delta_m"] is not None:
        raise ValueError("one point has no pair distance")
    return dict(
        world=meta["world"],
        version=meta["version"],
        points=len(points),
        distance_m=distance,
        observation_checked=True,
        contact_checked=surface is not None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--world", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(verify(json.loads(args.measurement.read_text(encoding="utf-8")), args.view, args.world), allow_nan=False)
    )
