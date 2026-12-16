"""Inspect original fit points in rays supported only by the visual extension.

The viewer may compare a different depth hypothesis. No renderer, scanner,
visibility mask or session uses it as ground truth or replaces its input.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock
from zipfile import ZipFile, ZipInfo

import numpy as np
from numba import njit

from .depth_checks import RADIUS_CHECK
from .protocol import RequestError, fields
from .scene import file_sha256

_LOCK = Lock()
THRESHOLD = RADIUS_CHECK["difference_m"]
SCHEMA = "roadworld.fit-points.v1"
FORMAT = [
    ("double", "x"),
    ("double", "y"),
    ("double", "z"),
    ("double", "optical_z_m"),
    ("uint", "fit_index"),
    ("ushort", "u"),
    ("ushort", "v"),
    ("float", "estimated_z_m"),
    ("uchar", "substitute"),
]
TYPE = {"double": "<f8", "float": "<f4", "uint": "<u4", "ushort": "<u2", "uchar": "u1"}
VERTEX = np.dtype([(name, TYPE[key]) for key, name in FORMAT])


def _json(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, indent=2).encode()


def index_bytes(world, version, data_hash, count, bounds, frames):
    return _json(
        dict(
            schema=SCHEMA,
            world=world,
            version=version,
            points_sha256=data_hash,
            points=count,
            bounds_m=bounds,
            frames=frames,
        )
    )


def check_index(doc, world, version):
    if (
        doc["schema"] != SCHEMA
        or doc["world"] != world
        or doc["version"] != version
        or type(doc["points"]) is not int
        or not 0 < doc["points"] < 2**31
        or not isinstance(doc["frames"], list)
        or not doc["frames"]
        or not re.fullmatch("[0-9a-f]{64}", doc["points_sha256"])
    ):
        raise ValueError("invalid input point index or world version")
    box = np.asarray(doc["bounds_m"], dtype=float)
    if box.shape != (2, 3) or not np.isfinite(box).all() or not (box[0] < box[1]).all():
        raise ValueError("invalid input point bounds")
    for b in doc["frames"]:
        if (
            type(b["count"]) is not int
            or b["count"] < 0
            or (b["capture"] is not None and (type(b["capture"]) is not int or b["capture"] < 0))
        ):
            raise ValueError("invalid source frame")
    captures = [b["capture"] for b in doc["frames"]]
    if len(captures) > 1 and (None in captures or any(b <= a for a, b in zip(captures, captures[1:]))):
        raise ValueError("expected unique ordered source frames")
    if sum(b["count"] for b in doc["frames"]) != doc["points"]:
        raise ValueError("source frame counts differ")


class FitPoints:
    """Operator-installed index. Only open the bulk array on an explicit request."""

    def __init__(self, root, world):
        folder = (Path(root) / world.version).resolve()
        self.path = (folder / "points.npy").resolve()
        index = (folder / "index.json").resolve()
        if (
            not folder.is_relative_to(Path(root).resolve())
            or index.parent != folder
            or self.path.parent != folder
        ):
            raise ValueError("unexpected fit input location")
        self.data = index.read_bytes()
        self.doc = json.loads(self.data)
        check_index(self.doc, world.key, world.version)
        if not self.path.is_file():
            raise ValueError("missing fit points")

    def load(self):
        if file_sha256(self.path) != self.doc["points_sha256"]:
            raise ValueError("fit points changed")
        a = np.load(self.path, mmap_mode="r", allow_pickle=False)
        if a.shape != (self.doc["points"], 3) or a.dtype not in ("<f4", "<f8") or not a.flags.c_contiguous:
            raise ValueError("unexpected point array")
        return a


@njit(cache=True, nogil=True)
def nearest(points, bounds, pose, k, mask):
    """Z-buffer with finite-width pixels. Keep the first input row in an exact tie."""
    h, w = mask.shape
    z = np.full((h, w), np.inf)
    ids = np.full((h, w), -1, dtype=np.int32)
    for i in range(len(points)):
        a, b, c = points[i]
        if not (
            bounds[0, 0] <= a < bounds[1, 0]
            and bounds[0, 1] <= b < bounds[1, 1]
            and bounds[0, 2] <= c < bounds[1, 2]
        ):
            continue
        x, y, q = a - pose[0, 3], b - pose[1, 3], c - pose[2, 3]
        d = x * pose[0, 2] + y * pose[1, 2] + q * pose[2, 2]
        if d <= 0.1:
            continue
        u = k[0, 0] * (x * pose[0, 0] + y * pose[1, 0] + q * pose[2, 0]) / d + k[0, 2]
        v = k[1, 1] * (x * pose[0, 1] + y * pose[1, 1] + q * pose[2, 1]) / d + k[1, 2]
        if not (0 <= u < w and 0 <= v < h):
            continue
        r, s = int(v), int(u)
        if mask[r, s] and d < z[r, s]:
            z[r, s] = d
            ids[r, s] = i
    return z, ids


def header(n, manifest):
    lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment roadworld.projected-returns.v1",
        "comment view_json_sha256 " + manifest,
        "comment Actual positions in world metres. Optical Z projected inside pixel u,v. Not an independent survey.",
        f"element vertex {n}",
        *(f"property {kind} {name}" for kind, name in FORMAT),
        "end_header",
        "",
    ]
    return "\n".join(lines).encode("ascii")


def compose(view, source, expected):
    """Use a trusted, freshly captured view or an already validated CLI observation."""
    with ZipFile(BytesIO(view)) as document:
        meta = document.read("view.json")
        digest = sha256(meta).hexdigest()
        if digest != expected:
            raise RequestError("当前取景与复算不一致，请重新取景。", 409)
        info = json.loads(meta)
        check_index(source.doc, info["world"], info["version"])
        h, w = info["height"], info["width"]
        support = np.frombuffer(document.read("support.u8"), np.uint8).reshape(h, w)
        depth = np.frombuffer(document.read("depth.f32"), "<f4").reshape(h, w)
    k = np.asarray(info["K"], float)
    pose = np.asarray(info["world_from_camera"], float)
    if (
        max(h, w) > 65535
        or info["renderer"].get("provider") != "projective"
        or k.shape != (3, 3)
        or k[0, 1] != 0
        or k[1, 0] != 0
        or not np.array_equal(k[2], [0, 0, 1])
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.isfinite(k).all()
    ):
        raise ValueError("expected a calibrated projective view")
    mask = (support == 6) | (support == 7)
    points = source.load()
    z, ids = nearest(points, np.asarray(source.doc["bounds_m"], float), pose, k, mask)
    v, u = np.nonzero(ids >= 0)
    index = ids[v, u]
    records = np.empty(len(index), VERTEX)
    records["u"], records["v"] = u, v
    records["x"], records["y"], records["z"] = points[index].T
    records["fit_index"] = index
    records["optical_z_m"] = z[v, u]
    records["estimated_z_m"] = depth[v, u]
    swap = abs(z[v, u] - depth[v, u]) > THRESHOLD
    records["substitute"] = swap
    alt = depth.copy()
    alt[v[swap], u[swap]] = z[v[swap], u[swap]]
    files = {
        "view.zip": view,
        "source.json": source.data,
        "returns.ply": header(len(index), digest) + records.tobytes(),
        "alternative.f32": alt.tobytes(),
    }
    summary = dict(
        schema="roadworld.return-check.v1",
        world=info["world"],
        version=info["version"],
        view_json_sha256=digest,
        extended=int(mask.sum()),
        matched=len(index),
        changed=int(swap.sum()),
        separation_m=THRESHOLD,
        method="Nearest fit point with Z > 0.1 m inside each extended pixel. Compare optical Z in metres.",
        alternative="Replace Z only where the absolute difference exceeds separation_m. Same layout and missing values as view depth.f32. No replacement RGB.",
        limits="Points used for reconstruction. Same pixel does not imply same surface or visibility.",
        sha256={name: sha256(raw).hexdigest() for name, raw in files.items()},
    )
    target = BytesIO()
    with ZipFile(target, "w") as archive:
        archive.writestr(ZipInfo("comparison.json"), _json(summary))
        for name, raw in files.items():
            archive.writestr(ZipInfo(name), raw)
    return target.getvalue()


def inspect(world, source, payload):
    from .view import capture

    fields(payload, ("view_json_sha256", "camera"))
    expected = payload.get("view_json_sha256")
    if (
        not isinstance(expected, str)
        or not re.fullmatch("[0-9a-f]{64}", expected)
        or not isinstance(payload.get("camera"), dict)
    ):
        raise RequestError("请先选择要核对的取景。")
    if not _LOCK.acquire(blocking=False):
        raise RequestError("另一组原始点正在投影，请稍后重试。", 409)
    try:
        return compose(capture(world, payload["camera"]), source, expected)
    except RequestError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RequestError("原始点与标定取景不匹配，请检查已安装的文件。", 422) from exc
    finally:
        _LOCK.release()
