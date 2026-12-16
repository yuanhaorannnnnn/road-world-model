"""A bounded, data-only calibrated drive. Decode declared files into new numbered paths.

Paths in an archive never become filesystem destinations, command arguments or
engine configuration. All optical poses and the static survey share world metres.
"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as CompressionError

import numpy as np
from PIL import Image

from .camera import _rigid_transform
from .point_import import MAX_UPLOAD, point_input
from .protocol import RequestError


SCHEMA = "roadworld.capture.v1"
MAX_ARCHIVE = 256 * 1024**2
MAX_CONTENT = 512 * 1024**2
MAX_IMAGES = 192
MAX_PIXELS = 180_000_000
MAX_BAKE = 96_000_000
CALIBRATION = ("size", "K", "world_from_camera", "distortion_k1_k2_p1_p2_k3")
FILES = ("image", "dynamic_mask", "sky_mask")
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9.@_-]{0,79}")


def _reject_duplicate(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _calibration(frame):
    size = frame["size"]
    if (
        not isinstance(size, list)
        or len(size) != 2
        or not all(type(n) is int and 32 <= n <= 8192 for n in size)
        or size[0] * size[1] > 16_777_216
        or not 0.25 <= size[0] / size[1] <= 4
    ):
        raise RequestError("相机尺寸或宽高比超出范围。")
    k, pose, dist = (np.asarray(frame[name]) for name in CALIBRATION[1:])
    if any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (k, pose, dist)):
        raise RequestError("标定参数需要有限数值。")
    _rigid_transform(pose, "world_from_camera")
    if (
        k.shape != (3, 3)
        or k[0, 1] != 0
        or k[1, 0] != 0
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0.0, 0.0, 1.0])
        or dist.shape != (5,)
        or np.max(np.abs(pose[:3, 3])) > 1e6
    ):
        raise RequestError("请检查焦距、主点、畸变系数和相机位姿。")
    return {k: frame[k] for k in CALIBRATION}


def _name(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise RequestError("帧、采集时刻和相机标识需用 1 到 80 位字母、数字或 . @ _ - 。")
    return value


def _entries(zipfile):
    entries = zipfile.infolist()
    listing = {item.filename: item for item in entries}
    if (
        len(entries) != len(listing)
        or len(entries) > 2 + MAX_IMAGES * 4
        or not {"capture.json", "road.npz"} <= listing.keys()
        or sum(e.file_size for e in entries) > MAX_CONTENT
    ):
        raise RequestError("请检查采集包的文件数、体积和重名文件。根目录须包含 capture.json 和 road.npz。")
    for entry in entries:
        name = entry.filename
        if (
            entry.orig_filename != name
            or len(name) > 160
            or not name.isprintable()
            or name.startswith("/")
            or any(p in ("", ".", "..") for p in name.split("/"))
            or "\\" in name
            or ":" in name
            or entry.flag_bits & 1
            or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
            or entry.file_size > MAX_UPLOAD
            or not entry.file_size
            or ((entry.external_attr >> 16) & 0o170000) not in (0, 0o100000)
        ):
            raise RequestError("请只放入未加密的图像、标定文件和数值点云。不要使用链接或特殊路径。")
    if listing["capture.json"].file_size > 1024 * 1024:
        raise RequestError("采集说明须在 1 MiB 以内。")
    return listing


@dataclass(frozen=True)
class Capture:
    train: dict
    checks: dict
    cameras: dict
    road_sha256: str
    points: int
    route: np.ndarray
    synthetic: bool
    pixels: int

    def resize(self, width):
        if type(width) is not int or not 96 <= width <= 1920:
            raise RequestError("纹理宽度需要 96 到 1920 的整数。")
        max_height = max(round(f["size"][1] * width / f["size"][0]) for f in self.train.values())
        if max_height * width * len(self.train) > MAX_BAKE:
            raise RequestError("纹理缓存超出本机预算。请降低图像宽度或拆成较短的采集。", 413)

    def summary(self):
        distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.route[:, :2], axis=0), axis=1))]
        ids = np.unique(np.linspace(0, len(self.route) - 1, min(512, len(self.route)), dtype=int))
        poses = []
        for split, group in (("fit", self.train), ("check", self.checks)):
            for key, view in group.items():
                poses.append(
                    dict(
                        frame=key,
                        camera=view["camera_id"],
                        capture=view["capture_id"],
                        split=split,
                        pose=view["world_from_camera"],
                        K=view["K"],
                        size=view["size"],
                    )
                )
        return dict(
            views=poses,
            train=len(self.train),
            checks=len(self.checks),
            points=self.points,
            synthetic=self.synthetic,
            pixels=self.pixels,
            route=self.route[ids].tolist(),
            length_m=float(distances[-1]),
            road_sha256=self.road_sha256,
            cameras=self.cameras,
        )

    def rig(self, key, version, *, checks=False):
        return dict(
            schema="roadworld.rig.v1",
            world=key,
            version=version,
            frames=self.checks if checks else self.train,
        )


def _unpack(archive, folder):
    entries = _entries(archive)
    doc = json.loads(archive.read("capture.json"), object_pairs_hook=_reject_duplicate)
    json.dumps(doc, allow_nan=False)
    if (
        set(doc) != {"schema", "unit", "camera_axes", "synthetic", "frames"}
        or doc["schema"] != SCHEMA
        or doc["unit"] != "m"
        or doc["camera_axes"] != "right-down-forward"
        or type(doc["synthetic"]) is not bool
        or not isinstance(doc["frames"], dict)
        or not 2 <= len(doc["frames"]) <= MAX_IMAGES
    ):
        raise RequestError("请按示例提供米制采集说明、相机轴向、来源和 2 至 192 个视图。")
    raw = archive.read("road.npz")
    arrays = point_input(raw)
    route = arrays["route"].astype(float)
    gaps = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
    if np.any(gaps <= 0) or not 12 <= gaps.sum() <= 5000:
        raise RequestError("参考线需覆盖 12 m 到 5 km，相邻点的平面位置不能重合。")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "road.npz").write_bytes(raw)
    train = {}
    checks = {}
    cameras = {}
    ids = set()
    groups = {}
    images = set()
    seen = {"capture.json", "road.npz"}
    pixels = 0
    for index, (key, frame) in enumerate(doc["frames"].items()):
        _name(key)
        if (
            not isinstance(frame, dict)
            or set(frame) != {*CALIBRATION, *FILES, "capture_id", "camera_id", "split"}
            or frame["split"] not in ("fit", "check")
        ):
            raise RequestError(f"{key} 的相机、掩码或分组不完整。")
        record = _calibration(frame)
        camera, stamp = _name(frame["camera_id"]), _name(frame["capture_id"])
        group = frame["split"]
        record.update(capture_id=stamp, camera_id=camera)
        if (stamp, camera) in ids or groups.setdefault(stamp, group) != group:
            raise RequestError("同一采集时刻的相机必须同组，同一相机不得重复。")
        ids.add((stamp, camera))
        counts = cameras.setdefault(camera, dict(fit=0, check=0))
        counts[group] += 1
        width, height = record["size"]
        pixels += width * height
        if pixels > MAX_PIXELS:
            raise RequestError("照片总像素超过本机解码预算。请减少视图或降低分辨率。", 413)
        for field in FILES:
            name = frame[field]
            if name not in entries or name in ("road.npz", "capture.json"):
                raise RequestError(f"{key} 缺少 {field}。")
            seen.add(name)
            value = archive.read(name)
            with Image.open(BytesIO(value), formats=["JPEG", "PNG"]) as image:
                if (
                    image.size != (width, height)
                    or getattr(image, "n_frames", 1) != 1
                    or image.mode not in ("L", "RGB", "1")
                    or image.getexif().get(274, 1) != 1
                ):
                    raise RequestError(
                        f"{key} 的图像或掩码与标定不一致。请提交已按标定方向解码的 RGB 或灰度图。"
                    )
                if field != "image" and image.format != "PNG":
                    raise RequestError("掩码需要无损 PNG。")
                image.load()
                if field == "image":
                    digest = sha256(image.convert("RGB").tobytes()).digest()
                    if digest in images:
                        raise RequestError("重复照片不能同时用于训练或留出检查。")
                    images.add(digest)
                else:
                    if image.mode == "RGB":
                        a = np.asarray(image)
                        if not np.array_equal(a[:, :, 0], a[:, :, 1]) or not np.array_equal(
                            a[:, :, 0], a[:, :, 2]
                        ):
                            raise RequestError("请使用灰度二值掩码。")
                record[field] = f"v{index:04d}-{field}." + ("jpg" if image.format == "JPEG" else "png")
                (folder / record[field]).write_bytes(value)
        (train if group == "fit" else checks)[key] = record
    if set(entries) != seen:
        raise RequestError("包内含有未被采集说明引用的文件。")
    centers = np.array([v["world_from_camera"] for v in train.values()])
    if len(train) < 2 or np.max(np.ptp(centers[:, :3, 3], axis=0)) < 1.0e-5:
        raise RequestError("至少需要两个位置不同的训练视图。")
    return Capture(
        train,
        checks,
        cameras,
        sha256(raw).hexdigest(),
        len(arrays["points"]),
        route,
        doc["synthetic"],
        pixels,
    )


def unpack(file, folder):
    if not 0 < Path(file).stat().st_size <= MAX_ARCHIVE:
        raise RequestError("采集包上限 256 MiB。", 413)
    try:
        with ZipFile(file) as archive:
            return _unpack(archive, Path(folder))
    except RequestError:
        raise
    except (
        KeyError,
        TypeError,
        IndexError,
        ValueError,
        OverflowError,
        RuntimeError,
        NotImplementedError,
        CompressionError,
        BadZipFile,
        OSError,
        EOFError,
        Image.DecompressionBombError,
        RecursionError,
    ) as exc:
        raise RequestError("无法读取采集包。请核对数值数组、标定位姿和文件内容。") from exc
