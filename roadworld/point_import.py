"""Bounded local inputs for point-world authoring.

An imported file can supply only numeric arrays. Users never supply a server
path, a manifest, an engine configuration or a model through this interface.
"""

from hashlib import sha256
from io import BytesIO
import re
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import error as CompressionError

import numpy as np
from numpy.lib import format as npy

from .protocol import RequestError, fields, number
from .road_design import make_road, parameters

MAX_UPLOAD = 32 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_ROWS = 1_000_000
FILES = {"points.npy", "route.npy", "check_points.npy", "rgb.npy"}
KEY = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def _matrix(archive, entry):
    with archive.open(entry) as stream:
        version = npy.read_magic(stream)
        header = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}.get(version)
        if header is None:
            raise RequestError("请使用 NumPy 1.0 或 2.0 格式的数值数组。")
        shape, order, dtype = header(stream)
        name = entry.filename.removesuffix(".npy")
        if len(shape) != 2 or shape[1] != 3 or not 2 <= shape[0] <= MAX_ROWS:
            raise RequestError(f"{name} 需要 2 至 {MAX_ROWS} 行、3 列的数组。")
        numeric = dtype.kind in "fiu" and dtype.itemsize in (1, 2, 4, 8) and not dtype.hasobject
        if name == "rgb" and dtype != np.dtype(np.uint8):
            raise RequestError("rgb 需要每行三个 uint8 通道。")
        if not numeric:
            raise RequestError(f"{name} 只接受实数坐标。")
        expected = shape[0] * 3 * dtype.itemsize
        if entry.file_size != stream.tell() + expected:
            raise RequestError(f"{name} 的尺寸与文件内容不符。")
        a = np.frombuffer(stream.read(expected), dtype=dtype).reshape(shape, order="F" if order else "C")
        if not np.isfinite(a).all() or float(np.max(a)) > 1e6 or float(np.min(a)) < -1e6:
            raise RequestError(f"{name} 含有非有限值或超出局部坐标范围。请先移到局部米制坐标系。")
        return name, a


def point_input(raw):
    if not 0 < len(raw) <= MAX_UPLOAD:
        raise RequestError("请使用 32 MiB 以内的 NPZ 文件。更大文件可从命令行构建。", 413)
    try:
        with ZipFile(BytesIO(raw)) as archive:
            entries = archive.infolist()
            names = {e.filename for e in entries}
            if not {"points.npy", "route.npy"} <= names:
                raise RequestError("缺少 points 或 route。请提供静态点云和按顺序排列的地面参考线。")
            if len(entries) != len(names) or not names <= FILES:
                raise RequestError("仅接受 points、route、rgb、check_points，每项最多一份。")
            if sum(e.file_size for e in entries) > MAX_EXPANDED:
                raise RequestError("数组总量超过 64 MiB。请切分成较短的路段或使用命令行。", 413)
            if any(e.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or e.flag_bits & 1 for e in entries):
                raise RequestError("请使用 np.savez 或 np.savez_compressed 保存数组。")
            data = dict(_matrix(archive, e) for e in entries)
    except RequestError:
        raise
    except (
        BadZipFile,
        CompressionError,
        OSError,
        ValueError,
        TypeError,
        OverflowError,
        EOFError,
        NotImplementedError,
        RuntimeError,
    ) as err:
        raise RequestError("无法读取 NPZ。请检查压缩内容、数组格式和文件完整性。") from err
    if "rgb" in data and data["rgb"].shape != data["points"].shape:
        raise RequestError("rgb 的行数须与 points 相同。")
    return data


def point_archive(arrays):
    out = BytesIO()
    np.savez_compressed(out, **arrays)
    return out.getvalue()


def specification(spec):
    fields(
        spec,
        (
            "id",
            "title",
            "radius_m",
            "spawn_m",
            "follow_route",
            "design",
            "synthetic",
            "input_sha256",
            "scenery",
        ),
    )
    key = spec.get("id")
    title = spec.get("title", key)
    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise RequestError("标识须以小写字母或数字开头，最多 64 位，可用连字符和下划线。")
    if not isinstance(title, str) or not title.isprintable() or not 1 <= len(title.strip()) <= 64:
        raise RequestError("请填写 1 至 64 字符的世界名称。")
    settings = dict(
        id=key,
        title=title.strip(),
        radius_m=number(spec.get("radius_m", 7), "radius_m", 2, 30),
        spawn_m=number(spec.get("spawn_m", 10), "spawn_m", 0, 5000),
        follow_route=spec.get("follow_route", True),
    )
    if type(settings["follow_route"]) is not bool:
        raise RequestError("请选择参考轨迹或起点航向。")
    if "design" in spec:
        if "input_sha256" in spec or "synthetic" in spec:
            raise RequestError("设计参数不能与上传的点云混用。")
        if "scenery" in spec:
            from .scenery.package import selection

            settings["scenery"] = selection(spec["scenery"])
        return {**settings, "design": parameters(spec["design"])}
    if "scenery" in spec:
        raise RequestError("合成环境仅适用于参数化道路。")
    digest = spec.get("input_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise RequestError("缺少点云输入摘要。")
    if type(spec.get("synthetic")) is not bool:
        raise RequestError("请选择点云来源。")
    return {**settings, "synthetic": spec["synthetic"], "input_sha256": digest}


def construct(package, spec, raw=b""):
    """Use the same geometry fit as the command line. Publish nothing here."""
    from tools.build_point_world import build

    design = spec.get("design")
    if design is not None:
        if raw:
            raise RequestError("参数化道路不接收文件。")
        inputs = make_road(design)
        raw = point_archive(inputs)
        source = dict(dataset="Parametric roadway", synthetic=True, design=design)
    else:
        if sha256(raw).hexdigest() != spec["input_sha256"]:
            raise RequestError("收到的文件与选择时的 SHA-256 不一致。", 409)
        inputs = point_input(raw)
        source = dict(dataset="Metric NPZ", synthetic=spec["synthetic"])
    source.update(sha256=sha256(raw).hexdigest(), source_id=spec["id"])
    route = inputs["route"].astype(float)
    lengths = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
    if np.any(lengths <= 0):
        raise RequestError("参考线有相邻重合的 XY 点，请去除重复位置。", 422)
    if lengths.sum() <= spec["spawn_m"] or lengths.sum() < 12:
        raise RequestError("参考线须长于起点里程，且至少覆盖 12 m。", 422)
    if lengths.sum() > 5000:
        raise RequestError("参考线超过 5 km，请拆成独立路段。", 422)
    try:
        manifest = build(
            package,
            spec["id"],
            spec["title"],
            inputs["points"],
            route,
            inputs.get("rgb"),
            inputs.get("check_points"),
            source,
            radius=spec["radius_m"],
            spawn_m=spec["spawn_m"],
            follow_route=spec["follow_route"],
        )
        if design is not None and "scenery" in spec:
            from .scenery.package import attach

            attach(package, manifest, spec["scenery"], spawn_m=spec["spawn_m"])
    except (ValueError, IndexError, OverflowError, FloatingPointError) as error:
        raise RequestError(
            "几何构建中断。请检查地面采样、起点覆盖和参考线方向。" + str(error)[:160], 422
        ) from error
    return dict(
        points=len(inputs["points"]),
        coordinates=len(route),
        check_points=len(inputs.get("check_points", ())),
        colored="rgb" in inputs,
        sha256=source["sha256"],
    )
