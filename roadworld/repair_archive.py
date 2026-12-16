"""Bounded offline review ZIPs. No uploads, external references or source photographs."""

from dataclasses import fields, replace
from hashlib import sha256
from io import BytesIO
import json
from math import prod
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

import numpy as np
from numpy.lib import format as npy
from PIL import Image

from .actor_fit import audit, summary
from .actor_projection import Colours
from .actor_repair import REASONS as ACTOR_REASONS, SCHEMA as ACTOR_SCHEMA
from .actor_splats import METHOD, ObjectModel, project
from .camera import _rigid_transform
from .static_repair import REASONS, RISKS, Repair

SCHEMA = "roadworld.repair-archive.v1"
STATIC = "roadworld.static-repair.v2"
DIAGNOSTIC = "roadworld.actor-diagnostic.v1"
MAX_BYTES = 256 * 1024**2
MAX_FILE = 128 * 1024**2
MAX_JSON = 4 * 1024**2
MAX_SIDE = 2048
MAX_VIEWS = 64
MAX_ROWS = 2_000_000
HASH = re.compile("[a-f0-9]{64}")
NAME = re.compile("[a-z0-9][a-z0-9.-]{0,47}")
LABEL = re.compile("[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}")
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _label(value):
    _require(
        type(value) in (str, int) and LABEL.fullmatch(str(value)) and ".." not in str(value), "unsafe label"
    )
    return str(value)


def _hash(value):
    _require(isinstance(value, str) and HASH.fullmatch(value), "invalid digest")
    return value


def _digest(data):
    return sha256(data).hexdigest()


def _folder(path):
    path = Path(path)
    _require(path.is_dir() and not path.is_symlink(), "expected a local result directory")
    return path.resolve(strict=True)


_UNPINNED = object()


def _read(folder, name, expected=_UNPINNED, limit=MAX_FILE):
    path = folder / name
    _require(
        re.fullmatch("[a-z0-9_.-]{1,64}", name) and path.is_file() and not path.is_symlink(),
        "missing or linked artifact",
    )
    _require(0 < path.stat().st_size <= limit, "input exceeds byte limit")
    with path.open("rb") as source:
        raw = source.read(limit + 1)
    _require(0 < len(raw) <= limit, "input exceeds byte limit")
    if expected is not _UNPINNED:
        _require(_digest(raw) == _hash(expected), "source digest differs")
    return raw


def _json(raw):
    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    result = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    json.dumps(result, allow_nan=False)
    _require(isinstance(result, dict), "expected JSON object")
    return result


def _arrays(raw):
    """Check compressed size and NPY lengths before NumPy can allocate anything."""
    result = {}
    with ZipFile(BytesIO(raw)) as z:
        items = z.infolist()
        _require(
            1 <= len(items) <= 48 and sum(v.file_size for v in items) <= MAX_BYTES, "NPZ budget exceeded"
        )
        for entry in items:
            key = entry.filename.removesuffix(".npy")
            _require(
                re.fullmatch("[A-Za-z_]{1,40}", key)
                and entry.orig_filename == key + ".npy"
                and key not in result
                and not entry.flag_bits & 1
                and entry.compress_type in (ZIP_STORED, ZIP_DEFLATED),
                "invalid array name or compression",
            )
            with z.open(entry) as stream:
                header = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}.get(
                    npy.read_magic(stream)
                )
                _require(header is not None, "unsupported NPY encoding")
                shape, fortran, dtype = header(stream)
                _require(
                    1 <= len(shape) <= 4
                    and all(type(n) is int and 0 <= n <= 32_000_000 for n in shape)
                    and dtype.kind in "biuf"
                    and dtype.itemsize in (1, 2, 4, 8),
                    "invalid numeric array",
                )
                size = prod(shape) * dtype.itemsize
                _require(size + stream.tell() == entry.file_size, "array length mismatch")
                result[key] = np.frombuffer(stream.read(size), dtype).reshape(
                    shape, order="F" if fortran else "C"
                )
    return result


def _check_arrays(values, shapes):
    _require(values.keys() == shapes.keys(), "array fields differ")
    for key, (shape, dtype) in shapes.items():
        _require(values[key].shape == shape and values[key].dtype == dtype, f"invalid {key} layout")


def _size(w, h):
    _require(all(type(v) is int and 0 < v <= MAX_SIDE for v in (w, h)), "invalid view size")


def _image(raw, mode, size):
    with Image.open(BytesIO(raw), formats=("PNG",)) as image:
        _require(image.size == size and image.mode == mode and not image.is_animated, "invalid PNG")
        return np.asarray(image)


def _png(columns):
    buffer = BytesIO()
    Image.fromarray(np.concatenate(columns, axis=1)).save(buffer, format="PNG", compress_level=2)
    return buffer.getvalue()


def _score(count, absolute):
    return dict(pixels=count, absolute_error=absolute, mae=absolute / (3 * count) if count else None)


def _pool(rows):
    counts = {k: sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]}
    scores = {}
    for key in rows[0]["scores"]:
        samples = [r["scores"][key] for r in rows]
        scores[key] = _score(sum(s["pixels"] for s in samples), sum(s["absolute_error"] for s in samples))
    return dict(counts=counts, scores=scores)


class _Bundle:
    def __init__(self, views):
        self.views = views
        self.data = {}
        self.size = 0

    def add(self, name, data):
        self.size += len(data)
        _require(
            NAME.fullmatch(name) and name not in self.data and self.size <= MAX_BYTES, "invalid ZIP budget"
        )
        self.data[name] = data
        return name

    def frame(self, index, planes, columns, **meta):
        h, w, _ = planes.shape
        return dict(
            index=index,
            width=w,
            height=h,
            image=self.add(f"v{index:03d}.png", _png(columns)),
            plane=self.add(f"v{index:03d}.u8", planes.tobytes()),
            **meta,
        )

    def save(self, path, manifest):
        manifest["files"] = {k: dict(bytes=len(v), sha256=_digest(v)) for k, v in self.data.items()}
        raw = json.dumps(
            manifest, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
        _require(
            len(raw) <= MAX_JSON and self.size + len(raw) + 256 * (len(self.data) + 2) <= MAX_BYTES,
            "archive too large",
        )
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            try:
                with ZipFile(stream, "w", compression=ZIP_STORED, allowZip64=False) as archive:
                    for name, data in {"manifest.json": raw, **self.data}.items():
                        archive.writestr(ZipInfo(name), data)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return manifest


def _static_arrays(values, flats, indices, donors, width):
    n, m = len(flats), len(indices)
    layout = dict(
        flat=((n,), np.int64),
        indices=((m,), np.int64),
        target_layer=((n,), np.uint8),
        native_source=((n,), np.uint8),
        target_z_m=((n,), np.float32),
    )
    for prefix in ("", "shifted_"):
        for name in ("reason", "contributors", "interpolated", "risk", "source_context"):
            layout[prefix + name] = (n,), np.uint8
        for name in ("rgb", "projected", "nearest"):
            layout[prefix + name] = (n, 3), np.uint8
        for name in ("spread", "confidence"):
            layout[prefix + name] = (n,), np.float32
        layout[prefix + "uv"] = (n, m, 2), np.float64
        layout[prefix + "weights"] = (n, m), np.float64
        layout[prefix + "dz_m"] = (n, m), np.float32
    _check_arrays(values, layout)
    _require(
        np.array_equal(values["flat"], flats) and np.array_equal(values["indices"], indices),
        "mask or source order differs",
    )
    native, depth = values["native_source"], values["target_z_m"]
    primary = np.isin(native, (1, 2, 4, 5))
    _require(
        np.all(native <= 7)
        and np.all(values["target_layer"] <= 2)
        and np.all(np.isnan(depth[~primary]))
        and np.all(np.isfinite(depth[primary]) & (depth[primary] > 0)),
        "invalid static geometry",
    )
    records = []
    for prefix in ("", "shifted_"):
        r = Repair(
            **{
                field.name: values[("" if field.name in ("flat", "indices") else prefix) + field.name]
                for field in fields(Repair)
            }
        )
        context = values[prefix + "source_context"]
        active = (r.contributors[:, None] & (1 << np.arange(m))) != 0
        _require(
            np.all(r.reason <= 2)
            and np.array_equal(r.reason == 1, ~primary)
            and np.all(r.risk <= 31)
            and np.array_equal(r.supported, r.contributors != 0)
            and np.all(r.contributors < 2**m)
            and not np.any((r.interpolated | context) & ~r.contributors),
            "invalid contributor flags",
        )
        _require(
            np.all(np.isfinite(r.weights))
            and np.all((r.weights >= 0) & (r.weights <= 1))
            and np.array_equal(r.weights > 0, active)
            and np.all(np.isfinite(r.dz_m[active]))
            and np.all(r.dz_m[active] >= 0)
            and np.all(np.isnan(r.dz_m[~active]))
            and np.all(np.isfinite(r.uv[active]))
            and np.all(np.isnan(r.uv[~active]))
            and np.all((r.confidence >= 0) & (r.confidence <= 1))
            and np.all((r.spread >= 0) & (r.spread <= 255)),
            "invalid source evidence",
        )
        for j, donor in enumerate(donors):
            coords = r.uv[active[:, j], j]
            _require(np.all((coords >= 0) & (coords < (width, donor["height"]))), "out-of-bounds source")
        _require(
            not any(np.any(v[~r.supported]) for v in (r.rgb, r.projected, r.nearest, r.risk)),
            "colour without support",
        )
        records.append(r)
    _require(np.array_equal(records[0].supported, np.isin(native, (2, 5))), "native support differs")
    return records


def _check_calibration(row, report, depth, normal, shifted):
    """Check both lookup directions, without assuming access to raw training photos."""
    pose = _rigid_transform(row["world_from_camera"], "target pose")
    inv = np.linalg.inv(np.asarray(row["K"], float))
    width = row["size"][0]
    left = np.cross([0, 0, 1], pose[:3, 2])
    shift = report["shift_left_m"]
    _require(not shift or np.linalg.norm(left) >= 1e-8, "invalid camera shift")
    delta = shift * left / max(np.linalg.norm(left), 1e-8)
    for j, index in enumerate(normal.indices):
        donor = report["donors"][str(index)]
        source = _rigid_transform(donor["world_from_camera"], "donor pose")
        optical = np.asarray(donor["K"], float) @ source[:3, :3].T
        offset = pose[:3, 3] - source[:3, 3]
        base = 1 / (1 + np.dot(offset, offset))
        for repair, translation in ((normal, offset), (shifted, offset + delta)):
            use = repair.weights[:, j] > 0
            y, x = np.divmod(repair.flat[use], width)
            rays = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x))))
            z = depth[use].astype(float)
            xyz = (rays @ (optical @ pose[:3, :3] @ inv).T) * z[:, None] + optical @ translation
            uv = xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-12)
            _require(np.allclose(uv, repair.uv[use, j], rtol=1e-10, atol=1e-8), "source projection differs")
            # The evidence stores absolute dz as float32, not the measured source Z.
            # Both possible signs must be considered when checking the weight.
            dz = repair.dz_m[use, j].astype(float)
            source_z = xyz[:, 2:] + dz[:, None] * np.array([-1.0, 1.0])
            tolerance = 0.24 + source_z * (2.0 / width)
            weight = base / (1 + 4 * (dz[:, None] / tolerance) ** 2)
            compatible = (
                (source_z > 0)
                & (dz[:, None] <= tolerance + 1e-6)
                & np.isclose(weight, repair.weights[use, j, None], rtol=2e-6, atol=1e-13)
            )
            _require(np.all(compatible.any(1)), "inconsistent depth or source weight")


def _details(values, normal, shifted):
    # Sparse sorted rows followed by a variable number of 16-byte source records.
    layout = np.dtype(
        [
            ("flat", "<u4"),
            ("reason", "u1"),
            ("interpolated", "u1"),
            ("contributors", "u1"),
            ("target_layer", "u1"),
            ("shifted_reason", "u1"),
            ("shifted_interpolated", "u1"),
            ("shifted_contributors", "u1"),
            ("shifted_source_context", "u1"),
            ("target_z_m", "<f4"),
            ("spread", "<f4"),
            ("confidence", "<f4"),
            ("nearest", "u1", (3,)),
            ("native_source", "u1"),
            ("offset", "<u4"),
        ]
    )
    counts = POPCOUNT[normal.contributors] + POPCOUNT[shifted.contributors]
    total = int(counts.sum())
    _require(len(counts) * 32 + total * 16 <= MAX_BYTES, "source table too large")
    headers = np.empty(len(counts), layout)
    for name in layout.names[:-1]:
        headers[name] = values[name]
    starts = counts.cumsum() - counts
    headers["offset"] = headers.nbytes + 16 * starts
    links = np.empty((total, 4), "<f4")
    for repair in (normal, shifted):
        mass = repair.weights.sum(1)
        for slot in range(len(repair.indices)):
            use = repair.weights[:, slot] > 0
            idx = starts[use]
            uv = repair.uv[use, slot]
            # Preserve the same nearest texel and bilinear neighbours at boundaries.
            hi = (np.floor(uv * 2) * 0.5 + 0.5).astype(np.float32)
            links[idx, :2] = np.minimum(uv, np.nextafter(hi, np.float32(-np.inf)))
            links[idx, 2] = repair.weights[use, slot] / mass[use]
            links[idx, 3] = repair.dz_m[use, slot]
            starts[use] += 1
    return headers.tobytes() + links.tobytes()


def _static_view(bundle, root, index, row, report):
    from tools.repair_view import summarize

    w, h = row["size"]
    _size(w, h)
    frame, camera, holdout = (_label(row[k]) for k in ("frame", "camera_id", "geometry_holdout"))
    _require(row["directory"] == f"{index:03d}" and row["native_verified"] is True, "unverified static row")
    folder = _folder(root / f"{index:03d}")
    hashes = row["artifacts_sha256"]
    expected = {"input", "reference", "repaired", "projected", "mask", "risk", "support", "source_context"}
    _require(set(hashes) == {n + ".png" for n in expected} | {"evidence.npz"}, "unexpected static artifacts")
    images = {}
    for name in expected:
        file = name + ".png"
        mode = "L" if name in {"mask", "risk", "support", "source_context"} else "RGB"
        data = _image(_read(folder, file, hashes[file]), mode, (w, h))
        if mode == "L":
            _require(np.all((data == 0) | (data == 255)), "non-binary mask")
            data = data != 0
        images[name] = data
    mask = images["mask"]
    flat = np.flatnonzero(mask)
    _require(0 < len(flat) <= MAX_ROWS, "invalid mask area")
    indices = row["donor_indices"]
    _require(
        0 < len(indices) <= 8
        and all(type(j) is int and 0 <= j < 65536 for j in indices)
        and len(set(indices)) == len(indices),
        "invalid donor list",
    )
    donors = []
    for j in indices:
        source = report["donors"][str(j)]
        _size(w, source["height"])
        donors.append(
            dict(
                index=j,
                frame=_label(source["frame"]),
                camera_id=_label(source["camera_id"]),
                image_sha256=_hash(source["source_sha256"]["image"]),
                height=source["height"],
            )
        )
    values = _arrays(_read(folder, "evidence.npz", hashes["evidence.npz"]))
    normal, shifted = _static_arrays(values, flat, indices, donors, w)
    _check_calibration(row, report, values["target_z_m"], normal, shifted)
    ref = images["reference"]
    for key, sparse in (
        ("support", normal.supported),
        ("risk", normal.risk != 0),
        ("source_context", values["source_context"] != 0),
    ):
        _require(np.array_equal(images[key][mask], sparse) and not images[key][~mask].any(), "mask mismatch")
    for key, sparse in (
        ("input", np.zeros_like(normal.rgb)),
        ("repaired", normal.rgb),
        ("projected", normal.projected),
    ):
        _require(
            np.array_equal(images[key][mask], sparse) and np.array_equal(images[key][~mask], ref[~mask]),
            "static comparison differs",
        )
    stats = summarize(ref[mask], values["target_layer"], normal, shifted, values["source_context"])
    _require(all(row[k] == v for k, v in stats.items()), "static metrics differ")
    if index not in bundle.views:
        return
    state = np.where(normal.supported, np.where(values["target_layer"] == 1, 2, 3), 1)
    plane = np.zeros((h, w, 4), np.uint8)
    plane[mask] = np.column_stack(
        (state, normal.risk, POPCOUNT[normal.contributors], values["source_context"])
    )
    wrong = images["input"].copy()
    wrong[mask] = shifted.rgb
    columns = [images[k] for k in ("input", "repaired", "reference", "projected")] + [wrong]
    counts = dict(
        stats["counts"], scored=stats["scores"]["repair"]["pixels"], changed=stats["counts"]["changed_static"]
    )
    return bundle.frame(
        index,
        plane,
        columns,
        frame=frame,
        camera_id=camera,
        details=bundle.add(f"v{index:03d}.bin", _details(values, normal, shifted)),
        donors=donors,
        source_sha256=hashes["evidence.npz"],
        geometry_holdout=holdout,
        scores=stats["scores"],
        counts=counts,
    )


def _static(bundle, root, report):
    rows = report["rows"]
    _require(
        type(report["synthetic"]) is bool
        and report["risks"] == {str(k): v for k, v in RISKS.items()}
        and report["reasons"] == {str(k): v for k, v in REASONS.items()}
        and report["rgb_range"] == [0, 255]
        and type(report["shift_left_m"]) in (int, float),
        "invalid static metadata",
    )
    public = _json(_read(root, "summary.json", report["summary_sha256"], MAX_JSON))
    expected = dict(
        schema="roadworld.static-repair-summary.v1",
        synthetic=report["synthetic"],
        views=len(rows),
        shift_left_m=report["shift_left_m"],
        **_pool(rows),
    )
    _require(report["summary"] == _pool(rows) and public == expected, "static aggregate differs")
    donors = report["donors"]
    _require(
        set(donors) == {str(j) for row in rows for j in row["donor_indices"]}, "unexpected donor metadata"
    )

    def group(v):
        label = _label(v["capture_id"])
        return str(int(label)) if label.isdigit() else label

    seen = {group(r) for r in rows}
    images = [_hash(r["source_sha256"]["image"]) for r in [*rows, *donors.values()]]
    _require(
        not seen.intersection(group(d) for d in donors.values()) and len(images) == len(set(images)),
        "holdout and source overlap",
    )
    for group_rows in (rows, donors.values()):
        samples = [(group(r), _label(r["camera_id"])) for r in group_rows]
        _require(len(set(samples)) == len(samples), "duplicate exposure")
    data = [_static_view(bundle, root, i, r, report) for i, r in enumerate(rows)]
    return dict(
        kind="static",
        name=_label(report["world"]),
        version=_hash(report["version"]),
        synthetic=report["synthetic"],
        diagnostic=False,
        parent_sha256=None,
        columns=["input", "repair", "reference", "projected", "shifted"],
        warning="仅限本机复核。包含留出画面。无供体区域不代表已修复，错位比较只用共同支持域。",
        risks=report["risks"],
        reasons=report["reasons"],
        shift_left_m=report["shift_left_m"],
        appearance_sha256=_hash(report["appearance_sha256"]),
        views=[data[i] for i in bundle.views],
    )


def export_repair(result, out, *, parent=None, views=None):
    """Validate every source row and export only explicitly selected comparisons."""
    root = _folder(result)
    path = Path(out)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    _require(
        path.suffix.lower() == ".zip" and not path.resolve().is_relative_to(root), "choose a new separate ZIP"
    )
    reports = [name for name in ("report.json", "diagnostic.json") if (root / name).exists()]
    _require(len(reports) == 1, "choose one unambiguous result")
    raw = _read(root, reports[0], limit=MAX_JSON)
    report = _json(raw)
    schema = report["schema"]
    _require(
        schema in (METHOD, DIAGNOSTIC, STATIC)
        and (schema == DIAGNOSTIC) == (reports[0] == "diagnostic.json"),
        "unknown result schema",
    )
    rows = report["rows" if schema == STATIC else "checks"]
    _require(isinstance(rows, list) and 1 <= len(rows) <= MAX_VIEWS, "invalid view count")
    chosen = list(range(len(rows))) if views is None else list(views)
    _require(
        1 <= len(chosen) <= MAX_VIEWS
        and all(type(i) is int and 0 <= i < len(rows) for i in chosen)
        and len(set(chosen)) == len(chosen),
        "invalid view selection",
    )
    bundle = _Bundle(chosen)
    if schema == STATIC:
        _require(parent is None, "static comparison must not specify a parent")
        meta = _static(bundle, root, report)
    else:
        _require(parent is not None, "actor comparison requires its parent")
        baseline = _folder(parent)
        _require(not path.resolve().is_relative_to(baseline), "choose a ZIP outside the parent")
        meta = _actor(bundle, root, report, baseline)
    manifest = dict(
        schema=SCHEMA, report_sha256=_digest(raw), total_views=len(rows), **meta, **_pool(meta["views"])
    )
    return bundle.save(path, manifest)


def _model(folder, digest):
    arrays = _arrays(_read(folder, "object.npz", digest))
    _require(
        set(arrays)
        == {"size", "xyz", "rgba", "covariance"} | {"source_" + k for k in Colours.__annotations__},
        "expected complete rigid model",
    )
    atlas = Colours(**{k: arrays.pop("source_" + k) for k in Colours.__annotations__}).validate()
    return ObjectModel(guide=atlas, **arrays).validate()


def _verify_links(guide, proof, views, requested, manual):
    """Check frame membership, temporal independence and the stored nearest texel."""
    from .actor_repair import _project

    offsets = proof["offsets"]
    target = proof["target"]
    donors = proof["donors"]
    visible = guide.colours[:, 3] >= 128
    eligible = visible & ~requested if manual else visible
    _require(
        np.all((donors >= -1) & (donors < len(visible))) and not np.any(donors[~visible[target]] != -1),
        "unobserved atlas link",
    )
    bounds = np.searchsorted(target, offsets)
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        slots, origins = [], []
        times = {views[i]["time_s"]}
        groups = {views[i]["capture_id"]}
        for slot in range(8):
            block = donors[a:b, slot]
            positive = block[block >= 0]
            if not len(positive):
                continue
            j = int(np.searchsorted(offsets[1:], positive[0], side="right"))
            _require(
                np.all((positive >= offsets[j]) & (positive < offsets[j + 1]))
                and views[j]["time_s"] not in times
                and views[j]["capture_id"] not in groups,
                "invalid source group",
            )
            times.add(views[j]["time_s"])
            groups.add(views[j]["capture_id"])
            slots.append(slot)
            origins.append(j)
        if slots:
            for start in range(a, b, 16384):
                block = slice(start, min(start + 16384, b))
                use = visible[target[block]]
                projected = _project(guide, offsets, i, target[block][use], origins, eligible, 0.0)
                _require(
                    np.array_equal(projected[:, : len(slots)], donors[block][use][:, slots]),
                    "source projection differs",
                )


def _atlas(bundle, root, model, info, candidate_hash):
    diagnostic = candidate_hash is None
    from types import SimpleNamespace
    from .actor_repair import _consensus, _regions

    guide = model.guide
    views = info["fit_views"]
    _require(
        info["atlas_pixels"] == len(guide.colours)
        and info["visible_pixels"] == int((guide.colours[:, 3] >= 128).sum())
        and len(views) == len(guide.shapes)
        and info["status_names"] == list(ACTOR_REASONS)
        and info["mode"] == ("detect" if diagnostic else "regions")
        and (info["regions"] is None) == diagnostic
        and info["estimator"] in ("mean", "single")
        and (not diagnostic or info["estimator"] == "single"),
        "inconsistent repair mode",
    )
    meta = []
    offsets = np.r_[0, np.cumsum(guide.shapes.prod(1))]
    for i, v in enumerate(views):
        h, w = guide.shapes[i]
        _require(
            v["width"] == w and v["height"] == h and type(v["time_s"]) in (float, int), "fit crop differs"
        )
        meta.append(
            dict(
                frame=_label(v["capture_id"]),
                camera_id=_label(v["camera_id"]),
                width=int(w),
                height=int(h),
                offset=int(offsets[i]),
            )
        )
    _require(len(set((v["frame"], v["camera_id"]) for v in meta)) == len(meta), "duplicate fit frame")
    requested = _regions(
        [SimpleNamespace(stamp=v["frame"], sensor=v["camera_id"]) for v in meta], guide, info["regions"]
    )
    n = int(requested.sum())
    _require(n <= MAX_ROWS and n == info["requested"], "atlas request count differs")
    values = _arrays(_read(root, "provenance.npz", info["provenance_sha256"]))
    _check_arrays(
        values,
        dict(
            target=((n,), np.int32),
            donors=((n, 8), np.int32),
            selected=((n,), np.int32),
            weights=((n, 8), np.float32),
            support=((n,), np.uint8),
            status=((n,), np.uint8),
            consensus=((n,), bool),
            before=((n, 3), np.uint8),
            after=((n, 3), np.uint8),
            offsets=(offsets.shape, np.int64),
        ),
    )
    target, donors, status = values["target"], values["donors"], values["status"]
    accepted = status == 0
    changed = (values["before"] != values["after"]).any(1)
    _require(
        np.array_equal(offsets, values["offsets"])
        and np.array_equal(target, np.flatnonzero(requested))
        and np.array_equal(guide.colours[target, :3], values["before"])
        and np.all(status < len(ACTOR_REASONS))
        and int(changed.sum()) == info["changed"]
        and int(accepted.sum()) == info["supported"]
        and info["rejected"] == {k: int((status == j).sum()) for j, k in enumerate(ACTOR_REASONS) if j},
        "wrong edit locations or totals",
    )
    _verify_links(guide, values, views, requested, not diagnostic)
    rgb = guide.colours[:, :3]
    colors = guide.colours.copy()
    available = (donors >= 0).sum(1)
    for a in range(0, n, 16384):
        rows = slice(a, a + 16384)
        slots = donors[rows]
        selected, support, codes = _consensus(rgb, slots)
        count = available[rows]
        valid = slots >= 0
        predicted = rgb[target[rows]].copy()
        if info["estimator"] == "mean":
            use = count > 0
            weights = valid / np.maximum(count, 1)[:, None]
            total = (rgb[slots.clip(min=0)] * valid[:, :, None]).sum(1)
            predicted[use] = np.rint(total[use] / count[use, None]).astype(np.uint8)
            selected.fill(-1)
            codes[use] = 0
        else:
            use = accepted[rows]
            _require(np.all(codes[use] == 0), "selected source lacks consensus")
            selected[~use] = -1
            weights = (selected[:, None] == slots) & use[:, None]
            predicted[use] = rgb[selected[use]]
        codes[guide.colours[target[rows], 3] < 128] = 1
        if diagnostic:
            rejected = (codes == 0) & np.isin(status[rows], (4, 5))
            codes[rejected] = status[rows][rejected]
        _require(
            np.array_equal(codes, status[rows])
            and np.array_equal(values["support"][rows], support)
            and np.array_equal(values["consensus"][rows], (support >= 2) & (2 * support > count))
            and np.array_equal(values["selected"][rows], selected)
            and np.array_equal(values["weights"][rows], weights.astype(np.float32))
            and np.array_equal(predicted, values["after"][rows]),
            "edit replay differs",
        )
        colors[target[rows], :3] = predicted
    _require(
        info["one_available"] == int((accepted & (available == 1)).sum())
        and info["conflicting"] == int((accepted & (available >= 2) & ~values["consensus"]).sum()),
        "invalid support summary",
    )
    if not diagnostic:
        candidate = _model(root, candidate_hash)
        _require(
            all(
                np.array_equal(getattr(candidate, k), getattr(model, k))
                for k in ("size", "xyz", "rgba", "covariance")
            )
            and all(
                np.array_equal(getattr(candidate.guide, k), v)
                for k, v in vars(guide).items()
                if k != "colours"
            )
            and np.array_equal(candidate.guide.colours, colors),
            "model differs from parent plus edits",
        )
    else:
        candidate = replace(model, guide=replace(guide, colours=colors))
    layout = np.dtype(
        [
            ("target", "<u4"),
            ("before", "u1", (3,)),
            ("after", "u1", (3,)),
            ("consensus", "u1"),
            ("support", "u1"),
            ("links", [("donor", "<i4"), ("weight", "<f4")], (8,)),
        ]
    )
    table = np.empty(int(changed.sum()), layout)
    for k in layout.names[:-1]:
        table[k] = values[k][changed]
    table["links"]["donor"] = donors[changed]
    table["links"]["weight"] = values["weights"][changed]
    return candidate, dict(
        file=bundle.add("atlas.bin", table.tobytes()),
        views=meta,
        provenance_sha256=info["provenance_sha256"],
        **{
            k: info[k]
            for k in ("changed", "requested", "supported", "one_available", "conflicting", "estimator")
        },
    )


def _actor_sample(folder, index, row, child, model):
    stem = f"check-{index:03d}"
    _require(row["samples"] == stem + ".npz", "sample ordering differs")
    arrays = _arrays(_read(folder, stem + ".npz", row["sha256"]))
    h, w = arrays["valid"].shape
    _size(w, h)
    shapes = dict(valid=((h, w), bool), camera_from_object=((4, 4), np.float64), K=((3, 3), np.float64))
    for k in ("reference", "before", "fit", "shifted", "guided"):
        shapes[k] = ((h, w, 4), np.float32)
    _check_arrays(arrays, shapes)
    _require(
        all(np.isfinite(v).all() for v in arrays.values())
        and all(v.min() >= -1e-5 and v.max() <= 1.00001 for v in arrays.values() if v.ndim == 3)
        and np.array_equal(arrays["fit"][:, :, 3], arrays["guided"][:, :, 3])
        and audit(arrays) == row["scores"],
        "invalid optical samples or score",
    )
    camera = _rigid_transform(arrays["camera_from_object"], "check pose")
    stencil = project(model, camera, arrays["K"], (h, w))
    rendered = stencil.draw(model.rgba)
    projected, _ = model.guide.apply(model, stencil, camera, arrays["K"], rendered)
    _require(
        np.array_equal(rendered, arrays["fit"]) and np.array_equal(projected, arrays["guided"]),
        "optical sample does not match its model",
    )
    raw = _read(folder, stem + ".png", row["preview_sha256"] if child else _UNPINNED)
    preview = _image(raw, "RGB", (w * 4, h))
    for i, key in enumerate(("reference", "fit", "guided", "shifted")):
        sample = arrays[key]
        matte = sample[:, :, :3] + (1 - sample[:, :, 3:4]) * np.array([0.86, 0.89, 0.93])
        _require(np.array_equal(preview[:, i * w : (i + 1) * w], _rgb(matte)), "optical preview differs")
    return arrays


def _rgb(array):
    return np.rint(array[:, :, :3].clip(0, 1) * 255).astype(np.uint8)


def _actor(bundle, root, report, baseline):
    diagnostic = report["schema"] == DIAGNOSTIC
    info = report["repair"]
    _require(
        info["schema"] == ACTOR_SCHEMA
        and diagnostic == (report["sha256"] is None)
        and diagnostic == (not (root / "object.npz").exists()),
        "incorrect candidate type",
    )
    parent = _json(_read(baseline, "report.json", info["parent_report_sha256"], MAX_JSON))
    _require(
        parent["schema"] == METHOD
        and "repair" not in parent
        and parent["sha256"] == info["parent_sha256"]
        and parent["summary"]["guided"] == info["before"]
        and len(report["checks"]) == len(parent["checks"])
        and all(
            parent[k] == report[k] for k in ("source", "size_m", "gaussians", "seed", "budget", "training")
        ),
        "different original run",
    )
    for record in (parent, report):
        _require(summary(record["checks"]) == record["summary"], "aggregate score mismatch")
    model = _model(baseline, parent["sha256"])
    candidate, atlas = _atlas(bundle, root, model, info, report["sha256"])
    fit_ids = {r["frame"] for r in atlas["views"]}
    fit_times = {v["time_s"] for v in info["fit_views"]}
    records = {}
    seen = set()
    for i, (a, b) in enumerate(zip(parent["checks"], report["checks"])):
        key = (_label(a["capture_id"]), _label(a["camera_id"]))
        _require(
            key not in seen
            and key[0] not in fit_ids
            and a["time_s"] not in fit_times
            and all(a[k] == b[k] for k in ("capture_id", "camera_id", "time_s")),
            "exposure mismatch",
        )
        seen.add(key)
        old = _actor_sample(baseline, i, a, False, model)
        new = _actor_sample(root, i, b, True, candidate)
        _require(
            all(
                np.array_equal(old[k], new[k])
                for k in ("reference", "valid", "fit", "before", "shifted", "K")
            )
            and np.allclose(old["camera_from_object"], new["camera_from_object"], rtol=1e-14, atol=1e-14),
            "non-RGB sample change",
        )
        if i not in bundle.views:
            continue
        columns = [_rgb(v) for v in (old["guided"], new["guided"], new["reference"], new["shifted"])]
        valid = new["valid"]
        foreground = valid & (new["reference"][:, :, 3] >= 0.5)
        changed = valid & np.any(columns[0] != columns[1], axis=2)
        coverage = np.rint(new["guided"][:, :, 3].clip(0, 1) * 255).astype(np.uint8)
        plane = np.stack((valid, foreground, changed, coverage), axis=2).astype(np.uint8)
        counts = dict(
            requested=valid.size,
            supported=int(valid.sum()),
            scored=int(foreground.sum()),
            changed=int(changed.sum()),
            changed_foreground=int((changed & foreground).sum()),
        )
        scores = {
            k: _score(v["foreground"], v["foreground_absolute"])
            for k, v in (
                ("before", a["scores"]["guided"]),
                ("repair", b["scores"]["guided"]),
                ("shifted", b["scores"]["shifted"]),
            )
        }
        records[i] = bundle.frame(
            i,
            plane,
            columns,
            frame=key[0],
            camera_id=key[1],
            details=None,
            donors=[],
            source_sha256=b["sha256"],
            before_sha256=a["sha256"],
            counts=counts,
            scores=scores,
        )
    source = parent["source"]
    synthetic = source["geometry"] == "authored_surface" and source["silhouette"] == "rendered_instance"
    return dict(
        kind="actor",
        name=_label(source["model"]),
        version=_hash(report["sha256"] or info["provenance_sha256"]),
        synthetic=synthetic,
        diagnostic=diagnostic,
        parent_sha256=parent["sha256"],
        columns=["before", "repair", "reference", "shifted"],
        shift_camera_x_m=0.5,
        warning="仅限本机复核。包含留出画面。"
        + ("自动诊断可能误改真实细节，未导出模型。" if diagnostic else "估计色仅覆盖已有图集。"),
        atlas=atlas,
        views=[records[i] for i in bundle.views],
    )
