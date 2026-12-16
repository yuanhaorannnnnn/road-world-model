"""Validation of offline, masked held-out image measurements for one world.

These checks bind a report to the files currently installed and check the
split and the arithmetic. They cannot establish camera calibration accuracy.
"""

from hashlib import sha256
import json
import math
import re


def check_split(captures, inputs, source):
    if captures & {str(view.get("capture_id", view["frame"])) for view in inputs["views"]}:
        raise ValueError("check frame also used as an appearance source")
    checks = source.get("check_indices") if isinstance(source, dict) else None
    if checks is None:
        return "unknown"
    reserved = set(map(str, checks))
    if captures.issubset(reserved):
        return "reserved_scans"
    if (
        source.get("dataset") == "Body-frame PLY sequence"
        and source.get("inputs_sha256")
        and all(
            s.isascii()
            and s.isdigit()
            and f"lidar/background/{int(s):06d}.ply" not in source["inputs_sha256"]
            for s in captures - reserved
        )
    ):
        return "outside_fit_scans"
    raise ValueError("check frame not reserved by the geometry builder")


def metrics_for(pack):
    fields = {
        "ground_before": "ground",
        "ground_after": "ground",
        "static_before": "common",
        "static_after": "common",
    }
    if pack.get("parallax"):
        fields.update(
            unchanged="shared_extra",
            rotation="shared_extra",
            calibrated="shared_extra",
            all_extra="extra_static",
        )
    return fields


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("invalid image digest")
    return value


def _absolute(count, mae):
    if not count and mae is None:
        return 0
    if not count or type(mae) not in (int, float) or not 0 <= mae <= 255:
        raise ValueError("invalid RGB error")
    n = mae * count * 3
    if not math.isclose(n, round(n), rel_tol=0, abs_tol=1e-5):
        raise ValueError("RGB error does not match an integer sum")
    return round(n)


def _counts(row, parallax):
    n = row["pixels"]
    if type(n) != int or not 0 < n <= 1920 * 1920 * 4:
        raise ValueError("invalid pixel count")
    keys = [
        "ground",
        "common",
        "static",
        "old_visible",
        "new_visible",
        "missing",
        "lost",
        "new_depth_from_mesh",
        "new_depth_from_context",
    ]
    if parallax:
        keys += ["vacant", "extra_static", "extra_invalid", "extra_sky", "shared_extra"]
    if any(type(row[k]) != int or not 0 <= row[k] <= n for k in keys):
        raise ValueError("invalid support count")
    if (
        not row["ground"] <= row["common"] <= min(row["static"], row["old_visible"] - row["lost"])
        or row["new_visible"] + row["missing"] != n
        or row["new_visible"] + row["lost"]
        != row["old_visible"] + row["new_depth_from_mesh"] + row["new_depth_from_context"]
    ):
        raise ValueError("inconsistent static support")
    if parallax and (
        not row["shared_extra"] <= row["extra_static"] <= row["vacant"] <= row["static"] - row["common"]
        or row["vacant"] + row["extra_sky"] + row["extra_invalid"] > row["missing"]
    ):
        raise ValueError("inconsistent colour-only support")


def validate_photo_check(doc, world):
    if (
        not world.appearance
        or not world.appearance_digest
        or doc["appearance_sha256"] != world.appearance_digest
    ):
        raise ValueError("appearance report and active renderer differ")
    raw = (world.appearance / "index.json").read_bytes()
    if sha256(raw).hexdigest() != world.appearance_digest:
        raise ValueError("appearance changed since activation")
    inputs = json.loads(raw)
    fields = metrics_for(inputs)
    if "camera_shift" in doc:
        fields.update(registered_rgb="visible_pair", shifted_rgb="visible_pair")
    rows = doc["rows"]
    source = world.manifest.get("source")
    synthetic = isinstance(source, dict) and source.get("synthetic")
    if (
        not isinstance(rows, list)
        or not rows
        or set(doc["totals"]) != set(fields)
        or doc["rgb_range"] != [0, 255]
        or doc["pose_scope"] != ("synthetic cameras only" if synthetic else "recorded cameras only")
        or not 0 < doc["ground_band_m"]
    ):
        raise ValueError("incompatible image check")
    captures = {row["capture_id"] for row in rows}
    if check_split(captures, inputs, world.manifest.get("source")) != doc["geometry_holdout"]:
        raise ValueError("geometry split does not match the claimed holdout")
    seen = {v["source_sha256"]["image"] for v in inputs["views"]}
    frames = set()
    exposures = set()
    errors = {k: 0 for k in fields}
    counts = {k: 0 for k in fields}
    for row in rows:
        if not all(isinstance(row[k], str) and row[k] for k in ("frame", "capture_id", "camera_id")):
            raise ValueError("invalid frame identifier")
        exposure = (row["capture_id"], row["camera_id"])
        digest = _digest(row["source_sha256"]["image"])
        if exposure in exposures or row["frame"] in frames or digest in seen:
            raise ValueError("duplicate image, exposure or appearance input")
        frames.add(row["frame"])
        exposures.add(exposure)
        seen.add(digest)
        _counts(row, "all_extra" in fields)
        if "atlas" in row:
            grid = row["atlas"]
            _digest(grid["sha256"])
            if (
                grid["schema"] != "roadworld.photo-grid.v1"
                or grid["width"] != inputs["width"]
                or grid["width"] * grid["height"] != row["pixels"]
                or type(grid["height"]) != int
            ):
                raise ValueError("inconsistent image grid")
        for key, field in fields.items():
            counts[key] += row[field]
            errors[key] += _absolute(row[field], row[key])
    for key, total in doc["totals"].items():
        if (
            total["pixels"] != counts[key]
            or total["absolute_error"] != errors[key]
            or _absolute(counts[key], total["mae"]) != errors[key]
        ):
            raise ValueError(f"inconsistent pooled image error: {key}")
    return doc


def check_image(evidence, doc, index):
    """Only serve the exact masked view a local operator included by digest."""
    if doc is None or index < 0 or index >= len(doc["rows"]) or "atlas" not in doc["rows"][index]:
        raise FileNotFoundError("view not available")
    folder = evidence / (doc["version"] + ".appearance-check.views")
    expected = _digest(doc["rows"][index]["atlas"]["sha256"])
    path = (folder / (expected + ".png")).resolve()
    if not path.is_relative_to(evidence.resolve()) or not path.is_relative_to(folder.resolve()):
        raise ValueError("image outside evidence package")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("masked image changed")
    return raw
