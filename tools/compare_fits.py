"""Compare local photo checks without confusing coverage with accuracy.

Use directories produced by tools.verify_reconstruction, not exported
screenshots. Supports two or more model outputs at the same exposures. A
changed exposure, guide, calibration, pose or shifted control invalidates the
comparison. Recompute each original check before pooling raw RGB errors.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from roadworld.appearance import STATIC
from roadworld.image_evaluation import check_files
from roadworld.reconstruction import paired_summary
from roadworld.scene import file_sha256


SHARED = ("world", "version", "appearance", "calibration_sha256", "geometry_split", "shift_left_m")
EXPOSURE = ("frame", "capture", "camera", "group", "size", "source_sha256")
FIXED = (
    "reference",
    "mask",
    "pose",
    "shifted_pose",
    "K",
    "texture_source",
    "points",
    "texture",
    "points_z",
    "texture_z",
)
DIGEST = re.compile(r"[a-f0-9]{64}")


def _identity(row, fields):
    return {k: row[k] for k in fields}


def _checked(root):
    raw = (root / "report.json").read_bytes()
    doc = json.loads(raw)
    check_files(root, doc)
    identity = _identity(doc, SHARED)
    origin = _identity(doc, ("fit_sha256", "checkpoint_sha256"))
    calibration = doc["calibration_sha256"]
    if not isinstance(calibration, dict) or not calibration or not all(
        key and isinstance(value, str) and DIGEST.fullmatch(value) for key, value in calibration.items()
    ):
        raise ValueError("Invalid calibration source hashes")
    for key in ("version", "appearance", *origin):
        value = doc[key]
        if not isinstance(value, str) or not DIGEST.fullmatch(value):
            raise ValueError(f"Invalid identity for {key}")
    origin["report_sha256"] = sha256(raw).hexdigest()
    origin["visual_runtime"] = doc.get("visual_runtime")
    exposures = {}
    images = set()
    for i, row in enumerate(doc["views"]):
        key = (row["capture"], row["camera"])
        image = row["source_sha256"]["image"]
        if key in exposures or image in images:
            raise ValueError("Duplicate check exposure")
        exposures[key] = (root / f"{i:04d}.npz", row)
        images.add(image)
    return identity, origin, exposures


def _read(sample):
    path, row = sample
    if file_sha256(path) != row["archive_sha256"]:
        raise ValueError("Changed exposure after checking")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _observe(exposure, archives, role):
    base = next(iter(archives.values()))
    reference = base["reference"]
    if list(reference.shape[:2][::-1]) != exposure["size"]:
        raise ValueError("Image size differs from exposure")
    fixed = FIXED + (("reference_z",) if "reference_z" in base else ())
    for block in archives.values():
        if ("reference_z" in block) != ("reference_z" in base):
            raise ValueError("Reference depth availability changed")
        for k in fixed:
            a, b = base[k], block[k]
            if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
                raise ValueError(f"Unmatched observation or guide: {k}")
    static = base["mask"] == STATIC

    def support(z):
        return np.isfinite(z) & (z > 0)

    common = static & support(base["texture_z"]) & support(base["points_z"])
    covered = {}
    for name, data in archives.items():
        live = support(data["gaussian_z"])
        covered[name] = int((static & live).sum())
        common &= live
    row = dict(
        **exposure,
        static=int(static.sum()),
        common=int(common.sum()),
        common_sha256=sha256(np.packbits(common).tobytes()).hexdigest(),
        gaussian_visible=covered,
        scores={},
        rgb_abs_sum={},
    )
    for name, data in archives.items():
        diff = np.abs(data[role].astype(np.int16) - reference)
        sums = dict(static=int(diff[static].sum()), common=int(diff[common].sum()))
        row["rgb_abs_sum"][name] = sums
        row["scores"][name] = sums["common"] / (3 * row["common"]) if row["common"] else None
    return row


def compare_fits(checks, role="gaussian"):
    if role not in ("gaussian", "layered"):
        raise ValueError("Expected the original-pose Gaussian or layered result")
    if len(checks) < 2:
        raise ValueError("Supply at least two independent check directories")
    shared = None
    runs = {}
    tables = {}
    for name, path in checks.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", name):
            raise ValueError("Use short distinct labels for each run")
        identity, runs[name], tables[name] = _checked(Path(path))
        if shared is not None and shared != identity:
            raise ValueError("Unmatched world, exposures, calibration or shift")
        shared = identity
    base = next(iter(tables.values()))
    if any(table.keys() != base.keys() for table in tables.values()):
        raise ValueError("Require the same exposure set, including failures")
    rows = []
    for key, (_, ref) in base.items():
        exposure = _identity(ref, EXPOSURE)
        if any(_identity(table[key][1], EXPOSURE) != exposure for table in tables.values()):
            raise ValueError("Unmatched exposure metadata")
        blocks = {name: _read(table[key]) for name, table in tables.items()}
        rows.append(_observe(exposure, blocks, role))
        del blocks
    by_camera = {}
    for camera in dict.fromkeys(row["camera"] for row in rows):
        group = [row for row in rows if row["camera"] == camera]
        by_camera[camera] = dict(views=len(group), domains=paired_summary(group)["domains"])
    return dict(
        schema="roadworld.fit-comparison.v1",
        inputs=shared,
        runs=runs,
        role=role,
        cameras=by_camera,
        **paired_summary(rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", nargs=2, action="append", required=True, metavar=("NAME", "DIR"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--role", choices=("gaussian", "layered"), default="gaussian")
    args = p.parse_args()
    if len(dict(args.check)) != len(args.check):
        p.error("Run labels must be distinct")
    try:
        result = compare_fits(dict(args.check), args.role)
        body = json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2)
        with args.out.open("x", encoding="utf-8") as f:
            f.write(body + "\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(result["domains"], allow_nan=False))


if __name__ == "__main__":
    main()
