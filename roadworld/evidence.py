"""Verify the identity and internal consistency of locally supplied evidence.

Operators provide these bundles alongside the packages. These checks do not
substitute for reprojection from source images or review of the annotations.
"""

import json
import math

import numpy as np

from .alignment import assess
from .depth_checks import validate_depth_check
from .photo_checks import validate_photo_check
from .pose_checks import validate_pose
from .registration import validate_registration
from .mark_rays import check_world_pixels, registered_cameras


def read_evidence(path, world, kind):
    def invalid(token):
        raise ValueError(f"non-finite number {token}")

    doc = json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid)
    if (
        not isinstance(doc, dict)
        or doc["schema"] != f"roadworld.{kind}.v1"
        or doc["world"] != world.key
        or doc["version"] != world.version
    ):
        raise ValueError("evidence world/version mismatch")
    # Catch JSON numbers that overflow float (for instance 1e999).
    json.dumps(doc, allow_nan=False)
    if kind == "alignment":
        return validate_alignment(doc, world)
    if kind == "appearance-check":
        checked = validate_photo_check(doc, world)
        return validate_pose(path, checked) if "camera_shift" in doc else checked
    if kind == "context-check":
        return validate_depth_check(path, doc, world)
    validate_registered_comparison(doc)
    marks = doc["evidence"]["registration"]
    if any("uv" in sample for sample in marks["samples"]):
        check_world_pixels(world, registered_cameras(world, marks), marks["samples"], grid=True)
    return doc


def validate_registered_comparison(doc):
    if doc.get("kind") != "registered" or doc["gap_basis"] != "rear_axles":
        raise ValueError("expected registered rear-axle comparison")
    a, b = (doc["runs"][k] for k in ("approach", "early_brake"))
    if not a["frames"] or len(a["frames"]) != len(b["frames"]) or doc["dt"] <= 0:
        raise ValueError("comparison lengths do not match")
    for run in (a, b):
        for i, f in enumerate(run["frames"], 1):
            if abs(f["t"] - i * doc["dt"]) > 1e-7 or len(f["ego"]) != 7 or len(f["npc"]) != 7:
                raise ValueError("inconsistent pose or time in registered comparison")
        if not math.isclose(min(f["gap"] for f in run["frames"]), run["min_gap"], abs_tol=1e-7):
            raise ValueError("inconsistent reported minimum gap")
    if len(doc["evidence"]["shifted_track"]) != len(a["frames"]):
        raise ValueError("inconsistent shifted trajectory length")
    return validate_registration(doc)


def validate_alignment(doc, world, *, ray_result=None):
    samples = []
    digests = {}
    for sample in doc["samples"]:
        frame = doc["frames"][sample["frame"]]
        if (
            frame["group"] != sample["group"]
            or digests.setdefault(frame["image_sha256"], sample["group"]) != sample["group"]
        ):
            raise ValueError("inconsistent frame split")
        point = sample["xyz_m"]
        if point is not None:
            z, _ = world.surface.heights(point[:2])
            # Numerical precision of the float32 triangle export vs. the
            # height grid, not an accuracy budget for lane registration.
            if not np.isfinite(z) or not math.isclose(point[2], float(z), abs_tol=1e-4):
                raise ValueError("mark is not supported by this contact surface")
        samples.append({k: sample[k] for k in ("frame", "group", "edge", "uv", "xyz_m")})
    derived = assess(samples, world.manifest["spawn"], doc["shift_m"])

    def consistent(left, right):
        if isinstance(left, dict):
            return (
                isinstance(right, dict)
                and left.keys() == right.keys()
                and all(consistent(v, right[k]) for k, v in left.items())
            )
        if isinstance(left, list):
            return (
                isinstance(right, list)
                and len(left) == len(right)
                and all(consistent(a, b) for a, b in zip(left, right))
            )
        if isinstance(left, float):
            return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
        return left == right

    if not all(consistent(value, doc[key]) for key, value in derived.items()):
        raise ValueError("lane observations do not reproduce the recorded statistics")
    result = check_world_pixels(world, doc["frames"], doc["samples"])
    if ray_result is not None:
        ray_result.update(result)
    return doc


def alignment_summary(doc):
    if not doc:
        return None
    return dict(
        checks=doc["reference"]["n"],
        p95_m=doc["reference"].get("abs_p95_m"),
        edges=sum(v["status"] == "checked" for v in doc["boundaries"].values()),
        shift_m=doc["shift_m"],
        control=doc["relative_control"],
    )
