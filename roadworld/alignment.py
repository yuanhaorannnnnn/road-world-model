"""Local lane-mark consistency checks, independent of data source and simulation policy."""

from collections import defaultdict
import math

import numpy as np

from .camera import _rigid_transform


def camera_model(camera):
    pose = _rigid_transform(camera["world_from_camera"], "world_from_camera")
    k = np.asarray(camera["K"], dtype=float)
    distortion = np.asarray(camera["distortion_k1_k2_p1_p2_k3"], dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or k[1, 0] != 0
        or k[0, 1] != 0
        or distortion.shape != (5,)
        or not np.isfinite(distortion).all()
    ):
        raise ValueError("invalid camera calibration")
    return pose, k, distortion


def intersect(vertices, triangles, camera, pixel):
    """First positive camera-ray hit on a supported triangle, with no hole filling."""
    import cv2

    pixel = np.asarray(pixel, float)
    if (
        pixel.shape != (2,)
        or not np.isfinite(pixel).all()
        or np.any(pixel < 0)
        or np.any(pixel >= camera["size"])
    ):
        raise ValueError("mark outside image")
    pose, k, distortion = camera_model(camera)
    xy = cv2.undistortPoints(pixel.reshape(1, 1, 2), k, distortion)
    direction = pose[:3, :3] @ np.r_[xy.ravel(), 1.0]
    eye = pose[:3, 3]
    a, b, c = np.asarray(vertices, dtype=float)[np.asarray(triangles)].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    cross = np.cross(direction, ac)
    det = np.einsum("ij,ij->i", ab, cross)
    ok = np.abs(det) > 1e-12
    inverse = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
    offset = eye - a
    u = np.einsum("ij,ij->i", offset, cross) * inverse
    q = np.cross(offset, ab)
    v = (q @ direction) * inverse
    depth = np.einsum("ij,ij->i", ac, q) * inverse
    valid = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (depth > 0)
    if not valid.any():
        return None
    return (eye + np.min(depth[valid]) * direction).tolist()


def metrics(errors):
    if not len(errors):
        return {"n": 0}
    values = np.asarray(errors, float)
    return dict(
        n=len(values),
        median_m=float(np.median(values)),
        abs_median_m=float(np.median(abs(values))),
        abs_p95_m=float(np.percentile(abs(values), 95)),
    )


def assess(observations, spawn, shift_m=1.0):
    """Fit parallel lines in the initial road frame, never using validation points.

    Distance is signed relative to the *fitted normal*. Shift only the fitted
    geometry. A translation of both inputs is unobservable from these checks.
    """
    if not np.isfinite(shift_m) or shift_m <= 0:
        raise ValueError("require a positive shift")
    origin = np.array([spawn["x_m"], spawn["y_m"]], float)
    yaw = spawn["yaw_rad"]
    c, s = math.cos(yaw), math.sin(yaw)
    forward = np.array([c, s])
    left = np.array([-s, c])
    if not np.isfinite([*origin, yaw]).all():
        raise ValueError("invalid local frame")
    rows = []
    fits, checks = defaultdict(list), defaultdict(list)
    groups = {}
    for observation in observations:
        item = dict(observation)
        group = item["group"]
        if group not in ("fit", "check") or not isinstance(item["edge"], str) or not item["edge"].strip():
            raise ValueError("unknown group or missing boundary ID")
        if groups.setdefault(item["frame"], group) != group:
            raise ValueError("a frame cannot be reused across groups")
        rows.append(item)
        if item["xyz_m"] is None:
            item["status"] = "no_surface"
            continue
        xyz = np.asarray(item["xyz_m"], float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("expected finite metric XYZ")
        delta = xyz[:2] - origin
        item.update(u_m=float(delta @ forward), v_m=float(delta @ left))
        (fits if group == "fit" else checks)[item["edge"]].append(item)
    edges = sorted({row["edge"] for row in rows})
    supported = [e for e in edges if len({item["u_m"] for item in fits[e]}) > 1]
    summary = dict(
        origin_m=origin.tolist(),
        yaw_rad=yaw,
        shift_m=shift_m,
        samples=rows,
        unsupported_points=sum(row["xyz_m"] is None for row in rows),
        boundaries={},
        heading_rad=None,
    )
    slope = None
    if supported:
        matrix, values = [], []
        for e in supported:
            for item in fits[e]:
                matrix.append([item["u_m"], *(e == edge for edge in supported)])
                values.append(item["v_m"])
        solution, _, rank, _ = np.linalg.lstsq(matrix, values, rcond=None)
        if rank == len(supported) + 1:
            slope = float(solution[0])
            summary["heading_rad"] = yaw + math.atan(slope)
    pooled = []
    for e in edges:
        info = summary["boundaries"][e] = dict(fit_points=len(fits[e]), check_points=len(checks[e]))
        if e not in supported or slope is None:
            info["status"] = "insufficient_fit"
            for item in fits[e] + checks[e]:
                item["status"] = "insufficient_fit"
            continue
        intercept = float(solution[1 + supported.index(e)])
        extent = [min(r["u_m"] for r in fits[e]), max(r["u_m"] for r in fits[e])]
        info.update(u_range_m=extent, intercept_m=intercept, slope=slope)
        comparable = []
        for item in fits[e] + checks[e]:
            delta = (item["v_m"] - slope * item["u_m"] - intercept) / math.hypot(1, slope)
            item["error_m"] = delta
            if item["group"] == "fit":
                item["status"] = "fit"
            elif extent[0] <= item["u_m"] <= extent[1]:
                comparable.append(delta)
                item.update(
                    status="check",
                    left_error_m=delta - shift_m,
                    right_error_m=delta + shift_m,
                )
            else:
                item["status"] = "outside_fit_span"
        info["status"] = "checked" if comparable else "no_common_span"
        info["held_out"] = metrics(comparable)
        pooled.extend(comparable)
    summary.update(
        reference=metrics(pooled),
        left=metrics(np.array(pooled) - shift_m),
        right=metrics(np.array(pooled) + shift_m),
        fitted_points=sum(r["status"] == "fit" for r in rows),
        outside_fit_span=sum(r["status"] == "outside_fit_span" for r in rows),
        insufficient_fit=sum(r["status"] == "insufficient_fit" for r in rows),
        source_frames={
            group: sorted(frame for frame, g in groups.items() if group == g) for group in ("fit", "check")
        },
        relative_control="insufficient_evidence",
    )
    if pooled:
        shifted = min(summary[k]["abs_p95_m"] for k in ("left", "right"))
        summary["relative_control"] = (
            "both_increased" if shifted > summary["reference"]["abs_p95_m"] else "not_separated"
        )
    return summary
