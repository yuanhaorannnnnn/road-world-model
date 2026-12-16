"""Reconcile the shipped Z-up vehicle GLB, recorded hubs and displayed street.

This is a check of a stock visual rig. A rigid tyre radius is not a contact
model, and a vertical probe does not observe the contact force or camber.
"""

from __future__ import annotations

from hashlib import sha256
import json
import struct

import numpy as np
from scipy.spatial import cKDTree

from roadworld.district.geometry import primitives
from roadworld.scene import RoadSurface

from .diagnostics import _height_query, residual

ORDER = ("front_left", "front_right", "rear_left", "rear_right")


def _inspect(raw):
    from roadworld.composite import driving_vehicles, _surfaces
    from roadworld.composite_mesh import wheel_geometry
    from roadworld.scenarios import FRONT_HALF_EXTENTS

    magic, v, size, m, tag = struct.unpack_from("<4sIII4s", raw)
    if (magic, v, size, tag) != (b"glTF", 2, len(raw), b"JSON") or m % 4 or m > min(1048576, len(raw) - 28):
        raise ValueError("Invalid vehicle GLB")
    doc = json.loads(raw[20 : 20 + m])
    n, chunk = struct.unpack_from("<I4s", raw, 20 + m)
    data = memoryview(raw)[28 + m :]
    if (
        n != len(data)
        or chunk != b"BIN\0"
        or doc["buffers"] != [dict(byteLength=n)]
        or any(k in doc for k in ("images", "textures", "animations", "skins", "extensionsRequired"))
        or doc["asset"]["version"] != "2.0"
        or len(doc["scenes"]) != 1
        or doc["scene"] != 0
        or len(doc["nodes"]) not in (12, 14)
    ):
        raise ValueError("Expected a static, self-contained vehicle kit")

    def array(idx, kind):
        a = doc["accessors"][idx]
        view = doc["bufferViews"][a["bufferView"]]
        c = a["componentType"]
        types = {5126: "<f4"} if kind == "VEC3" else {5123: "<u2", 5125: "<u4"}
        if (
            a["type"] != kind
            or c not in types
            or "byteStride" in view
            or "sparse" in a
            or view["buffer"] != 0
            or not 0 < a["count"] <= n
        ):
            raise ValueError("Unsupported vehicle array layout")
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        width = 3 if kind == "VEC3" else 1
        result = np.frombuffer(data, types[c], a["count"] * width, offset).reshape(-1, width)
        if offset < 0 or not np.isfinite(result).all():
            raise ValueError("Invalid vehicle vertices")
        return result

    # Independently recover the transformed bounds and triangle positions.
    meshes = []
    vertices = faces = 0
    for mesh in doc["meshes"]:
        parts = []
        for part in mesh["primitives"]:
            points = array(part["attributes"]["POSITION"], "VEC3")
            indices = array(part["indices"], "SCALAR").reshape(-1, 3)
            if part.get("mode", 4) != 4 or indices.max() >= len(points):
                raise ValueError("Invalid vehicle topology")
            vertices += len(points)
            faces += len(indices)
            parts.append(points[indices])
        meshes.append(np.concatenate(parts))
    if any(set(node) & {"matrix", "scale", "rotation"} for node in doc["nodes"]):
        raise ValueError("Unexpected rig transform")
    roots = {doc["nodes"][i]["name"]: doc["nodes"][i] for i in doc["scenes"][0]["nodes"]}
    stock = driving_vehicles(np.eye(4), np.eye(4), FRONT_HALF_EXTENTS, include_ego=True)
    detail = {}
    if len(doc["nodes"]) == 14:
        for name in ("rolling", "upright"):
            node = roots[name]
            if "translation" in node or node["extras"]["frame"] != "wheel-radius-xz-half-width-y":
                raise ValueError("High-detail wheel has its own offset or basis")
            surface = meshes[node["mesh"]]
            points = surface.reshape(-1, 3)
            radial = np.linalg.norm(points[:, [0, 2]].astype(float), axis=1)
            if np.max(np.abs(points[:, 1])) > 1.015 or radial.max() > 1.000002:
                raise ValueError("Detail extends beyond rolling envelope")
            if name == "rolling":
                tread = points[radial > 0.99999]
                if len(tread) < 32 or np.any(np.abs(tread[:, 1]) > 0.571):
                    raise ValueError("Missing centred tread")
                angles = np.arctan2(tread[:, 2], tread[:, 0])
                bins = np.unique(np.rint(angles * 112 / (2 * np.pi)).astype(int) % 112)
                if len(bins) != 112:
                    raise ValueError("Incomplete tread around wheel")
            detail[name] = dict(faces=len(surface), radius=float(radial.max()), frame=node["extras"]["frame"])
    report = {}
    bounds = []
    for role, instance in zip(("actor", "ego"), stock, strict=True):
        root = roots[role]
        shell, *wheels = [doc["nodes"][i] for i in root["children"]]
        if len(wheels) != 4 or "translation" in root or "translation" in shell:
            raise ValueError("Unexpected chassis coordinate frame")
        r = root["extras"]["radius_m"]
        half = instance.wheel_half_width or min(0.14, instance.half_extents[1] * 0.18)
        count = len(wheel_geometry(r, half)[0])
        reference = _surfaces(instance)[0]

        def gap(surface, expected):
            edges = expected[:, 1:] - expected[:, :1]
            ok = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) > 1.0e-10
            if len(surface) != ok.sum():
                raise ValueError("Unexpected vehicle face count")
            bounds.append(surface.reshape(-1, 3))
            # Compare unordered triangle centroids as well as the vertex clouds,
            # allowing for indexing and material reordering during export.
            delta = 0.0
            for a, b in (
                (surface.reshape(-1, 3), expected[ok].reshape(-1, 3)),
                (surface.mean(1), expected[ok].mean(1)),
            ):
                delta = max(delta, float(cKDTree(a).query(b)[0].max()), float(cKDTree(b).query(a)[0].max()))
            return delta

        body = gap(meshes[shell["mesh"]], reference[: -4 * count])
        offsets = []
        for i, (tire, target) in enumerate(zip(wheels, np.split(reference[-4 * count :], 4))):
            t = np.array(tire["translation"], float)
            p = meshes[tire["mesh"]]
            a, b = p.min((0, 1)), p.max((0, 1))
            if (
                tire["extras"]["axle"] != i // 2
                or (t[1] > 0) != (i % 2 == 0)
                or not np.allclose((b - a)[[0, 2]], 2 * r, rtol=0.0, atol=1.0e-6)
            ):
                raise ValueError("Wrong wheel order or tyre radius")
            offsets.append(
                dict(
                    origin_m=t.tolist(),
                    pivot_error_m=float(np.linalg.norm(a + b) * 0.5),
                    shape_error_m=gap(p + t, target),
                )
            )
        error = max(body, *(max(q["pivot_error_m"], q["shape_error_m"]) for q in offsets))
        # This tolerance is solely for floating point GLB export. It is not
        # a road or visual accuracy criterion. A shifted hub must never pass.
        if error > 2.0e-6:
            raise ValueError(f"Vehicle geometry or rotation centre changed for {role} ({error:.6f} m)")
        report[role] = dict(radius_m=r, shell_error_m=body, wheels=offsets)
        if detail:
            report[role]["half_width_m"] = half
    xyz = np.concatenate(bounds)
    result = dict(
        vertices=vertices, faces=faces, bounds=[xyz.min(0).tolist(), xyz.max(0).tolist()], roles=report
    )
    if detail:
        result["detail"] = detail
    return result


def inspect(raw):
    try:
        return _inspect(raw)
    except (IndexError, KeyError, OverflowError, TypeError, struct.error) as exc:
        raise ValueError("Malformed vehicle rig") from exc


def measure(doc, read, coverage):
    kit = doc["rig"]
    track = doc["tracks"]["traverse"]
    info = inspect(read(kit))
    if any(kit[k] != v for k, v in info.items()):
        raise ValueError("Rig registration disagrees with the packaged vehicle")
    radius = info["roles"]["ego"]["radius_m"]
    keys = track["columns"]
    values = np.frombuffer(read(track), dtype="<f4").reshape(-1, len(keys))
    hubs = values[:, [keys.index(f"w{i}{c}") for i in range(4) for c in "xyz"]].astype(float).reshape(-1, 3)
    if not np.isfinite(hubs).all():
        raise ValueError("Incomplete wheel positions")
    xy = np.ascontiguousarray(hubs[:, :2])
    support, _ = RoadSurface(coverage).heights(xy)
    road = np.full(len(xy), -np.inf)
    for block in doc["layers"]["ground"]:
        lo, hi = np.asarray(block["bounds"])[:, :2]
        at = np.flatnonzero(((xy >= lo - 0.003) & (xy <= hi + 0.003)).all(axis=1))
        if not len(at):
            continue
        for p in primitives(read(block)):
            if p.label == "Asphalt":
                z = _height_query(xy[at], p.xyz.astype("f8"), p.indices.astype("i4"))
                road[at] = np.maximum(road[at], z)
    road[~np.isfinite(road)] = np.nan
    tire = hubs[:, 2] - radius

    def results(reference):
        delta = tire - reference
        stats = residual(delta)
        if stats["supported"]:
            i = int(np.nanargmax(abs(delta)))
            j = i // 4
            stats["worst"] = dict(
                control_index=j,
                wheel=ORDER[i % 4],
                seconds=float(values[j, 0]),
                station_m=float(values[j, keys.index("station")]),
                signed_m=float(delta[i]),
                hub_m=hubs[i].tolist(),
                surface_z_m=float(reference[i]),
            )
        stats["per_wheel"] = {wheel: residual(d) for wheel, d in zip(ORDER, delta.reshape(-1, 4).T)}
        return stats

    # Keep unknown heights as NaN in the little-endian numeric table only.
    table = np.stack([road, support], 1).astype("<f4").reshape(len(values), 8).tobytes()
    return dict(
        schema="roadworld.hub-section.v1",
        rows=len(values),
        order=list(ORDER),
        radius_m=radius,
        vehicle_sha256=kit["sha256"],
        track_sha256=track["sha256"],
        sections_sha256=sha256(table).hexdigest(),
        displayed_asphalt=results(road),
        physical_support=results(support),
        road_minus_support=residual(road - support),
    ), table
