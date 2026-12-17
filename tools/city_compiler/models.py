"""LoD2, footprint/roof reconstruction, rail alignments and modular prop placement."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np

from roadworld.district.geometry import primitives
from .geometry import Mesh, unit


def _triangulate(rings):
    """Triangulate a planar polygon in its dominant plane, including vertical walls."""
    rings = [r[:-1] if np.array_equal(r[0], r[-1]) else r for r in rings]
    outer = rings[0]
    if len(outer) < 3:
        raise ValueError("short building ring")
    a = outer - outer[0]
    normal = np.cross(a, np.roll(a, -1, axis=0)).sum(0)
    axis = int(np.argmax(abs(normal)))
    xy = np.delete(outer, axis, 1)
    if len(rings) > 1:
        try:
            import mapbox_earcut
        except ImportError as exc:
            raise ValueError("install mapbox-earcut for buildings with interior rings") from exc
        v = np.vstack(rings)
        f = mapbox_earcut.triangulate_float64(
            np.delete(v, axis, 1), np.cumsum(list(map(len, rings)), dtype=np.uint32)
        )
        return v, f.reshape(-1, 3)
    remaining = list(range(len(xy)))
    faces = []

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    if cross(xy - xy[0], np.roll(xy - xy[0], -1, axis=0)).sum() < 0:
        remaining.reverse()
    while len(remaining) > 3:
        for i, b in enumerate(remaining):
            a, c = remaining[i - 1], remaining[(i + 1) % len(remaining)]
            p, q, r = xy[[a, b, c]]
            area = cross(q - p, r - p)
            if abs(area) < 1e-10:
                remaining.pop(i)
                break
            if area < 0:
                continue
            other = xy[[j for j in remaining if j not in (a, b, c)]]
            if (
                (cross(q - p, other - p) >= 0) & (cross(r - q, other - q) >= 0) & (cross(p - r, other - r) >= 0)
            ).any():
                continue
            faces.append((a, b, c))
            remaining.pop(i)
            break
        else:
            raise ValueError("non-simple building ring, repair upstream")
    faces.append(tuple(remaining))
    return outer, np.array(faces)


def _buildings(ctx, survey):
    for path in ctx.paths(ctx.inputs.get("citygml", [])):
        for _, obj in ET.iterparse(path):
            if obj.tag.endswith("}Polygon") or obj.tag == "Polygon":
                rings = []
                for ring in obj.findall(".//{*}LinearRing"):
                    coords = ring.findall("{*}posList") or ring.findall("{*}pos")
                    if not coords:
                        raise ValueError("expected CityGML posList or pos")
                    v = np.fromstring(" ".join(c.text for c in coords), sep=" ").reshape(-1, 3)
                    rings.append(ctx.local(v, ctx.inputs.get("citygml_frame", "auto")))
                xyz, faces = _triangulate(rings)
                yield xyz, faces
                obj.clear()
            elif obj.tag.endswith("}cityObjectMember"):
                obj.clear()
    heights = ctx.inputs.get("heights", {})
    if isinstance(heights, str) and heights.endswith(".json"):
        heights = ctx.json(heights)
    for kind, coords, props in ctx.features(ctx.inputs.get("footprints_geojson", [])):
        if kind != "Polygon":
            raise ValueError("footprints must be polygons")
        rings = [ctx.local(r)[:, :2] for r in coords]
        xy = np.vstack(rings)
        ground = np.median(survey.terrain(xy)[0])
        h = props.get("height_m", props.get("height"))
        if isinstance(heights, dict):
            h = heights.get(str(props.get("id")), h)
        elif isinstance(heights, str):
            h = props.get(heights, h)
        else:
            h = heights
        roof = None
        if survey.roof:
            tree, z = survey.roof
            centre = xy.mean(0)
            idx = tree.query_ball_point(centre, np.linalg.norm(xy - centre, axis=1).max())
            # Exclude neighbouring buildings and courtyards before fitting the roof.
            pts = tree.data[idx]
            inside = np.zeros(len(idx), bool)
            for ring in rings:
                for a, b in zip(ring, np.roll(ring, 1, axis=0)):
                    if a[1] != b[1]:
                        inside ^= ((a[1] > pts[:, 1]) != (b[1] > pts[:, 1])) & (
                            pts[:, 0] < a[0] + (b[0] - a[0]) * (pts[:, 1] - a[1]) / (b[1] - a[1])
                        )
            good = inside & (z[idx] > ground + 2)
            if good.any():
                roof = float(np.percentile(z[idx][good], 80))
        if roof is None:
            if h is None or float(h) <= 0:
                raise ValueError("footprint needs class 6 roof returns or height_m")
            roof = ground + float(h)
        top = [np.c_[r, np.full(len(r), roof)] for r in rings]
        yield _triangulate(top)
        for ring in top:
            r = ring[:-1] if np.array_equal(ring[0], ring[-1]) else ring
            base = r.copy()
            base[:, 2] = ground
            n = len(r)
            a = np.arange(n)
            b = (a + 1) % n
            yield np.vstack((base, r)), np.column_stack((a, b, b + n, a, b + n, a + n)).reshape(-1, 3)


def buildings(ctx, survey):
    vertices, triangles, offset = [], [], 0
    for xyz, f in _buildings(ctx, survey):
        vertices.append(xyz)
        triangles.append(f + offset)
        offset += len(xyz)
        if offset >= 250000:
            yield Mesh(np.vstack(vertices), np.vstack(triangles), "Facade", (0.53, 0.51, 0.47))
            vertices, triangles, offset = [], [], 0
    if vertices:
        yield Mesh(np.vstack(vertices), np.vstack(triangles), "Facade", (0.53, 0.51, 0.47))


def _base(ctx, survey, xy):
    z, _ = ctx.surface.heights(xy)
    missing = ~np.isfinite(z)
    if missing.any():
        z[missing] = survey.terrain(xy[missing])[0]
    return z


def rails(ctx, survey):
    for kind, coords, props in ctx.features(ctx.inputs.get("tramways_geojson", [])):
        if kind != "LineString":
            raise ValueError("tramways require ordered coordinates")
        path = ctx.local(coords)
        xy = path[:, :2]
        s = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
        t = np.linspace(0, s[-1], int(np.ceil(s[-1])) + 1)
        xy = np.column_stack([np.interp(t, s, c) for c in xy.T])
        normal = unit(np.gradient(xy, axis=0))[:, ::-1] * [-1, 1]
        z = np.interp(t, s, path[:, 2]) if path.shape[1] == 3 else _base(ctx, survey, xy)
        n = len(t)
        for sign in (-1, 1):
            centre = xy + sign * float(props.get("gauge_m", 1.435)) * 0.5 * normal
            a = np.arange(n - 1)
            f = np.column_stack((a, a + 1, a + n, a + n, a + 1, a + n + 1)).reshape(-1, 3)
            yield Mesh(
                np.vstack([np.c_[centre + w * normal, z + 0.018] for w in (-0.035, 0.035)]),
                f,
                "Tram steel",
                (0.4, 0.42, 0.44),
                metallic=0.87,
                roughness=0.3,
            )


def instances(ctx, survey, writer):
    families, items = {}, []
    for name, spec in ctx.plan.get("asset_catalog", {}).items():
        levels = []
        for i, src in enumerate(spec["lods"]):
            path = ctx.file(src)
            if path.suffix == ".glb":
                raw = path.read_bytes()
                parts = primitives(raw)
                levels.append(writer.asset(f"props/{name}_{i}.glb", raw, parts))
            else:
                with np.load(path, allow_pickle=False) as pack:
                    faces = pack["triangles"]
                    ids = pack.get("material_ids", np.zeros(len(faces), int))
                    parts = []
                    for k in np.unique(ids):
                        factors = (
                            pack["pbr"][k] if "pbr" in pack else spec.get("pbr", [0.35, 0.35, 0.35, 0.7, 0])
                        )
                        mesh = Mesh(
                            pack["vertices"],
                            faces,
                            name,
                            tuple(map(float, factors[:3])),
                            roughness=float(factors[3]),
                            metallic=float(factors[4]),
                            normals=pack.get("normals"),
                        )
                        parts.append(mesh.subset(ids == k))
                    levels.append(writer.model(f"props/{name}_{i}.glb", parts))
        families[name] = levels
    for rule in ctx.plan.get("placements", []):
        name = rule["asset"]
        spec = ctx.plan["asset_catalog"][name]
        if "points_geojson" in rule:
            rows = list(ctx.features(rule["points_geojson"]))
            if not rows or any(k != "Point" for k, _, _ in rows):
                raise ValueError("expected nonempty Point layer")
            pos = ctx.local([row[1] for row in rows])
            if pos.shape[1] == 2:
                pos = np.c_[pos, _base(ctx, survey, pos)]
            angles = [p.get("angle_deg", 0.0) for _, _, p in rows]
        else:
            s = np.arange(
                rule.get("start_m", 0.0), min(ctx.length, rule.get("end_m", ctx.length)), rule["spacing_m"]
            )
            pos = ctx.at(s)
            yaw = np.interp(s, ctx.s, ctx.yaw)
            pos[:, :2] += np.column_stack((-np.sin(yaw), np.cos(yaw))) * rule.get("left_m", 0.0)
            pos[:, 2] = _base(ctx, survey, pos[:, :2])
            angles = np.degrees(yaw)
        for point, angle in zip(pos, angles):
            items.append(
                dict(
                    id=f"{name}-{len(items)}",
                    family=name,
                    base_m=point.tolist(),
                    scale_m=rule.get("scale_m", spec.get("scale_m", [1.0, 1.0, 1.0])),
                    angle_rad=float(np.radians(angle + rule.get("angle_deg", 0.0))),
                )
            )
    return families, items
