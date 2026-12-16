"""Exterior finish for source surfaces and recessed, inferred panes.

The radiometric treatment only affects the *display* atlas. Do not feed
its RGB, occlusion mask or authored colours to the aperture estimator.
"""

from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from shapely.affinity import affine_transform

from .construction import tessellate


def swatches(drawings):
    """The dominant finish on this solid can continue around a blind return."""
    out = {}
    if drawings:
        for gid, indices in drawings.inventory.items():
            choices = [drawings.planes[gid, i] for i in sorted(indices)]
            primary = max(choices, key=lambda a: len(a.openings))
            out[gid] = primary
    return out


@dataclass(frozen=True)
class _Continuation:
    """A finish has no survey identity. Do not register it as a study."""

    finish: str
    paint: str
    trim: str
    datum: float
    openings: tuple


def continue_finish(builder, study, result, photo, grade, section, bays):
    """Carry courses around the same solid, never copy a neighbouring bay.

    The existing estimator determines all the panes and the cut mask. Only
    the facing and joints change here. Recesses made in the +z chart must
    exactly agree with the corresponding holes in the -y chart.
    """
    from .joinery import Frame
    from .opening_plan import Opening
    from .reveals import _field

    centre, original, _, domain, xyz = result
    _, _, observed, corner, axes, step = photo
    if study is None or axes[1, 2] < 0.999999 or abs(axes[0, 2]) > 1e-5:
        return False
    if np.max(np.abs((xyz - corner) @ np.cross(*axes))) > 0.002:
        return False
    height = len(observed) * step
    basis = axes @ original.T
    offset = (centre - corner) @ axes.T
    poly = affine_transform(domain, [*basis[0], *-basis[1], offset[0], height - offset[1]])
    if not poly.is_valid or abs(poly.area - domain.area) > 1e-5:
        return False
    panes = tuple(Opening(q.x, height - q.z, q.width, q.height, "pair") for q in bays)
    mask = section.recessed if section is not None else np.zeros(len(bays), dtype=bool)
    holes = [shapely.box(*q.bounds) for q, active in zip(panes, mask, strict=True) if active]
    wall = poly.difference(shapely.union_all(holes)) if holes else poly
    budget = section.solid_area if section is not None else domain.area
    if wall.is_empty or not wall.is_valid or abs(wall.area - budget) > 1.0e-5:
        raise ValueError("Cladding does not match the opening mask")
    # An upper storey or an unsupported grade must never acquire a new
    # plinth. An inverted Shapely box would otherwise cover the eaves.
    datum = height - grade if grade is not None else height + 3
    style = _Continuation(study.finish, study.paint, study.trim, datum, panes)
    _field(Frame(builder, corner + height * axes[1], axes[0]), style, poly, wall)
    return True


def surface_quality(depth, mask, step):
    """Reduce confidence in other surfaces projected onto the same wall.

    A large gradient indicates a grazing facet, parapet, balcony return
    or foliage. A uniform shift can also be a registration discrepancy.
    Neither is a basis for moving a wall or deleting a recorded pixel.
    """
    good = np.isfinite(depth) & mask
    if not good.any():
        return np.zeros_like(depth, dtype=np.float32)
    z = np.where(good, depth, 0.0).astype(np.float32)
    du = np.zeros_like(z)
    dv = np.zeros_like(z)
    for axis, delta in ((0, dv), (1, du)):
        # A central difference would suppress narrow, folded triangles.
        v = good.swapaxes(0, axis)
        e = delta.swapaxes(0, axis)
        angle = np.abs(np.diff(z, axis=axis)).swapaxes(0, axis) / step
        angle[~(v[1:] & v[:-1])] = 0.0
        np.maximum(e[1:], angle, out=e[1:])
        np.maximum(e[:-1], angle, out=e[:-1])
    slope = 1.0 / (1.0 + du**2 + dv**2)
    plane = 1.0 / (1.0 + (z / 0.72) ** 4)
    valid = np.where(good, plane * slope, 0.0)
    # Feather the contour in metric units, but never expand a measured mask.
    weight = cv2.GaussianBlur(valid, (0, 0), max(0.12 / step, 0.55))
    return np.where(good, np.sqrt(weight * valid), 0.0)


def finish(pixels, observed, depth, step, paint=None, bays=()):
    """Infer an approximate diffuse base and suppress projected clutter."""
    if depth.shape != observed.shape or pixels.shape != (*observed.shape, 3) or step <= 0:
        raise ValueError("Expected matching metric RGB and depth")
    w = surface_quality(depth, observed, step)
    source = pixels.astype(np.float32)
    # Isolated green vegetation should not become a permanent stain.
    r, g, b = cv2.split(source)
    green = np.minimum(g - r, g - b)
    w *= np.clip((34.0 - green) / 21.0, 0.035, 1.0)
    # Keep actual dark glazings in the wall. Their recess and profile
    # already supply local shadow. Suppress ghosts around their edges.
    for q in bays:
        x0, x1 = round((q.x - q.width / 2 - 0.13) / step), round((q.x + q.width / 2 + 0.13) / step)
        y0, y1 = round((q.z - q.height / 2 - 0.13) / step), round((q.z + q.height / 2 + 0.13) / step)
        w[max(0, len(w) - y1) : len(w) - y0, max(0, x0) : x1] *= 0.15
    trusted = source[w > 0.48]
    if len(trusted) > 7000:
        trusted = trusted[:: len(trusted) // 7000 + 1]
    if paint is not None:
        base = np.asarray(list(bytes.fromhex(paint)), np.float32)
    elif len(trusted) > 8:
        base = np.percentile(trusted, 76, axis=0).astype(np.float32)
        light = float(np.mean(base))
        # Retain brick and timber colour. Bias neutral blue shadows less
        # heavily than sunlit plaster when estimating material albedo.
        if light < 144:
            shade = 0.48 * (144 - light)
            base += shade * np.array([1.15, 1.02, 0.87])
        if base[2] > base[0] + 14:
            base = base * 0.61 + np.mean(base) * np.array([0.43, 0.40, 0.37])
    else:
        base = np.asarray([184.0, 181.0, 171.0], np.float32)
    mean = np.mean(trusted, axis=1) if len(trusted) > 8 else None
    if mean is not None:
        top = np.percentile(mean, 76)
        # Retain the local contrast instead of placing the dark aerial
        # light field a second time under the moving scene light.
        bias = np.clip(base.mean() - top, -51.0, 88.0)
    else:
        bias = 0.0
    tint = source + bias
    limit = 1.18 if paint is None else 0.89
    change = tint - base
    amount = (w**0.8 * limit).clip(0.0, 1.0)[:, :, None]
    output = base + amount * np.clip(change, -144.0, 70.0)
    return np.rint(np.clip(output, 1, 252)).astype(np.uint8), int((w > 0.48).sum())


@dataclass(frozen=True)
class Sheet:
    vertices: np.ndarray
    uv: np.ndarray
    recessed: np.ndarray
    solid_area: float


def cut(result, photo, bays):
    """Cut disjoint rectangles only on planar and supported shells.

    Local height points up, unlike the picture. The original polygon
    can contain municipal holes. Rebuilt visible area must match the
    area budget after subtraction. Ineligible rectangles stay external.
    """
    centre, original, _, domain, xyz = result
    _, uv, observed, corner, axes, step = photo
    flags = np.zeros(len(bays), dtype=bool)
    intact = Sheet(xyz, uv, flags, float(domain.area))
    n = np.cross(*axes)
    if not bays or np.max(np.abs((xyz - corner) @ n)) > 0.002:
        return intact
    a = axes @ original.T
    offset = (centre - corner) @ axes.T
    poly = affine_transform(domain, [*a[0], *a[1], *offset])
    if not poly.is_valid or poly.area < 0.01:
        return intact
    limits = np.array(
        [
            [q.x - q.width * 0.5, q.z - q.height * 0.5, q.x + q.width * 0.5, q.z + q.height * 0.5]
            for q in bays
        ]
    )
    if not np.isfinite(limits).all():
        raise ValueError("Non-finite opening")
    faces = shapely.box(*limits.T)
    clearance = shapely.box(*(limits + [-0.031, -0.031, 0.031, 0.031]).T)
    inside = shapely.covers(poly, clearance)
    # Symmetric exclusion. An overlapping hypothesis must not be cut
    # through an externally placed glazed panel.
    i, j = shapely.STRtree(faces).query(clearance, predicate="intersects")
    inside[i[i != j]] = False
    if not inside.any():
        return intact
    wall = poly.difference(shapely.union_all(faces[inside]))
    expected = poly.area - shapely.area(faces[inside]).sum()
    if not wall.is_valid or not expected > 0 or abs(wall.area - expected) > 1.0e-6:
        raise ValueError("Wall area changed outside the pane boundaries")
    tri = tessellate(wall)
    u = tri[:, 1] - tri[:, 0]
    v = tri[:, 2] - tri[:, 0]
    total = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() * 0.5
    if abs(total - expected) > 1.0e-5:
        raise ValueError("Incomplete facade surface")
    chart = tri.reshape(-1, 2)
    tex = chart / (step * np.asarray(observed.shape[::-1]))
    tex[:, 1] = 1.0 - tex[:, 1]
    return Sheet(corner + chart @ axes, tex, inside, float(total))


def returns(builder, poses, axes, width, height, depth, tone):
    """Four jambs meet the surface, with normals pointing into the reveal."""
    active = depth[:, 0] > 0
    if not active.any():
        return
    u, v = axes
    p = poses[active]
    x = width[active] * u * 0.5
    z = height[active] * v * 0.5
    back = -np.cross(u, v) * depth[active]
    ring = [p - x - z, p + x - z, p + x + z, p - x + z]
    for i, first in enumerate(ring):
        last = ring[(i + 1) % 4]
        builder.panel("Wall", np.stack([first, last, last + back, first + back], axis=1), tone[active])
