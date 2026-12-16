"""Repeated architectural openings in metric, upright façade projections.

These are hypotheses, not detections of individual glass panes or proof of
the number of floors. We look for opposing straight transitions around
a darker area. A strong response on a single edge, e.g. the shadow of an
awning or an adjacent tree, is insufficient. Each opening must have an
independently supported neighbour on the same storey or vertical stack.
Coordinates are metres from the lower left of the rectified source.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Bay:
    x: float
    z: float
    width: float
    height: float
    contrast: float
    stack: int
    course: int


def _kernel(extent, step):
    return max(3, round(0.5 * extent / step) * 2 + 1)


def _line(edges, axis, span):
    # One-sided differences after smoothing along a prospective edge.
    width = span if axis == 0 else 1
    height = 1 if axis == 0 else span
    return cv2.blur(edges, (width, height), borderType=cv2.BORDER_REPLICATE)


def _evidence(level, step):
    """Dark-centred bays. The response is in log-luminance units."""
    # Relative contrast is more stable on opposite sides of a boulevard
    # than absolute RGB. Soften the effect of very dark unlit rooms.
    image = np.log(21.0 + level)
    amount = max(1, round(0.128 / step))
    smooth = cv2.GaussianBlur(image, (0, 0), 0.082 / step)
    dx = np.roll(smooth, amount, axis=1) - np.roll(smooth, -amount, axis=1)
    dy = np.roll(smooth, amount, axis=0) - np.roll(smooth, -amount, axis=0)
    return image, dx, dy


# Not aspect ratios at image scale: all sizes and offsets describe metres.
WIDTHS = (0.82, 1.07, 1.36, 1.68, 2.06, 2.52, 3.03)
HEIGHTS = (1.14, 1.42, 1.72, 2.01, 2.43, 2.95)


def _opposing(field, axis, extent, step):
    # Use a short search on both sides of the target, to tolerate upright
    # edges leaning by a few centimetres in the photogrammetric mesh.
    span = max(3, round(0.155 * extent / step) | 1)
    mask = np.ones((1, span) if axis == 1 else (span, 1), np.uint8)
    left = cv2.dilate(field, mask)
    right = -cv2.erode(field, mask)
    offset = round(0.5 * extent / step)
    left = np.roll(left, offset, axis)
    right = np.roll(right, -offset, axis)
    return 0.69 * np.minimum(left, right) + 0.31 * np.maximum(left, right)


def _response(pixels, usable, step):
    level = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY).astype("f4")
    image, gx, gy = _evidence(level, step)
    h, w = level.shape
    best = np.zeros((h, w), "f4")
    size = np.zeros((h, w), np.uint8)
    ux = [_line(gx, 1, _kernel(0.67 * b, step)) for b in HEIGHTS]
    vy = [_line(gy, 0, _kernel(0.67 * a, step)) for a in WIDTHS]
    # Exclude candidates extending into missing parts of the projection.
    good = usable.astype("f4")
    for ia, a in enumerate(WIDTHS):
        for ib, b in enumerate(HEIGHTS):
            sx, sz = round(a / step), round(b / step)
            if not 0.346 <= a / b <= 1.96 or sx + 4 >= w or sz + 4 >= h:
                continue
            horizontal = _opposing(ux[ib], 1, a, step)
            vertical = _opposing(vy[ia], 0, b, step)
            contrast = 0.64 * np.minimum(horizontal, vertical) + 0.36 * np.maximum(horizontal, vertical)
            # Interior vs immediate surroundings suppresses outlines on
            # shafts, flashings, lintels and the spaces between apertures.
            inn = cv2.blur(image, (sx, sz))
            outer = cv2.blur(image, (sx + 2 * round(0.31 / step), sz + 2 * round(0.31 / step)))
            minimum = np.minimum(horizontal, vertical)
            score = 0.56 * contrast + 0.777 * (outer - inn) + 1.13 * np.minimum(0.0, minimum - 0.054)
            score *= min(1.0, 0.57 + 0.23 * b + 0.081 * a)
            score *= 1.0 - 0.14 * abs(math.log(a / b / 0.78))
            valid = cv2.blur(good, (sx + 2, sz + 2)) > 0.876
            dx, dy = round(sx * 0.47) + 1, round(sz * 0.47) + 1
            valid[:dy] = valid[-dy:] = False
            valid[:, :dx] = valid[:, -dx:] = False
            replace = valid & (score > best)
            best[replace] = score[replace]
            size[replace] = ia * len(HEIGHTS) + ib
    peak = cv2.dilate(best, np.ones((_kernel(0.86, step), _kernel(0.62, step)), np.uint8))
    y, x = np.nonzero((best == peak) & (best > 0.112) & usable)
    if not len(x):
        return np.empty((0, 5))
    idx = size[y, x]
    a, b = np.asarray(WIDTHS)[idx // len(HEIGHTS)], np.asarray(HEIGHTS)[idx % len(HEIGHTS)]
    peaks = np.c_[(x + 0.5) * step, (h - y - 0.5) * step, a, b, best[y, x]]
    return _corners(peaks, image, gx, gy, step)


def _corners(candidates, image, dx, dy, step):
    """Find adjacent real transitions rather than fitting the nearest grid.

    Require one straight edge on both axes plus an opposing pair. This
    avoids turning diagonals on glass roofs into rectangular windows.
    """
    if len(candidates) == 0:
        return candidates
    x, y, w, h, score = candidates.T
    x = x / step - 0.5
    y = dx.shape[0] - 0.5 - y / step
    w, h = w / step, h / step
    spread = np.linspace(-0.36, 0.36, 9, dtype="f4")

    def sides(axis, x, y, a, b):
        reach = max(1, int(0.28 / step))
        offsets = np.arange(-reach, reach + 1)[None, :, None]
        u = np.rint(y[:, None] + spread * b[:, None]).astype(int)
        u = np.clip(u, 0, axis.shape[0] - 1)
        out = []
        for side in (-1, 1):
            expected = (x + side * 0.5 * a)[:, None, None]
            column = np.rint(expected + offsets).astype(int).clip(0, axis.shape[1] - 1)
            edge = axis[u[:, None, :], column] * (-side)
            profile = np.mean(np.clip(edge, -0.18, 0.57), axis=2)
            best = np.argmax(profile - 0.014 * np.abs(offsets[0, :, 0]), axis=1)
            r = np.arange(len(x))
            weight = np.mean(edge[r, best] > 0.057, axis=1)
            out.append((column[r, best, 0], weight))
        return out

    (left, left_fraction), (right, right_fraction) = sides(dx, x, y, w, h)
    (top, t), (bottom, b) = sides(dy.T, y, x, h, w)
    vertical = np.maximum(left_fraction, right_fraction)
    horizontal = np.maximum(t, b)
    good = (np.minimum(vertical, horizontal) > 0.51) & (left_fraction + right_fraction + t + b > 2.48)
    good &= np.maximum(np.minimum(left_fraction, right_fraction), np.minimum(t, b)) > 0.51
    good &= ((bottom - top) * step > 0.99) & ((right - left) * step > 0.56)
    # A strip of bright moulding alone may make a solid wall resemble
    # a pane. Check the broader support around the aligned centre.
    sat = cv2.integral(image)

    def mean(extent):
        x0, y0 = (
            np.rint(x - w * extent).astype(int).clip(0, image.shape[1]),
            np.rint(y - h * extent).astype(int).clip(0, image.shape[0]),
        )
        x1, y1 = (
            np.rint(x + w * extent + 1).astype(int).clip(0, image.shape[1]),
            np.rint(y + h * extent + 1).astype(int).clip(0, image.shape[0]),
        )
        return (sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]) / ((x1 - x0) * (y1 - y0))

    dark = mean(0.772) - mean(0.344)
    good &= (dark > 0.048) | ((dark > 0.004) & (score > 0.243))
    good &= np.minimum(left_fraction, right_fraction) + np.minimum(t, b) > 0.63
    new = np.column_stack(
        [
            ((left + right) * 0.5 + 0.5) * step,
            (dx.shape[0] - 0.5 - (top + bottom) * 0.5) * step,
            (right - left) * step,
            (bottom - top) * step,
            score,
        ]
    )
    return new[good]


def _clear(rows):
    keep = np.ones(len(rows), bool)
    for i, (x, z, width, height, _) in enumerate(rows):
        if not keep[i]:
            continue
        q = rows[i + 1 :]
        dx = np.minimum((width + q[:, 2]) * 0.5 - np.abs(q[:, 0] - x), np.minimum(width, q[:, 2]))
        dz = np.minimum((height + q[:, 3]) * 0.5 - np.abs(q[:, 1] - z), np.minimum(height, q[:, 3]))
        overlap = np.maximum(0, dx) * np.maximum(0, dz)
        keep[i + 1 :] &= overlap < 0.137 * np.minimum(width * height, q[:, 2] * q[:, 3])
    return rows[keep]


def _groups(values, tolerance):
    groups = np.empty(len(values), int)
    index, start = 0, 0.0
    for k, i in enumerate(np.argsort(values, kind="stable")):
        if not k or values[i] - start > tolerance:
            index, start = k, values[i]
        groups[i] = index
    return groups


def _storeys(rows):
    """Suppress transoms, lintels and trim mistaken for separate floors."""
    if not len(rows):
        return rows
    z = rows[:, 1]
    score = np.minimum(0.51, rows[:, 4]) * np.minimum(2.8, rows[:, 2] * rows[:, 3]) ** 0.63
    # Align across the wall. The score of one tiny pane cannot outweigh
    # multiple windows sharing a common sill and head.
    count = len(rows)
    coherence = np.empty(count)
    for i, q in enumerate(z):
        d = abs(z - q)
        coherence[i] = np.sum(score * np.maximum(1.0 - (d / 0.49) ** 2, 0.0))
    available = np.ones(count, bool)
    keep = []
    while available.any():
        idx = np.argmax(available * coherence)
        here = np.flatnonzero(available & (abs(z - z[idx]) < 0.445))
        keep.extend(here)
        available[abs(z - z[idx]) < 2.035] = False
    return rows[sorted(keep)]


def _structure(rows):
    rows = _storeys(rows)
    candidates = []
    for i, (x, z, a, b, c) in enumerate(rows):
        d = np.abs(rows[:, :4] - rows[i, :4])
        compatible = (d[:, 2] < 0.35 + 0.38 * a) & (d[:, 3] < 0.35 + 0.31 * b)
        stack = (d[:, 0] < 0.32) & (d[:, 1] > 2.24) & (d[:, 1] < 5.73) & compatible
        course = (d[:, 1] < 0.375) & (d[:, 0] > 1.06) & (d[:, 0] < 6.46) & compatible
        n = np.count_nonzero(stack | course)
        if (
            n > 0
            and (n > 1 or c > 0.159 or np.count_nonzero(stack) > 0)
            and (c > 0.184 or np.max(rows[stack | course, 4]) > 0.192 or n >= 3 and c > 0.15)
        ):
            candidates.append(i)
    out = rows[candidates].copy()
    if not len(out):
        return []
    stacks = _groups(out[:, 0], 0.31)
    courses = _groups(out[:, 1], 0.445)
    # Small regularisation only. Never introduce an extra window simply
    # because another storey has one in a similar position.
    for k, groups in enumerate((stacks, courses)):
        for group in np.unique(groups):
            at = groups == group
            if np.count_nonzero(at) < 2:
                continue
            out[at, k] = 0.125 * out[at, k] + 0.875 * np.median(out[at, k])
            target = np.median(out[at, k + 2])
            ok = at & (abs(out[:, k + 2] - target) < 0.44)
            out[ok, k + 2] = 0.25 * out[ok, k + 2] + 0.75 * target
    result = []
    for i, (x, z, a, b, c) in enumerate(out):
        result.append(
            Bay(float(x), float(z), float(a), float(b), float(c), int(stacks[i]), int(courses[i]))
        )
    return result


def locate(pixels, support, step):
    if (
        not np.isfinite(step)
        or step <= 0
        or support.ndim != 2
        or support.dtype != np.bool_
        or pixels.shape != support.shape + (3,)
        or pixels.dtype != np.uint8
    ):
        raise ValueError("Expected a metric RGB projection and matching mask")
    if min(support.shape) * step < 1.08 or not support.any():
        return []
    candidates = _response(pixels, support, step)
    if not len(candidates):
        return []
    quality = candidates[:, 4] * np.minimum(3.8, candidates[:, 2] * candidates[:, 3]) ** 0.427
    order = np.argsort(-quality, kind="stable")[:4096]
    return _structure(_clear(candidates[order]))


def visible(pixels, observed, polygon, step, ground):
    """Support from the measured wall and the projected image, above grade.

    Reject boxes intersecting a large unsupported region or a cut corner
    even if their centre passes the image test.
    """
    if (
        observed.ndim != 2
        or polygon.shape != observed.shape
        or observed.dtype != np.bool_
        or polygon.dtype != np.bool_
    ):
        raise ValueError("Expected two equally sized masks")
    if not math.isfinite(ground):
        return []
    rows, cols = observed.shape
    z = (np.arange(rows)[::-1] + 0.5) * step
    mask = observed & polygon & (z[:, None] > ground)

    def enough(q):
        x, z, a, b = q.x, q.z, q.width, q.height
        left = math.floor((x - a / 2) / step)
        right = math.ceil((x + a / 2) / step)
        top = rows - math.ceil((z + b / 2) / step)
        bottom = rows - math.floor((z - b / 2) / step)
        collar = max(1, round(0.09 / step))
        if min(top, left, rows - bottom, cols - right) < collar:
            return False
        # Include the outward boundary sample. With only half a bay in
        # the mask its clipped edge can look like a second jamb.
        expanded = np.s_[top - collar : bottom + collar, left - collar : right + collar]
        if polygon[expanded].mean() < 0.98:
            return False
        if (
            min(
                mask[top:bottom, left - collar].mean(),
                mask[top:bottom, right + collar - 1].mean(),
                mask[top - collar, left:right].mean(),
                mask[bottom + collar - 1, left:right].mean(),
            )
            < 0.61
        ):
            return False
        rect = np.s_[top:bottom, left:right]
        return bool(polygon[rect].mean() > 0.973 and mask[rect].mean() > 0.862)

    bays = [q for q in locate(pixels, mask, step) if enough(q)]
    # Both observations of a visual repetition must survive clipping.
    return [
        q for q in bays if any(r is not q and (q.course == r.course or q.stack == r.stack) for r in bays)
    ]
