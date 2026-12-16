"""Conservative temporal diagnostics for validated, fit-only rigid appearance.

The returned preview is for inspection only. A persistent defect can be
unidentifiable, and agreement cannot establish the original material.
"""

from dataclasses import replace
from hashlib import sha256

import cv2
import numpy as np

from .actor_repair import MAX_REQUEST, _project
from .actor_projection import bearing

WARNING = "仅供诊断。持续错误可能全部漏检，反光、文字、灯光及错位边缘仍可能误改。请复核供体，不导出模型。"

REASONS = {
    1: "missing_side",
    2: "source_disagreement",
    4: "low_residual",
    8: "no_witness",
    16: "risk_not_lower",
    32: "wide_angle",
    64: "round_trip",
    128: "nearby_detail",
    256: "possible_glint",
    512: "small_patch",
}


def _chronological(i, views, keys, sim):
    # Only one vote from each timestamp, capture group and identical masked RGB array.
    target = views[i]
    stamps = {target.stamp}
    times = {target.time_s}
    images = {keys[i]}
    before = []
    after = []
    for j in sorted(range(len(views)), key=lambda j: (abs(views[j].time_s - target.time_s), -sim[j], j)):
        v = views[j]
        side = before if v.time_s < target.time_s else after
        if len(side) >= 3 or sim[j] < 0.5 or v.stamp in stamps or v.time_s in times or keys[j] in images:
            continue
        stamps.add(v.stamp)
        times.add(v.time_s)
        images.add(keys[j])
        side.append(j)
    return before, after


def _witness_error(samples, color, mask):
    cost = np.abs(samples - color[:, None]).sum(2)
    ordered = np.sort(np.where(mask, cost, 9999), axis=1)
    n = mask.sum(1)
    r = np.arange(len(n))
    return np.where(n, (ordered[r, n // 2] + ordered[r, np.maximum(0, n - 1) // 2]) / 6.0, np.nan)


def _assess(guide, i, origin, target, source, offsets):
    # Return from the donor texel centre through its own optical depth.
    width = guide.shapes[i, 1]
    h, w = guide.shapes[origin]
    local = source - offsets[origin]
    u, v = local % w, local // w
    xy = np.column_stack((u + 0.5, v + 0.5, np.ones(len(local))))
    points = (xy @ np.linalg.inv(guide.intrinsics[origin]).T) * guide.moments[source, :1]
    transform = guide.matrices[i] @ np.linalg.inv(guide.matrices[origin])
    xyz = points @ transform[:3, :3].T + transform[:3, 3]
    homogeneous = xyz @ guide.intrinsics[i].T
    coordinates = homogeneous[:, :2] / np.maximum(0.05, homogeneous[:, 2:])
    q = target - offsets[i]
    d = np.linalg.norm(coordinates - np.column_stack((q % width + 0.5, q // width + 0.5)), axis=1)
    tol = 2 * np.sqrt(np.maximum(1e-5, guide.moments[source, 1] + guide.moments[target, 1]))
    d[(xyz[:, 2] <= 0.05) | (abs(xyz[:, 2] - guide.moments[target, 0]) > tol)] = np.inf
    detail = np.zeros(len(source), bool)
    original = guide.colours[target, :3].astype(np.int16)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            rows = np.flatnonzero((u + dx >= 0) & (u + dx < w) & (v + dy >= 0) & (v + dy < h))
            p = source[rows] + dy * w + dx
            match = np.abs(guide.colours[p, :3] - original[rows]).max(1) <= 24
            detail[rows] |= match & (guide.colours[p, 3] >= 128)
    return d, detail


def diagnose_guarded(model, fit_views):
    """Compare temporal proposals to unused fit votes and reject ambiguous edits.

    Caller verifies the original atlas against its input digests. Only pass fit
    exposures in the atlas order. All donor indices refer to this unchanged atlas.
    """
    views = list(fit_views)
    guide = model.guide
    if guide is None or len(views) != len(guide.shapes):
        raise ValueError("expected original fit atlas")
    for v, shape in zip(views, guide.shapes):
        if (
            v.split != "fit"
            or not np.isfinite(v.time_s)
            or v.target.ndim != 3
            or v.target.shape[2] < 3
            or v.target.shape[:2] != tuple(shape)
        ):
            raise ValueError("expected aligned fit exposures only")
    if len({(v.stamp, v.sensor) for v in views}) != len(views):
        raise ValueError("duplicate fit exposure")
    eligible = guide.colours[:, 3] >= 128
    if np.count_nonzero(eligible) > MAX_REQUEST:
        raise ValueError("too many visible atlas pixels")
    active = np.flatnonzero(eligible).astype(np.int32)
    rgb = guide.colours[:, :3]
    offsets = np.r_[0, np.cumsum(guide.shapes.prod(1))]
    bounds = np.searchsorted(active, offsets)
    keys = [sha256(v.target[:, :, :3].tobytes()).digest() for v in views]
    dirs = np.stack([bearing(p) for p in guide.matrices])
    n = len(active)
    proposed = rgb[active].copy()
    reasons = np.zeros(n, np.uint16)
    donors = np.full((n, 8), -1, np.int32)
    votes = donors[:, :6]
    pair_slots = np.full((n, 2), -1, np.int8)
    prior = np.full(n, np.nan, np.float32)
    post = prior.copy()
    cycle = prior.copy()
    angle = prior.copy()
    local3 = np.zeros(n, np.uint8)
    local7 = local3.copy()
    sources = []
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        sim = dirs @ dirs[i]
        past, future = _chronological(i, views, keys, sim)
        src = past + future
        sources.append(
            dict(
                frame=views[i].stamp,
                camera=views[i].sensor,
                offset=int(offsets[i]),
                width=int(guide.shapes[i, 1]),
                height=int(guide.shapes[i, 0]),
                past=past,
                future=future,
            )
        )
        if not past or not future:
            reasons[a:b] = 1
            continue
        for start in range(a, b, 16384):
            block = slice(start, min(b, start + 16384))
            flat = active[block]
            donor = _project(guide, offsets, i, flat, src, eligible, 0.0)[:, :6]
            votes[block] = donor
            left, right = donor[:, : len(past)] >= 0, donor[:, len(past) :] >= 0
            good = left.any(1) & right.any(1)
            reasons[start + np.flatnonzero(~good)] |= 1
            if not np.any(good):
                continue
            rows = np.flatnonzero(good) + start
            ids = donor[good]
            p = left[good].argmax(1)
            q = right[good].argmax(1) + len(past)
            pair_slots[rows] = np.column_stack((p, q))
            witness = ids >= 0
            r = np.arange(len(ids))
            witness[r, p] = False
            witness[r, q] = False
            samples = rgb[ids.clip(min=0)].astype(np.int16)
            earlier = samples[r, p]
            later = samples[r, q]
            fixed = np.rint((earlier + later) * 0.5).astype(np.int16)
            now = rgb[active[rows]].astype(np.int16)
            proposed[rows] = fixed
            gap = np.abs(earlier - later).max(1)
            peak = np.abs(now - fixed).max(1)
            old = _witness_error(samples, now, witness)
            new = _witness_error(samples, fixed, witness)
            prior[rows], post[rows] = old, new
            reasons[rows[gap > 24]] |= 2
            reasons[rows[peak < 64]] |= 4
            reasons[rows[~witness.any(1)]] |= 8
            reasons[rows[(old - new < 24) | (new > 24)]] |= 16
            test = rows[reasons[rows] == 0]
            if not len(test):
                continue
            cycle[test] = 0
            angle[test] = 0
            for slot, origin in enumerate(src):
                idx = test[(pair_slots[test] == slot).any(1)]
                if not len(idx):
                    continue
                d, detail = _assess(guide, i, origin, active[idx], votes[idx, slot], offsets)
                cycle[idx] = np.maximum(cycle[idx], d)
                angle[idx] = np.maximum(angle[idx], np.degrees(np.arccos(np.clip(sim[origin], -1.0, 1.0))))
                reasons[idx[detail]] |= 128
            reasons[test[angle[test] > 12]] |= 32
            reasons[test[cycle[test] > 1.5]] |= 64
            c = rgb[active[test]].astype(np.int16)
            shiny = (c.max(1) >= 215) & (np.ptp(c, axis=1) <= 30) & (c.mean(1) - proposed[test].mean(1) >= 36)
            reasons[test[shiny]] |= 256
        candidates = a + np.flatnonzero((reasons[a:b] & 31) == 0)
        mask = np.zeros(tuple(guide.shapes[i]), np.uint8)
        px = active[candidates] - offsets[i]
        mask.flat[px] = 1
        for k, counts in [(3, local3), (7, local7)]:
            counts[candidates] = cv2.boxFilter(
                mask, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT
            ).flat[px]
        small = (local3[candidates] < 5) | (local7[candidates] < 9)
        reasons[candidates[small]] |= 512
    paired = (reasons & 31) == 0
    guarded = reasons == 0

    # Positive weights identify exactly two proposal pixels. Other available
    # donors are held aside as witnesses and have zero synthesis weight.
    output = guide.colours.copy()
    output[active[guarded], :3] = proposed[guarded]
    weights = np.zeros((n, 8), np.float32)
    kept = np.flatnonzero(guarded)
    weights[kept[:, None], pair_slots[kept]] = 0.5
    status = np.zeros(n, np.uint8)
    for j, bit in enumerate(REASONS, 1):
        status[(status == 0) & ((reasons & bit) != 0)] = j

    # Numeric sentinels keep exact array comparisons meaningful in --audit.
    def measured(a):
        return np.nan_to_num(a, copy=False, nan=-1.0, posinf=-2.0, neginf=-2.0)

    proof = dict(
        target=active,
        donors=donors,
        selected=np.full(n, -1, np.int32),
        weights=weights,
        support=(votes >= 0).sum(1).astype(np.uint8),
        consensus=paired,
        status=status,
        before=rgb[active],
        after=output[active, :3],
        offsets=offsets,
        flags=reasons,
        proposal=proposed,
        pair_slots=pair_slots,
        witness_before=measured(prior),
        witness_after=measured(post),
        round_trip_px=measured(cycle),
        bearing_deg=measured(angle),
        count3=local3,
        count7=local7,
    )
    evidence = dict(
        algorithm="guarded-temporal-v1",
        review_only=True,
        warning=WARNING,
        visible=n,
        paired=int(paired.sum()),
        guarded=int(guarded.sum()),
        status_names=["accepted", *REASONS.values()],
        reasons={name: int(np.count_nonzero(reasons & bit)) for bit, name in REASONS.items()},
        views=sources,
        flag_names={str(k): v for k, v in REASONS.items()},
    )
    preview = replace(model, guide=replace(guide, colours=output))
    return preview, proof, evidence
