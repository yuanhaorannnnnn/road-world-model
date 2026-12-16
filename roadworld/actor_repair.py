"""Leave-one-time-out RGB repair for an existing rigid object's measured atlas.

Only observed fit RGB can contribute to an estimate. No geometry, opacity,
or unobserved surface is inferred. Automatic detection is diagnostic only.
"""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .actor_fit import audit, check_run, load_capture, summary, validate
from .actor_projection import Colours, bearing
from .actor_splats import METHOD, ObjectModel
from .scene import file_sha256
from .splat_fit import save_json

DEFECTS = "roadworld.actor-defects.v1"
SCHEMA = "roadworld.actor-repair.v1"
REASONS = ("accepted", "not_visible", "insufficient_views", "disagreement", "small_residual", "isolated")
MAX_REQUEST = 2_000_000
MAX_DONORS = 8
LIMITATIONS = ["candidate_atlas_rgb_only", "fit_consensus_not_ground_truth", "unseen_unchanged"]
WARNING = "自动检测可能误改反光和真实细节。仅供检查，不导出模型。请单独标注确定损伤的训练区域。"


def _regions(views, atlas, regions):
    """Return a flat request mask. Manual boxes also exclude damaged donors."""
    visible = atlas.colours[:, 3] >= 128
    if regions is None:
        return visible
    if not isinstance(regions, dict) or set(regions) != {"schema", "regions"} or regions["schema"] != DEFECTS:
        raise ValueError("expected roadworld.actor-defects.v1")
    boxes = regions.get("regions")
    if not isinstance(boxes, list) or not 1 <= len(boxes) <= 4096:
        raise ValueError("choose 1 to 4096 defect boxes")
    requested = np.zeros(len(visible), bool)
    starts = np.cumsum(atlas.shapes.prod(1)) - atlas.shapes.prod(1)
    by_id = {(v.stamp, v.sensor): i for i, v in enumerate(views)}
    for row in boxes:
        if not isinstance(row, dict) or set(row) != {"capture_id", "camera_id", "box"}:
            raise ValueError("invalid defect row")
        key = row["capture_id"], row["camera_id"]
        if not all(isinstance(x, str) for x in key) or key not in by_id:
            raise ValueError("select a fit exposure only")
        i, box = by_id[key], row["box"]
        if not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box):
            raise ValueError("expected integer [left, top, right, bottom]")
        h, w = atlas.shapes[i]
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("defect outside crop")
        requested[starts[i] : starts[i] + h * w].reshape(h, w)[y0:y1, x0:x1] = True
    return requested


def _other_times(index, views, directions, image_keys):
    # Keep one best-aligned camera per capture/time. Multiple cameras in the
    # same exposure, or repeated images, are not additional votes.
    weights = directions @ directions[index]
    stamps, times, images = {views[index].stamp}, {views[index].time_s}, {image_keys[index]}
    chosen = []
    for j in np.argsort(-weights, kind="stable"):
        if weights[j] < 0.5 or len(chosen) == MAX_DONORS:
            break
        v = views[j]
        if v.stamp in stamps or v.time_s in times or image_keys[j] in images:
            continue
        stamps.add(v.stamp)
        times.add(v.time_s)
        images.add(image_keys[j])
        chosen.append(j)
    return chosen


def _project(atlas, starts, index, target, sources, eligible, shift):
    """Map pixel centres back through the *optical* mean range into each source."""
    width = atlas.shapes[index, 1]
    local = target - starts[index]
    xy = np.column_stack((local % width + 0.5, local // width + 0.5, np.ones(len(local))))
    depth = atlas.moments[target]
    points = (xy @ np.linalg.inv(atlas.intrinsics[index]).T) * depth[:, :1]
    inverse = np.linalg.inv(atlas.matrices[index])
    donors = np.full((len(target), MAX_DONORS), -1, np.int32)
    for slot, j in enumerate(sources):
        relative = atlas.matrices[j] @ inverse
        xyz = points @ relative[:3, :3].T + relative[:3, 3]
        xyz[:, 0] += shift  # Only used by a deliberate misregistration control.
        h, w = atlas.shapes[j]
        uv = xyz @ atlas.intrinsics[j].T
        u, v = (uv[:, :2] / np.maximum(uv[:, 2:], 0.05)).T
        keep = (xyz[:, 2] > 0.05) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        rows = np.flatnonzero(keep)
        # Nearest pixel, not bilinear interpolation across a visibility edge.
        ids = starts[j] + v[rows].astype(int) * w + u[rows].astype(int)
        prior = atlas.moments[ids]
        variance = np.maximum(prior[:, 1] + depth[rows, 1], 1.0e-5)
        ok = eligible[ids] & ((xyz[rows, 2] - prior[:, 0]) ** 2 <= 4 * variance)
        donors[rows[ok], slot] = ids[ok]
    return donors


def _consensus(rgb, donors):
    """Pick a measured RGB nearest the channel median, then test majority."""
    valid = donors >= 0
    count = valid.sum(1)
    colors = rgb[np.maximum(donors, 0)].astype(np.int16)
    colors[~valid] = 512
    ordered = np.sort(colors, axis=1)
    rows = np.arange(len(count))
    midpoint = (ordered[rows, np.maximum(0, count - 1) // 2] + ordered[rows, count // 2]) / 2
    distance = np.abs(colors - midpoint[:, None]).max(2)
    slot = distance.argmin(1)
    selected = donors[rows, slot]
    close = (np.abs(colors - colors[rows, slot, None]).max(2) <= 24) & valid
    support = close.sum(1)
    status = np.where(count < 2, 2, np.where((support >= 2) & (2 * support > count), 0, 3))
    return selected, support, status


def propose(model, fit_views, regions, *, estimator=None, projection_shift=0.0):
    """Return a candidate and a sparse, replayable atlas edit ledger.

    Pass only fit exposures in their original order. None explicitly requests
    outlier detection instead of marked defect boxes. It is diagnostic only.
    """
    if estimator is None:
        estimator = "single" if regions is None else "mean"
    if estimator not in ("mean", "single") or (regions is None and estimator != "single"):
        raise ValueError("choose mean or single for marked boxes; detection uses single")
    atlas = model.guide
    if atlas is None or len(fit_views) != len(atlas.shapes) or any(v.split != "fit" for v in fit_views):
        raise ValueError("expected an atlas with its fit exposures")
    requested = _regions(fit_views, atlas, regions)
    if requested.sum() > MAX_REQUEST:
        raise ValueError("too many requested pixels; use smaller defect boxes")
    eligible = atlas.colours[:, 3] >= 128
    if regions is not None:
        eligible &= ~requested
    target = np.flatnonzero(requested).astype(np.int32)
    n = len(target)
    offsets = np.r_[0, np.cumsum(atlas.shapes.prod(1))]
    bounds = np.searchsorted(target, offsets)
    directions = np.stack([bearing(m) for m in atlas.matrices])
    keys = [sha256(v.target[:, :, :3].tobytes()).digest() for v in fit_views]
    rgb = atlas.colours[:, :3]
    donors = np.full((n, MAX_DONORS), -1, np.int32)
    selected = np.full(n, -1, np.int32)
    support = np.zeros(n, np.uint8)
    status = np.ones(n, np.uint8)
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        if a == b:
            continue
        sources = _other_times(i, fit_views, directions, keys)
        active = a + np.flatnonzero(atlas.colours[target[a:b], 3] >= 128)
        for start in range(0, len(active), 16384):
            rows = active[start : start + 16384]
            block = _project(atlas, offsets, i, target[rows], sources, eligible, projection_shift)
            donors[rows] = block
            selected[rows], support[rows], status[rows] = _consensus(rgb, block)
        if regions is None:
            import cv2

            accepted = active[status[active] == 0]
            delta = np.abs(rgb[target[accepted]].astype(np.int16) - rgb[selected[accepted]]).max(1)
            status[accepted[delta < 64]] = 4
            suspect = accepted[delta >= 64]
            patch = np.zeros(tuple(atlas.shapes[i]), np.uint8)
            local = target[suspect] - offsets[i]
            patch.flat[local] = 1
            neighbours = cv2.boxFilter(patch, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            status[suspect[neighbours.flat[local] < 5]] = 5

    # Keep agreement and availability separate. "mean" may have a single
    # measured donor or conflicting observations. Neither is a consensus.
    consensus = (status == 0) | (status == 4) | (status == 5)
    out = atlas.colours.copy()
    weights = np.zeros_like(donors, dtype=np.float32)
    if estimator == "mean":
        selected.fill(-1)
        for a in range(0, n, 16384):
            block = donors[a : a + 16384]
            valid = block >= 0
            count = valid.sum(1)
            rows = np.flatnonzero(count) + a
            status[rows] = 0
            weights[a : a + len(block)] = valid / np.maximum(count, 1)[:, None]
            # Divide the integer numerator once before rounding to even.
            # This avoids differing half-ties from rounded float32 weights.
            samples = rgb[block.clip(min=0)]
            total = (samples * valid[:, :, None]).sum(1)
            out[target[rows], :3] = np.rint(total[rows - a] / count[rows - a, None]).astype(np.uint8)
    else:
        accepted = status == 0
        selected[~accepted] = -1
        weights[accepted] = donors[accepted] == selected[accepted, None]
        out[target[accepted], :3] = rgb[selected[accepted]]
    proof = dict(
        target=target,
        donors=donors,
        selected=selected,
        weights=weights,
        consensus=consensus,
        support=support,
        status=status,
        before=rgb[target],
        after=out[target, :3],
        offsets=offsets,
    )
    return replace(model, guide=replace(atlas, colours=out)), proof


def _prepare(capture, run, regions, estimator):
    parent = check_run(run)
    if parent["schema"] != METHOD or "repair" in parent:
        raise ValueError("select an original rigid fit, not another candidate")
    base, views, source = load_capture(capture, budget=parent["budget"], seed=parent["seed"])
    if source != parent["source"]:
        raise ValueError("capture differs from the fitted inputs")
    model = ObjectModel.read(Path(run) / "object.npz")
    if model.guide is None or any(
        not np.array_equal(getattr(model, k), getattr(base, k)) for k in ("xyz", "covariance", "size")
    ):
        raise ValueError("expected original anchors and a fit atlas")
    fit = [v for v in views if v.split == "fit"]
    rebuilt = Colours.build(fit, model)
    if any(
        not np.array_equal(getattr(rebuilt, k), getattr(model.guide, k))
        for k in ("colours", "moments", "intrinsics", "shapes")
    ):
        raise ValueError("atlas differs from fit exposures")
    # Only a numerical check on *recomputing* inv(camera) @ object across
    # NumPy builds. The hashed parent matrices are used unchanged throughout.
    error = float(np.max(np.abs(rebuilt.matrices - model.guide.matrices)))
    if error > 32 * np.finfo(np.float64).eps * max(1.0, np.abs(rebuilt.matrices).max()):
        raise ValueError("atlas camera mismatch")
    if estimator is None:
        estimator = "single" if regions is None else "mean"
    guard = None
    names = REASONS
    if estimator == "guarded":
        if regions is not None:
            raise ValueError("conservative mode is diagnostic only")
        from .actor_guard import diagnose_guarded

        candidate, proof, guard = diagnose_guarded(model, fit)
        names = guard["status_names"]
    else:
        candidate, proof = propose(model, fit, regions, estimator=estimator)
    status = proof["status"]
    available = np.count_nonzero(proof["donors"] >= 0, axis=1)
    info = dict(
        schema=SCHEMA,
        parent_sha256=parent["sha256"],
        parent_report_sha256=file_sha256(Path(run) / "report.json"),
        mode="detect" if regions is None else "regions",
        regions=regions,
        estimator=estimator,
        colour_source="equal_weight_fit_estimate" if estimator == "mean" else "selected_fit_texel",
        one_available=int(((available == 1) & (status == 0)).sum()),
        conflicting=int(((available >= 2) & ~proof["consensus"] & (status == 0)).sum()),
        warning=WARNING if regions is None else None,
        requested=len(status),
        supported=int((status == 0).sum()),
        changed=int(np.any(proof["before"] != proof["after"], axis=1).sum()),
        rejected={k: int((status == j).sum()) for j, k in enumerate(names) if j},
        status_names=list(names),
        atlas_pixels=len(model.guide.colours),
        visible_pixels=int((model.guide.colours[:, 3] >= 128).sum()),
        before=parent["summary"]["guided"],
        matrix_recompute_max_abs=error,
        fit_views=[
            dict(
                capture_id=v.stamp,
                camera_id=v.sensor,
                time_s=v.time_s,
                height=v.target.shape[0],
                width=v.target.shape[1],
            )
            for v in fit
        ],
    )
    if guard is not None:
        info.update(guard=guard, warning=guard["warning"], colour_source="temporal_pair_estimate")
    return base, views, parent, candidate, proof, info


def _diagnostic_schema(info):
    return (
        "roadworld.actor-guard-diagnostic.v1"
        if info.get("estimator") == "guarded"
        else "roadworld.actor-diagnostic.v1"
    )


def repair(capture, run, out, *, regions, estimator=None):
    """Write a new ObjectLibrary run for marked boxes, or a diagnostic preview only."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    base, views, parent, candidate, proof, info = _prepare(capture, run, regions, estimator)
    out.mkdir(parents=True, exist_ok=False)
    if regions is not None:
        candidate.save(out / "object.npz")
    np.savez_compressed(out / "provenance.npz", **proof)
    info["provenance_sha256"] = file_sha256(out / "provenance.npz")
    checks = validate(base, candidate, views, out)
    for i, row in enumerate(checks):
        row["preview_sha256"] = file_sha256(out / f"check-{i:03d}.png")
    report = dict(
        parent,
        sha256=file_sha256(out / "object.npz") if regions is not None else None,
        checks=checks,
        summary=summary(checks),
        repair=info,
        limitations=parent["limitations"] + LIMITATIONS,
    )
    if regions is None:
        report["schema"] = _diagnostic_schema(info)
        save_json(out / "diagnostic.json", report)
        return report
    save_json(out / "report.json", report)
    return check_run(out)


def audit_repair(capture, run, out):
    """Recompute the edit ledger and candidate arrays from the pinned source."""
    out = Path(out)
    diagnostic = (out / "diagnostic.json").is_file()
    if diagnostic:
        if (out / "object.npz").exists() or (out / "report.json").exists():
            raise ValueError("a diagnostic must not contain a model")
        report = json.loads((out / "diagnostic.json").read_text(encoding="utf-8"))
        if report["schema"] != _diagnostic_schema(report["repair"]) or report["sha256"] is not None:
            raise ValueError("unexpected diagnostic")
    else:
        report = check_run(out)
        if report["schema"] != METHOD:
            raise ValueError("unexpected candidate")
    info = report["repair"]
    if diagnostic != (info["regions"] is None):
        raise ValueError("inconsistent repair mode")
    base, views, parent, expected, proof, recomputed = _prepare(
        capture, run, info["regions"], info["estimator"]
    )
    recomputed["provenance_sha256"] = file_sha256(out / "provenance.npz")
    if (
        info != recomputed
        or report["limitations"] != parent["limitations"] + LIMITATIONS
        or any(
            report[k] != parent[k]
            for k in parent
            if k not in ("checks", "summary", "sha256", "schema", "limitations")
        )
    ):
        raise ValueError("repair provenance mismatch")
    with np.load(out / "provenance.npz", allow_pickle=False) as data:
        if set(data.files) != set(proof) or any(not np.array_equal(data[k], v) for k, v in proof.items()):
            raise ValueError("edit ledger does not replay")
    actual = expected if diagnostic else ObjectModel.read(out / "object.npz")
    if (
        actual.guide is None
        or any(
            not np.array_equal(getattr(actual, k), getattr(expected, k))
            for k in ("size", "xyz", "covariance", "rgba")
        )
        or any(not np.array_equal(getattr(actual.guide, k), v) for k, v in vars(expected.guide).items())
    ):
        raise ValueError("candidate differs from replay")
    held = [v for v in views if v.split == "check"]
    if len(held) != len(report["checks"]) or summary(report["checks"]) != report["summary"]:
        raise ValueError("held-out count differs")
    for i, (view, row) in enumerate(zip(held, report["checks"])):
        if (view.stamp, view.sensor, view.time_s) != (row["capture_id"], row["camera_id"], row["time_s"]):
            raise ValueError("held-out identity differs")
        if row["preview_sha256"] != file_sha256(out / f"check-{i:03d}.png"):
            raise ValueError("preview changed")
        stencil = view.footprint(actual)
        raw = stencil.draw(actual.rgba)
        guided, coverage = actual.guide.apply(actual, stencil, view.camera_from_object, view.K, raw)
        if any(row[k] != v for k, v in coverage.items()):
            raise ValueError("coverage differs")
        if row["samples"] != f"check-{i:03d}.npz" or row["sha256"] != file_sha256(out / row["samples"]):
            raise ValueError("held-out data changed")
        with np.load(out / f"check-{i:03d}.npz", allow_pickle=False) as samples:
            if audit(samples) != row["scores"]:
                raise ValueError("held-out score differs")
            for k, v in dict(
                reference=view.target[:, :, :4],
                valid=view.target[:, :, 4].astype(bool),
                camera_from_object=view.camera_from_object,
                K=view.K,
                fit=raw,
                guided=guided,
                before=stencil.draw(base.rgba),
                shifted=view.footprint(actual, 0.5).draw(actual.rgba),
            ).items():
                if not np.array_equal(samples[k], v):
                    raise ValueError("held-out sample differs from replay")
    return report
