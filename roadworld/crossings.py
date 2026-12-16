"""Post-process recorded centers against separately observed lane markings.

This never changes a driver, controller, actor, physical timestamp or road.
All positions are in metres. Only the two adjacent frames are interpolated.
A nominal, translated or missing fitted segment cannot create a lane ID.
"""

from hashlib import sha256
import json
import math

import numpy as np
from .protocol import RequestError

CASES = ("approach", "early_brake")
ACTORS = ("npc", "ego")
CONDITIONS = ("original", "left", "right")


def _numeric_json(value):
    """Browser JSON normalises integral doubles and signed zeros."""
    if type(value) in (int, float):
        return 0.0 if not value else float(value)
    if isinstance(value, list):
        return [_numeric_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _numeric_json(v) for k, v in value.items()}
    return value


def _trace(run):
    try:
        values = np.array([[f["t"], *f["npc"][:2], *f["ego"][:2]] for f in run["frames"]], dtype="<f8")
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError("invalid trajectory sample") from error
    if (
        values.ndim != 2
        or values.shape[1] != 5
        or len(values) < 2
        or not np.isfinite(values).all()
        or (np.diff(values[:, 0]) <= 0).any()
    ):
        raise ValueError("expected strictly increasing time and paired finite centers")
    # A browser's JSON encoder writes both signed zero representations as 0.
    values[values == 0] = 0
    return values


def _reference(checks, station, lateral, scale):
    if not checks:
        return dict(status="no_checks")
    positions = np.asarray([p[1]["u_m"] for p in checks])
    i = int(np.searchsorted(positions, station))
    if i < len(checks) and positions[i] == station:
        a = b = i
    elif 0 < i < len(checks):
        a, b = i - 1, i
    else:
        return dict(status="outside_check_span")
    if any(np.count_nonzero(positions == positions[j]) > 1 for j in (a, b)):
        return dict(status="ambiguous_checks")
    first, last = checks[a], checks[b]
    width = float(positions[b] - positions[a])
    factor = 0.0 if a == b else float((station - positions[a]) / width)
    value = first[1]["v_m"] + (last[1]["v_m"] - first[1]["v_m"]) * factor
    return dict(
        status="bracketed",
        indices=[first[0], last[0]],
        frames=[first[1]["frame"], last[1]["frame"]],
        span_m=width,
        weight=factor,
        interpolated_v_m=value,
        normal_residual_m=(lateral - value) / scale,
    )


def _runs(valid):
    # Inclusive sample ranges, splitting every unsupported interval.
    ends = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    return [[int(lo), int(hi - 1)] for lo, hi in ends]


def _line(time, xy, uv, boundary, checks, shift, surface):
    slope = boundary["slope"]
    scale = math.hypot(1, slope)
    u, v = uv.T
    signed = (v - u * slope - boundary["intercept_m"]) / scale - shift
    # Shifting the segment along its true unit normal moves the endpoints
    # along the initial forward axis too. Preserve its original support span.
    lo, hi = boundary["u_range_m"]
    station = u + shift * slope / scale
    valid = (lo <= station) & (station <= hi)
    hits = []
    skipped = []
    swaps = ((signed[:-1] < 0) & (signed[1:] > 0)) | ((signed[:-1] > 0) & (signed[1:] < 0))
    for i in np.flatnonzero(swaps).tolist():
        pair = [i, i + 1]
        if not valid[i] or not valid[i + 1]:
            skipped.append(dict(indices=pair, reason="outside_fit_span"))
            continue
        f = float(signed[i] / (signed[i] - signed[i + 1]))
        point = xy[i] + (xy[i + 1] - xy[i]) * f
        z, _ = surface.heights(point)
        if not math.isfinite(z):
            skipped.append(dict(indices=pair, reason="no_surface"))
            continue
        station, lateral = (uv[i] + (uv[i + 1] - uv[i]) * f).tolist()
        hits.append(
            dict(
                indices=pair,
                weight=f,
                nearest_index=i + int(f > 0.5),
                time_bracket_s=time[i : i + 2].tolist(),
                time_s=float(time[i] + (time[i + 1] - time[i]) * f),
                direction="towards_left" if signed[i] < 0 else "towards_right",
                signed_bracket_m=signed[i : i + 2].tolist(),
                xyz_m=[*point.tolist(), float(z)],
                u_m=station,
                v_m=lateral,
                reference=_reference(checks, station, lateral, scale),
            )
        )
    intervals = _runs(valid)
    touches = _runs(valid & (signed == 0))
    return dict(
        shift_m=shift,
        fit_ranges=intervals,
        fit_samples=int(valid.sum()),
        exact_on_line=touches,
        excluded=skipped,
        crossings=hits,
    )


def crossing_report(world, report, alignment):
    if not alignment:
        raise RequestError("当前世界没有可用的标线观测。", 404)
    if any(d.get("version") != world.version or d.get("world") != world.key for d in (report, alignment)):
        raise RequestError("道路、回放和标线的版本不同。", 409)
    if (
        report.get("schema") != "roadworld.comparison.v1"
        or report.get("kind") != "local"
        or set(report.get("runs", {})) != set(CASES)
    ):
        raise RequestError("需要两组完整的局部切入轨迹。", 422)
    traces = {key: _trace(report["runs"][key]) for key in CASES}
    if not np.array_equal(traces[CASES[0]][:, 0], traces[CASES[1]][:, 0]):
        raise RequestError("两组轨迹没有共用同一组物理时刻。", 409)
    times = traces[CASES[0]][:, 0]
    step = report["dt"]
    if (
        any(report["runs"][case]["termination"] != "scenario_complete" for case in CASES)
        or not 0 < step
        or not np.allclose(times, np.arange(len(times)) * step, rtol=0, atol=1e-9)
        or abs(times[-1] - report["inputs"]["duration_s"]) > step + 1e-9
    ):
        raise RequestError("回放已中断或缺少连续采样，无法核对中心越线。", 422)
    c, s = math.cos(alignment["yaw_rad"]), math.sin(alignment["yaw_rad"])
    left = alignment["shift_m"]
    lines = {}
    for edge, fit in alignment["boundaries"].items():
        record = lines[edge] = dict(status=fit["status"], cases={})
        if "slope" not in fit:
            continue
        checks = sorted(
            (
                (i, row)
                for i, row in enumerate(alignment["samples"])
                if row["edge"] == edge and row["status"] == "check" and row["group"] == "check"
            ),
            key=lambda item: item[1]["u_m"],
        )
        for case, trace in traces.items():
            cases = record["cases"][case] = {}
            for i, role in enumerate(ACTORS):
                xy = trace[:, 1 + 2 * i : 3 + 2 * i]
                # Keep the order of the two products explicit. BLAS kernels
                # can round a fused projection differently on another CPU.
                dx, dy = (xy - alignment["origin_m"]).T
                uv = np.column_stack((c * dx + s * dy, c * dy - s * dx))
                cases[role] = {
                    name: _line(trace[:, 0], xy, uv, fit, checks, offset, world.surface)
                    for name, offset in zip(CONDITIONS, (0, left, -left))
                }
    return dict(
        schema="roadworld.crossings.v1",
        world=world.key,
        version=world.version,
        alignment_sha256=sha256(
            json.dumps(
                _numeric_json(alignment), sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode()
        ).hexdigest(),
        trajectory_xy_sha256={k: sha256(row.tobytes()).hexdigest() for k, row in traces.items()},
        samples=len(traces[CASES[0]]),
        point="reported_center_xy",
        interpolation="linear_between_adjacent_samples",
        control="translate_fitted_markings_only",
        shift_m=left,
        lines=lines,
    )
