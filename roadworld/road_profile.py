"""Geometric coverage only, available before loading any renderer or simulator."""

from base64 import b64encode
import json
import math

import numpy as np

from .protocol import RequestError, choice, number
from .route import reference_route


def road_profile(world, params):
    """Query the same grid as dynamics, at three offsets along one fixed path.

    Output rows are observations, not connected-coverage or lane claims.
    Include the actual coverage bits so long empty spans remain visible in plan.
    """
    if any(len(params[k]) != 1 for k in ("path", "offset_m") if k in params):
        raise RequestError("请选择一条路径和一个横向间隔。")
    kind = choice(params.get("path", ["auto"])[0], "path", ("auto", "route", "heading"))
    try:
        offset = number(float(params.get("offset_m", [3.5])[0]), "offset_m", 2, 7)
    except (ValueError, TypeError):
        raise RequestError("横向间隔应在 2 至 7 m 之间。") from None

    m = world.manifest
    surface = world.surface
    start = m["spawn"]
    x0, y0, yaw = start["x_m"], start["y_m"], start["yaw_rad"]
    try:
        rig = json.load(world.read_asset(m["calibration"]))
        route = reference_route(rig, start)
    except (ValueError, TypeError, AttributeError, IndexError):
        route = None
    available = route is not None and route.end > 0
    if kind == "route" and not available:
        raise RequestError("没有可用的前向参考轨迹。", 422)
    if kind == "auto":
        kind = "route" if available else "heading"
    c, s = math.cos(yaw), math.sin(yaw)
    if kind == "route":
        end = route.end
    else:
        end = max(
            (x - x0) * c + (y - y0) * s
            for x in (surface.x[0], surface.x[-1])
            for y in (surface.y[0], surface.y[-1])
        )
    if not math.isfinite(end) or end <= 0:
        raise RequestError("起点前方没有可查询的路面范围。", 422)
    # Keep the last sample at the exact endpoint. Kilometre-scale packages
    # increase the step explicitly and are still bounded to 4001 positions.
    step = max(0.25, float(end) / 4000)
    stations = np.minimum(np.arange(min(4000, math.ceil(end / step))) * step, end)
    stations = np.append(stations[stations < end], end)
    points = []
    for station in stations:
        if kind == "route":
            x, y, theta = route.at(station)
        else:
            x, y, theta = x0 + c * station, y0 + s * station, yaw
        dx, dy = -offset * math.sin(theta), offset * math.cos(theta)
        points.append(((x + dx, y + dy), (x, y), (x - dx, y - dy)))
    xy = np.asarray(points)
    z, _ = surface.heights(xy)
    data = []
    for i, t in enumerate(stations):
        row = [float(t)]
        for j in range(3):
            value = z[i, j]
            row.extend([*xy[i, j].tolist(), float(value) if math.isfinite(value) else None])
        data.append(row)

    return dict(
        schema="roadworld.road-profile.v1",
        world=world.key,
        version=world.version,
        grid_sha256=m["derived_sha256"][m["contact"]["coverage"]],
        offsets_m=[offset, 0, -offset],
        path=kind,
        route_available=available,
        step_m=step,
        columns=[
            "s_m",
            "left_x",
            "left_y",
            "left_z",
            "centre_x",
            "centre_y",
            "centre_z",
            "right_x",
            "right_y",
            "right_z",
        ],
        samples=data,
        grid=dict(
            x_m=surface.x.tolist(),
            y_m=surface.y.tolist(),
            valid_xy_bits_lsb=b64encode(np.packbits(surface.valid, bitorder="little")).decode("ascii"),
        ),
        first_missing=[
            next((i for i, val in enumerate(z[:, j]) if not np.isfinite(val)), None) for j in range(3)
        ],
    )
