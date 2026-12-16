"""Local, directed reference path. Stations are plan-view arc length in metres.

The path guides a scenario. It is not a lane map and it cannot create a single
contact point. A world without a usable reference still supports straight runs.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Projection:
    station: float
    offset: float
    heading: float


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _validate_simple(points):
    """Sweep along the widest axis. Memory depends on the vertex count, never area."""
    axis = int(np.argmax(np.ptp(points, axis=0)))
    other = 1 - axis
    low = np.minimum(points[1:], points[:-1])
    high = np.maximum(points[1:], points[:-1])
    active = []
    for i in np.argsort(low[:, axis], kind="stable"):
        a, b = points[i : i + 2]
        if i >= 1 and _cross(points[i - 1], a, b) == 0 and (a - points[i - 1]) @ (b - a) <= 0:
            raise ValueError("reference path reverses direction")
        active = [j for j in active if high[j, axis] >= low[i, axis]]
        for j in active:
            if abs(j - i) == 1 or high[j, other] < low[i, other] or high[i, other] < low[j, other]:
                continue
            c, d = points[j : j + 2]
            if _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0:
                raise ValueError("split self-intersecting reference paths")
        active.append(i)


class ReferenceRoute:
    def __init__(self, xyz, spawn):
        path = np.asarray(xyz, dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError("expected finite Nx3 reference path")
        self.xy = path[:, :2].copy()
        self.delta = np.diff(self.xy, axis=0)
        self.length = np.linalg.norm(self.delta, axis=1)
        if not np.isfinite(self.length).all() or not np.isfinite(self.length.sum()):
            raise ValueError("expected finite reference distances")
        if np.any(self.length <= 1e-8):
            raise ValueError("duplicate adjacent path vertices")
        _validate_simple(self.xy)
        self.direction = self.delta / self.length[:, None]
        angles = np.unwrap(np.arctan2(self.direction[:, 1], self.direction[:, 0]))
        self.heading = np.r_[angles[0], (angles[:-1] + angles[1:]) * 0.5, angles[-1]]
        self.s = np.r_[0.0, np.cumsum(self.length)]
        if not np.isfinite(spawn[:2]).all():
            raise ValueError("expected a finite reference origin")
        foot = self.project(spawn)
        if foot is None or math.dist(spawn[:2], self.at(foot.station)[:2]) > 1e-4:
            raise ValueError("the ego spawn must lie on the reference path")
        self.s -= foot.station

    @property
    def end(self):
        return float(self.s[-1])

    def at(self, station, offset=0.0):
        if not self.s[0] <= station <= self.s[-1]:
            return None
        x, y = (np.interp(station, self.s, values) for values in self.xy.T)
        angle = np.interp(station, self.s, self.heading)
        return float(x - math.sin(angle) * offset), float(y + math.cos(angle) * offset), float(angle)

    def project(self, point):
        relative = np.asarray(point[:2]) - self.xy[:-1]
        signed = np.einsum("ij,ij->i", relative, self.direction)
        along = np.clip(signed, 0, self.length)
        error = relative - along[:, None] * self.direction
        distance_sq = np.einsum("ij,ij->i", error, error)
        i = int(np.argmin(distance_sq))
        # Do not turn an out-of-route position into an end-point match.
        if (i == 0 and signed[i] < -1e-5) or (i == len(signed) - 1 and signed[i] > self.length[i] + 1e-5):
            return None
        stations = self.s[:-1] + along
        s = stations[i]
        if np.any((np.abs(distance_sq - distance_sq[i]) < 1e-10) & (np.abs(stations - s) > 1e-5)):
            return None
        angle = np.interp(s, self.s, self.heading)
        lateral = -math.sin(angle) * error[i, 0] + math.cos(angle) * error[i, 1]
        return Projection(float(s), float(lateral), float(angle))

    def document(self):
        return dict(
            schema="roadworld.reference.v1",
            vertices=np.column_stack((self.s, self.xy, self.heading)).tolist(),
            columns=["station_m", "x_m", "y_m", "yaw_rad"],
            end_m=self.end,
        )


def reference_route(rig, spawn):
    if "route_xyz_m" not in rig:
        return None
    return ReferenceRoute(rig["route_xyz_m"], (spawn["x_m"], spawn["y_m"]))
